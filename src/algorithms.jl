"""
    PSOAlgorithm

Abstract supertype for particle-swarm optimization algorithms implemented by
ParallelParticleSwarms.

# Interface

To add a CPU algorithm, subtype `PSOAlgorithm` and implement
[`pso_solve`](@ref) for the new type. The method must return
`(global_best, particles, solve_time)`, where `global_best` has `position` and
`cost` properties. ParallelParticleSwarms uses this interface to implement the
standard `SciMLBase.solve` contract for `OptimizationProblem`s.
"""
abstract type PSOAlgorithm end

"""
    pso_solve(prob, alg; maxiters, kwargs...) -> (global_best, particles, solve_time)

Run the algorithm-specific particle-swarm loop for a [`PSOAlgorithm`](@ref).

# Interface

Subtypes of `PSOAlgorithm` must implement this method. `global_best` must expose
`position` and `cost` properties, each entry of `particles` must expose a
`position` property, and the particle positions are stored as the solution's
`original` field. `solve_time` is the elapsed time in seconds.
"""
function pso_solve end
abstract type HybridPSOAlgorithm{LocalOpt} end
abstract type GPUSamplingAlgorithm end

struct GPUUniformSampler <: GPUSamplingAlgorithm
end

struct GPUUnboundedSampler <: GPUSamplingAlgorithm
end

"""
    ParallelPSOKernel(num_particles; global_update = true, backend = CPU(),
        θ = θ_default, γ = γ_default, h = sqrt, workgroupsize = 256)

Particle Swarm Optimization that launches a KernelAbstractions kernel for
parallel particle updates.

Static arrays for parameters in the `OptimizationProblem` are required for
successful GPU compilation.

# Arguments

- `num_particles`: Number of particles in the swarm.

# Keywords

- `global_update`: Whether particles share the global best position during each
    kernel update. Set to `false` to evolve particles independently.
- `backend`: KernelAbstractions backend used for computation.
- `θ`: PSO coefficient schedule.
- `γ`: PSO velocity update coefficient schedule.
- `h`: Transformation applied in the update rule.
- `workgroupsize`: KernelAbstractions workgroup size. Defaults to 256.
    With `global_update=true`, each block queues improving particles in shared
    memory and updates the global best under a lock.

# Examples

```julia
using KernelAbstractions
using ParallelParticleSwarms

alg = ParallelPSOKernel(100; backend = CPU(), global_update = false)
```

"""
struct ParallelPSOKernel{Backend, T, G, H} <: PSOAlgorithm
    num_particles::Int
    global_update::Bool
    backend::Backend
    θ::T
    γ::G
    h::H
    workgroupsize::Int
end

"""
    ParallelSyncPSOKernel(num_particles; backend = CPU(), θ = θ_default,
        γ = γ_default, h = sqrt, workgroupsize = 256, competitive = false, refine = false,
        φ = 0.05)

Particle Swarm Optimization that updates particles in parallel and synchronizes
after each generation to compute the global best position.

# Arguments

- `num_particles`: Number of particles in the swarm.

# Keywords

- `backend`: KernelAbstractions backend used for computation.
- `θ`: PSO coefficient schedule.
- `γ`: PSO velocity update coefficient schedule.
- `h`: Transformation applied in the update rule.
- `workgroupsize`: KernelAbstractions workgroup size. Defaults to 256.
- `competitive`: Competitive learning (Cheng & Jin, 2015). Each generation the particles
    meet in random pairs; the better one keeps its place and the other learns from it and
    from the swarm mean instead of from its personal best and the global best. Learning
    from any better peer keeps the swarm diverse on multimodal problems.
- `φ`: With `competitive = true`, the weight of the pull toward the swarm mean, which is
    what makes the swarm converge. Cheng & Jin recommend `φ = 0` for up to 100 particles and
    otherwise `0.14 log10(n) - 0.30 ≤ φ ≤ 0.27 log10(n) - 0.51` for `n` particles, the
    lower end for non-separable problems (their eq. 26, fitted for `n ≤ 1000`).
- `refine`: With `competitive = true`, every particle also tries `b_a + F (b_b - b_c)` of
    three sampled personal bests each generation, taking one random coordinate from it and
    each other with probability `CR`, and keeps it as its personal best if the cost is no
    greater. `F` and
    `CR` are drawn per trial (Cauchy around 0.65 or 1, and 0.1 or 0.95). Personal bests stay
    spread out while the swarm converges (DEPSO, Zhang & Xie 2003).

# Examples

```julia
using KernelAbstractions
using ParallelParticleSwarms

alg = ParallelSyncPSOKernel(100; backend = CPU())
```

"""
struct ParallelSyncPSOKernel{Backend, T, G, H} <: PSOAlgorithm
    num_particles::Int
    backend::Backend
    θ::T
    γ::G
    h::H
    workgroupsize::Int
    competitive::Bool
    refine::Bool
    φ::Float64
end

"""
    ParallelPSOArray(num_particles; θ = θ_default, γ = γ_default, h = sqrt)

Particle Swarm Optimization on a CPU. It keeps the arrays used in particle data structure
to be Julia's `Array`, which may be better for high-dimensional problems.

# Arguments

- `num_particles`: Number of particles in the swarm.

# Keywords

- `θ`: PSO coefficient schedule.
- `γ`: PSO velocity update coefficient schedule.
- `h`: Transformation applied in the update rule.

# Examples

```julia
using ParallelParticleSwarms

alg = ParallelPSOArray(100)
```

# Limitations

Running the optimization updates the global best positions with possible thread races.
This is the price to be paid to fuse all the updates into a single kernel. Techniques such as queue lock and atomic
updates can be used to fix this.

"""
struct ParallelPSOArray{T, G, H} <: PSOAlgorithm
    num_particles::Int
    θ::T
    γ::G
    h::H
end

"""
    SerialPSO(num_particles; θ = θ_default, γ = γ_default, h = sqrt)

Serial Particle Swarm Optimization on a CPU.

# Arguments

- `num_particles`: Number of particles in the swarm.

# Keywords

- `θ`: PSO coefficient schedule.
- `γ`: PSO velocity update coefficient schedule.
- `h`: Transformation applied in the update rule.

# Examples

```julia
using ParallelParticleSwarms

alg = SerialPSO(100)
```

"""
struct SerialPSO{T, G, H} <: PSOAlgorithm
    num_particles::Int
    θ::T
    γ::G
    h::H
end

function ParallelPSOKernel(
        num_particles::Int;
        global_update = true, backend = CPU(), θ = θ_default, γ = γ_default, h = sqrt,
        workgroupsize = 256
    )
    return ParallelPSOKernel(
        num_particles, global_update, backend, θ, γ, h, workgroupsize
    )
end

function ParallelSyncPSOKernel(
        num_particles::Int;
        backend = CPU(), θ = θ_default, γ = γ_default, h = sqrt,
        workgroupsize = 256, competitive = false, refine = false, φ = 0.05
    )
    return ParallelSyncPSOKernel(
        num_particles, backend, θ, γ, h, workgroupsize, Bool(competitive), Bool(refine),
        Float64(φ)
    )
end

ParallelSyncPSOKernel(num_particles::Int, backend, θ, γ, h, workgroupsize::Int) =
    ParallelSyncPSOKernel(num_particles; backend, θ, γ, h, workgroupsize)
ParallelSyncPSOKernel{B, T, G, H}(num_particles, backend, θ, γ, h, workgroupsize) where {B, T, G, H} =
    ParallelSyncPSOKernel{B, T, G, H}(num_particles, backend, θ, γ, h, workgroupsize, false, false, 0.05)

function ParallelPSOArray(num_particles::Int; θ = θ_default, γ = γ_default, h = sqrt)
    return ParallelPSOArray(num_particles, θ, γ, h)
end

function SerialPSO(num_particles::Int; θ = θ_default, γ = γ_default, h = sqrt)
    return SerialPSO(num_particles, θ, γ, h)
end

SciMLBase.allowsbounds(::PSOAlgorithm) = true
SciMLBase.allowsconstraints(::PSOAlgorithm) = true

"""
    BFGS()

Local Broyden refinement used by [`HybridPSO`](@ref).
"""
struct BFGS end

"""
    HybridPSO(; backend = CPU(), pso = ParallelPSOKernel(100; global_update = false, backend),
        local_opt = SimpleLBFGS(), polish = nothing)

Run a particle-swarm search followed by local refinement.

# Keywords

- `backend`: KernelAbstractions backend used by the particle-swarm stage.
- `pso`: Particle-swarm algorithm used to generate local starting points.
- `local_opt`: `SimpleLBFGS` (projected Strong-Wolfe L-BFGS from
  SimpleOptimization.jl) or [`BFGS`](@ref) local refinement algorithm.
- `polish`: Optional derivative-free polish after `local_opt`, e.g.
  [`NelderMeadPolish`](@ref). Defaults to `nothing` (no polish).
"""
struct HybridPSO{Backend, LocalOpt} <: HybridPSOAlgorithm{LocalOpt}
    pso::PSOAlgorithm
    local_opt::LocalOpt
    backend::Backend
    polish::Union{Nothing, NelderMeadPolish}
end

HybridPSO{Backend, LocalOpt}(pso, local_opt, backend) where {Backend, LocalOpt} =
    HybridPSO{Backend, LocalOpt}(pso, local_opt, backend, nothing)
HybridPSO(pso, local_opt, backend) = HybridPSO(pso, local_opt, backend, nothing)

function HybridPSO(;
        backend = CPU(),
        pso = ParallelParticleSwarms.ParallelPSOKernel(100; global_update = false, backend),
        local_opt = SimpleLBFGS(),
        polish = nothing
    )
    return HybridPSO(pso, local_opt, backend, polish)
end

SciMLBase.allowsbounds(::HybridPSOAlgorithm{LocalOpt}) where {LocalOpt} = true
