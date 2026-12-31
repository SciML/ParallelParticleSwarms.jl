module ParallelParticleSwarms

import Adapt
import Adapt: adapt
import ADTypes: AutoEnzyme, AutoForwardDiff
import Atomix: @atomic, @atomicreplace
import Enzyme: autodiff, autodiff_deferred, Active, Reverse, Const, Duplicated, make_zero!
import DiffEqGPU: GPUTsit5, vectorized_solve, vectorized_asolve
import ForwardDiff
import KernelAbstractions
import KernelAbstractions: CPU, @groupsize, @index, @kernel, @localmem, @private,
    @synchronize, @uniform, get_backend
import LineSearch: StrongWolfeLineSearch
import NonlinearSolveBase.Utils as NLBUtils
# Loaded for its `solve(::OptimizationProblem, alg, ...)` method, which applies the
# `allowsbounds`/`allowsconstraints` checks before forwarding to `SciMLBase.__solve`.
# Nothing is imported from it by name.
import OptimizationBase
import PrecompileTools: @compile_workload, @setup_workload
import QuasiMonteCarlo
import QuasiMonteCarlo: LatinHypercubeSample, SamplingAlgorithm
import SciMLBase
import SciMLBase: ImmutableNonlinearProblem, NonlinearFunction, OptimizationFunction,
    OptimizationProblem, OptimizationStats, init, remake, reinit!, solve, solve!
# The rest of the SciML common optimization interface that ParallelParticleSwarms
# reexports (see the second `export` below), so that `using ParallelParticleSwarms` on
# its own is enough to build an `OptimizationProblem`, run the
# `init`/`reinit!`/`solve!` cache workflow, and inspect the result. Everything stays
# owned and documented upstream in SciMLBase.
import SciMLBase: NullParameters, OptimizationSolution, ReturnCode, successful_retcode
import Setfield: @set!
import SimpleNonlinearSolve: SimpleBroyden
import SimpleOptimization
import SimpleOptimization: SimpleLBFGS
import StaticArrays
import StaticArrays: @SArray, MVector, SArray, SVector

## Use lb and ub either as StaticArray or pass them separately as CuArrays
## Passing as CuArrays makes more sense, or maybe SArray? The based on no. of dimension
struct SPSOParticle{T1, T2 <: eltype(T1)}
    position::T1
    velocity::T1
    cost::T2
    best_position::T1
    best_cost::T2
end
struct SPSOGBest{T1, T2 <: eltype(T1)}
    position::T1
    cost::T2
end

mutable struct MPSOParticle{T, P <: AbstractArray{T}, V <: AbstractArray{T}, B <: AbstractArray{T}}
    position::P
    velocity::V
    cost::T
    best_position::B
    best_cost::T
end
mutable struct MPSOGBest{T, P <: AbstractArray{T}}
    position::P
    cost::T
end

## required overloads for min or max computation on particles
function Base.isless(
        a::ParallelParticleSwarms.SPSOParticle{T1, T2},
        b::ParallelParticleSwarms.SPSOParticle{T1, T2}
    ) where {T1, T2}
    return a.best_cost < b.best_cost
end

function Base.isless(
        a::ParallelParticleSwarms.SPSOGBest{T1, T2},
        b::ParallelParticleSwarms.SPSOGBest{T1, T2}
    ) where {T1, T2}
    return a.cost < b.cost
end

# Reduce over scalar costs instead of whole particles: large-dimension particles
# overflow GPU shared memory in `minimum`, giving a zero-thread launch.
# Candidates are ranked by `isless` on (cost, index): NaN sorts after every number,
# including Inf, so it only wins when all costs are NaN, and ties go to the lowest
# index. An all-NaN population therefore yields the first particle.
_cost(p::SPSOParticle) = p.best_cost
_cost(g::SPSOGBest) = g.cost

_min_cost_index(a, b) = isless(b, a) ? b : a

# Identity for `_min_cost_index`: ranks after every (cost, index) candidate.
_worst_cost(::Type{T}) where {T <: AbstractFloat} = T(NaN)
_worst_cost(::Type{T}) where {T} = typemax(T)

function _best_particle(ps)
    costs = map(_cost, ps)
    init = (_worst_cost(eltype(costs)), typemax(Int))
    _, i = mapreduce(tuple, _min_cost_index, costs, eachindex(costs); init)
    return Array(view(ps, i:i))[1]
end

function _best_particle(ps::Array)
    best = firstindex(ps)
    @inbounds for i in eachindex(ps)
        if isless(_cost(ps[i]), _cost(ps[best]))
            best = i
        end
    end
    return @inbounds ps[best]
end

function Base.typemax(::Type{ParallelParticleSwarms.SPSOParticle{T1, T2}}) where {T1, T2}
    return ParallelParticleSwarms.SPSOParticle{T1, T2}(
        similar(T1),
        similar(T1),
        typemax(T2),
        similar(T1),
        typemax(T2)
    )
end

function Base.typemax(::Type{ParallelParticleSwarms.SPSOGBest{T1, T2}}) where {T1, T2}
    return ParallelParticleSwarms.SPSOGBest{T1, T2}(
        similar(T1),
        typemax(T2)
    )
end

include("./nelder_mead.jl")
include("./algorithms.jl")
include("./utils.jl")
include("./ode_pso.jl")
include("./kernels.jl")
include("./lowerlevel_solve.jl")
include("init.jl")
include("./solve.jl")
include("./lbfgs.jl")
include("./bfgs.jl")
include("./hybrid.jl")
include("./precompilation.jl")

export ParallelPSOKernel,
    ParallelSyncPSOKernel, ParallelPSOArray, SerialPSO, PSOAlgorithm, HybridPSO,
    SimpleLBFGS, BFGS, NelderMeadPolish, pso_solve

# Reexported SciML common optimization interface; approved via `reexports_allow` in
# test/qa/qa.jl.
export NullParameters, OptimizationFunction, OptimizationProblem, OptimizationSolution,
    OptimizationStats, ReturnCode, init, reinit!, remake, solve, solve!,
    successful_retcode
end
