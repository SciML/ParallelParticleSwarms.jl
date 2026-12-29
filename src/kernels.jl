# PSO acceleration coefficients. Kept as constants rather than `@kernel` keyword arguments:
# a keyword argument splits the kernel into a separate, non-inlined body function, and
# passing `prob` to it makes every GPU thread copy `prob` from parameter space onto its stack.
const PSO_C1 = 1.4962f0
const PSO_C2 = 1.4962f0

# StaticArrays' `rand(::Type{<:SArray})` is not inlined on the GPU, so each call returns its
# result through a stack slot.
@inline rand_static(::Type{S}) where {S <: SArray} =
    S(ntuple(_ -> rand(eltype(S)), Val(length(S))))

@inline rand_factor(v::SArray) = rand_static(typeof(v))
@inline rand_factor(v::Vector) = rand(eltype(v), length(v))

@inline function update_particle_state(
        particle, prob, gbest, w, c1, c2, iter, opt, pbest = particle.best_position
    )
    updated_velocity = w .* particle.velocity .+
        c1 .* rand_factor(particle.velocity) .*
        (
        pbest -
            particle.position
    ) .+
        c2 .* rand_factor(particle.velocity) .*
        (gbest.position - particle.position)

    @set! particle.velocity = updated_velocity

    @set! particle.position = particle.position + particle.velocity

    update_pos = max.(particle.position, prob.lb)
    update_pos = min.(update_pos, prob.ub)
    @set! particle.position = update_pos

    particle = handle_constraints(particle, prob, iter, opt)

    if particle.cost < particle.best_cost
        @set! particle.best_position = particle.position
        @set! particle.best_cost = particle.cost
    end
    return particle
end

# Competitive learning (Cheng & Jin, 2015): in each random pair the loser learns from the
# winner and the swarm mean, weighted by `opt.φ`. `prev` is the generation's snapshot, so both
# see the same costs.

@inline function competitive_update(particle, i, (prev, pairs, x̄, refine, g), prob, opt)
    particle = rescore(particle, prob, g, opt, prob.f.cons)
    j = partner(i, length(prev), pairs)
    if j != 0
        @inbounds rival = score(prev[j], prob, g, opt, prob.f.cons)
        if isless((rival.cost, j), (particle.cost, i))
            S = typeof(particle.velocity)
            particle = update_particle_state(
                particle, prob, rival, rand_static(S), eltype(S)(opt.φ), one(eltype(S)), g, opt, x̄
            )
            particle = record_best(particle)
        end
    end
    return refine ? refine_best(particle, prev, prob, g, opt) : particle
end

# Pairs are computed per thread: a keyed Feistel permutation of 0:n-1 (cycle-walked from
# 0:2^2h-1) gives each particle a position, and positions 2k and 2k + 1 are partners.
pairing(n) = (ntuple(_ -> rand(UInt32), Val(8)), max(1, cld(ndigits(n - 1; base = 2), 2)))

# Round function with a full-avalanche finalizer (MurmurHash3's fmix32), so that every partner
# is about equally likely.
@inline function _mix(x, k)
    y = x ⊻ k
    y ⊻= y >> 16
    y *= 0x85ebca6b
    y ⊻= y >> 13
    y *= 0xc2b2ae35
    return y ⊻ (y >> 16)
end

@inline function _feistel(x, keys, h, mask, inverse)
    l, r = x >> h, x & mask
    for k in (inverse ? reverse(keys) : keys)
        l, r = inverse ? (r ⊻ (_mix(l, k) & mask), l) : (r, l ⊻ (_mix(r, k) & mask))
    end
    return (l << h) | r
end

# Partner of particle `i`, or 0 for the one left out when n is odd.
@inline function partner(i, n, (keys, h))
    mask = (one(UInt32) << h) - one(UInt32)
    s = _feistel(UInt32(i - 1), keys, h, mask, false)
    while s >= n
        s = _feistel(s, keys, h, mask, false)
    end
    s ⊻= one(UInt32)
    s < n || return 0
    t = _feistel(s, keys, h, mask, true)
    while t >= n
        t = _feistel(t, keys, h, mask, true)
    end
    return Int(t) + 1
end

# Refinement runs: every particle tries x_a + F (x_b - x_c) of three sampled personal bests,
# crossed with its own best, and keeps it as its best if no worse. Bests stay spread over many
# valleys while the swarm converges (DEPSO, Zhang & Xie 2003).
@inline function refine_best(particle, prev, prob, g, opt)
    S = typeof(particle.position)
    T = eltype(S)
    n = length(prev)
    pick() = @inbounds prev[rand_index(n)].best_position
    F, CR = cauchy_draw(T(0.65), T(1)), cauchy_draw(T(0.1), T(0.95))
    y = pick() .+ F .* (pick() .- pick())
    jr = rand_index(length(S))
    take = SVector(ntuple(d -> d == jr || rand(T) < CR, Val(length(S))))
    trial = particle
    @set! trial.position = min.(max.(S(ifelse.(take, y, particle.best_position)), prob.lb), prob.ub)
    trial = handle_constraints(trial, prob, g, opt)
    isless(particle.best_cost, trial.cost) && return particle
    @set! particle.best_position = trial.position
    @set! particle.best_cost = trial.cost
    return particle
end

# Uniform draw from 1:n (n ≤ 2^32) by rejection on a random word, so that the count is never
# rounded to the coordinate type.
@inline function rand_index(n)
    m = UInt32(n)
    t = (zero(UInt32) - m) % m
    while true
        r = rand(UInt32)
        r >= t && return Int(r % m) + 1
    end
    return 0
end

# Cauchy(a or b, 0.1), resampled until positive and capped at 1 (as in adaptive DE).
@inline function cauchy_draw(a::T, b::T) where {T}
    while true
        v = (rand(T) < T(0.5) ? a : b) + T(0.1) * tan(T(π) * (rand(T) - T(0.5)))
        v >= one(T) && return one(T)
        v > zero(T) && return v
    end
    return
end

# `isless` orders NaN last, so a finite cost replaces a NaN best.
@inline function record_best(particle)
    if isless(particle.cost, particle.best_cost)
        @set! particle.best_position = particle.position
        @set! particle.best_cost = particle.cost
    end
    return particle
end

# Cost under generation `g`'s penalty weight (no-op without constraints). The weight can
# reorder a particle's two points, so `rescore` also records the cheaper one as its best.
@inline score(particle, prob, g, opt, ::Nothing) = particle
@inline score(particle, prob, g, opt, cons) = handle_constraints(particle, prob, g, opt)
@inline rescore(particle, prob, g, opt, ::Nothing) = particle
@inline function rescore(particle, prob, g, opt, cons)
    particle = handle_constraints(particle, prob, g, opt)
    best = particle
    @set! best.position = particle.best_position
    @set! particle.best_cost = handle_constraints(best, prob, g, opt).cost
    return record_best(particle)
end

@inline function handle_constraints(particle, prob, iter, opt)
    if !isnothing(prob.f.cons)
        penalty = calc_penalty(particle.position, prob, iter + 1, opt.θ, opt.γ, opt.h)
        @set! particle.cost = prob.f(particle.position, prob.p) + penalty
    else
        @set! particle.cost = prob.f(particle.position, prob.p)
    end
    return particle
end

@kernel function update_particle_states!(
        prob,
        gpu_particles::AbstractArray{SPSOParticle{T1, T2}}, gbest_ref, w,
        opt::ParallelPSOKernel, lock::AbstractArray{UInt32}
    ) where {T1, T2}
    i = @index(Global, Linear)
    tidx = @index(Local, Linear)

    @uniform gs = @groupsize()[1]
    @uniform n = length(gpu_particles)

    queue_cost = @localmem T2 (gs)
    queue_idx = @localmem Int32 (gs)
    queue_num = @localmem UInt32 1

    particle = @private SPSOParticle{T1, T2} 1

    if i <= n
        @inbounds particle[1] = gpu_particles[i]
    end
    if tidx == 1
        queue_num[1] = UInt32(0)
    end

    @synchronize

    if i <= n
        @inbounds particle[1] = update_particle_state(
            particle[1],
            prob,
            gbest_ref[1],
            w,
            PSO_C1,
            PSO_C2,
            i,
            opt
        )
        @inbounds gpu_particles[i] = particle[1]
        @inbounds if particle[1].best_cost < gbest_ref[1].cost
            q = @atomic queue_num[1] += UInt32(1)
            @inbounds queue_cost[q] = particle[1].best_cost
            @inbounds queue_idx[q] = Int32(i)
        end
    end

    @synchronize

    if tidx == 1 && queue_num[1] > 0
        best = 1
        for j in 2:queue_num[1]
            @inbounds if queue_cost[j] < queue_cost[best]
                best = j
            end
        end
        @inbounds p = gpu_particles[queue_idx[best]]
        cand = SPSOGBest(p.best_position, p.best_cost)

        while true
            res = @atomicreplace lock[1] UInt32(0) => UInt32(1)
            if res.success
                break
            end
        end

        @inbounds if cand.cost < gbest_ref[1].cost
            gbest_ref[1] = cand
        end

        @atomicreplace lock[1] UInt32(1) => UInt32(0)
    end
end

@kernel function update_particle_states!(
        prob,
        gpu_particles::AbstractArray{SPSOParticle{T1, T2}}, block_particles, gbest, w,
        opt::ParallelSyncPSOKernel, competition
    ) where {T1, T2}
    i = @index(Global, Linear)
    tidx = @index(Local, Linear)
    gidx = @index(Group, Linear)

    @uniform gs = @groupsize()[1]
    @uniform n = length(gpu_particles)

    costs = @localmem T2 (gs)
    idxs = @localmem Int32 (gs)

    # Rank with `isless` so NaN sorts after every number. Padding (i > n) fills the
    # block's highest slots with NaN, and a slot only takes a higher slot's candidate
    # when it is strictly less, so padding never displaces a real particle.
    @inbounds costs[tidx] = convert(T2, NaN)
    @inbounds idxs[tidx] = Int32(0)

    if i <= n
        @inbounds particle = gpu_particles[i]
        particle = competition === nothing ?
            update_particle_state(particle, prob, gbest, w, PSO_C1, PSO_C2, i, opt) :
            competitive_update(particle, i, competition, prob, opt)
        @inbounds gpu_particles[i] = particle
        @inbounds costs[tidx] = particle.best_cost
        @inbounds idxs[tidx] = Int32(tidx)
    end

    nactive = @private Int 1
    half = @private Int 1
    nactive[1] = gs
    while nactive[1] > 1
        half[1] = cld(nactive[1], 2)
        @synchronize
        if tidx <= nactive[1] - half[1]
            @inbounds if isless(costs[tidx + half[1]], costs[tidx])
                costs[tidx] = costs[tidx + half[1]]
                idxs[tidx] = idxs[tidx + half[1]]
            end
        end
        nactive[1] = half[1]
    end

    @synchronize

    if tidx == 1
        @inbounds win = idxs[1]
        if win == 0
            @inbounds block_particles[gidx] = SPSOGBest(
                gbest.position, convert(T2, Inf)
            )
        else
            @inbounds p = gpu_particles[i - tidx + win]
            @inbounds block_particles[gidx] = SPSOGBest(p.best_position, p.best_cost)
        end
    end
end

# Why you say we need a different code for CPUs for sync version? Turns out
# that you cannot do reduction within a kernel due to some bugs in KA.jl
# https://github.com/JuliaGPU/KernelAbstractions.jl/issues/330
@kernel function update_particle_states!(
        prob, gpu_particles, gbest, w,
        opt::ParallelSyncPSOKernel{Backend, T, G, H}, competition
    ) where {Backend <: CPU, T, G, H}
    i = @index(Global, Linear)

    @inbounds particle = gpu_particles[i]

    particle = competition === nothing ?
        update_particle_state(particle, prob, gbest, w, PSO_C1, PSO_C2, i, opt) :
        competitive_update(particle, i, competition, prob, opt)

    @inbounds gpu_particles[i] = particle
end

@kernel function update_particle_states_async!(
        prob,
        gpu_particles,
        gbest_ref,
        w, wdamp, maxiters, opt
    )
    i = @index(Global, Linear)

    if i <= length(gpu_particles)
        gbest = gbest_ref[1]

        ## Access the particle
        @inbounds particle = gpu_particles[i]

        ## Run all generations
        for iter in 1:maxiters
            particle = update_particle_state(particle, prob, gbest, w, PSO_C1, PSO_C2, iter, opt)
            if particle.best_cost < gbest.cost
                @set! gbest.position = particle.best_position
                @set! gbest.cost = particle.best_cost
            end
            w = w * wdamp
        end

        @inbounds gpu_particles[i] = particle
        @inbounds gbest_ref[1] = gbest
    end
end
