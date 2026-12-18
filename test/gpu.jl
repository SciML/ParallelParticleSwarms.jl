using ParallelParticleSwarms, StaticArrays, SciMLBase, Test, LinearAlgebra, Random,
    BlackBoxOptimizationBenchmarking

include("./utils.jl")

@testset "Rosenbrock GPU tests $(N)" for N in 2:4
    Random.seed!(1234)

    ## Solving the rosenbrock problem
    lb = @SArray ones(Float32, N)
    lb = -1 * lb
    ub = @SArray fill(Float32(10.0), N)

    function rosenbrock(x, p)
        res = zero(eltype(x))
        for i in 1:(length(x) - 1)
            res += p[2] * (x[i + 1] - x[i]^2)^2 + (p[1] - x[i])^2
        end
        res
    end

    x0 = @SArray zeros(Float32, N)
    p = @SArray Float32[1.0, 100.0]

    # Use out-of-place form {false} since SVector is immutable
    opt_f = OptimizationFunction{false}(rosenbrock)
    prob = OptimizationProblem(opt_f, x0, p; lb = lb, ub = ub)

    n_particles = 5000

    sol = solve(prob, ParallelPSOKernel(n_particles; backend), maxiters = 500)

    @test prob.f(prob.u0, prob.p) > sol.objective

    @test sol.objective < 2.0e-3

    @test sol.retcode == ReturnCode.Default

    sol = solve(
        prob,
        ParallelPSOKernel(n_particles; backend, global_update = false),
        maxiters = 1000
    )

    @test prob.f(prob.u0, prob.p) > sol.objective

    @test sol.retcode == ReturnCode.Default

    sol = solve(
        prob,
        ParallelSyncPSOKernel(n_particles; backend),
        maxiters = 500
    )

    @test prob.f(prob.u0, prob.p) > sol.objective

    @test sol.objective < 6.0e-4
end

@testset "reduction is dimension-independent" begin
    Random.seed!(1234)
    n_particles = 512
    for D in (3, 10, 30, 128)
        lb = SVector{D, Float64}(ntuple(_ -> -5.0, Val(D)))
        ub = SVector{D, Float64}(ntuple(_ -> 5.0, Val(D)))
        x0 = zero(lb)
        optf = OptimizationFunction{false}((x, p) -> sum(abs2, x), SciMLBase.NoAD())
        prob = OptimizationProblem{false}(optf, x0, nothing; lb, ub)
        for opt in (
                ParallelSyncPSOKernel(n_particles; backend),
                ParallelSyncPSOKernel(n_particles; backend, competitive = true),
                ParallelPSOKernel(n_particles; backend, global_update = true),
                # Ragged population: the last workgroup is only partly filled.
                ParallelPSOKernel(257; backend, global_update = false),
            )
            sol = solve(prob, opt; maxiters = 100)
            @test isfinite(sol.objective)
        end
        for opt in (
                ParallelSyncPSOKernel(1024; backend, workgroupsize = 1024),
                ParallelPSOKernel(
                    1024; backend, global_update = true, workgroupsize = 1024
                ),
                ParallelPSOKernel(
                    1024; backend, global_update = false, workgroupsize = 1024
                ),
            )
            sol = solve(prob, opt; maxiters = 20)
            @test isfinite(sol.objective)
        end
    end
end

@testset "best particle ranks NaN last and breaks ties by index" begin
    # Each candidate's position encodes its index, so the winner is identifiable even
    # when its cost is NaN.
    cases = [
        [NaN, Inf] => 2,
        [Inf, NaN] => 1,
        [NaN, 3.0, NaN, 1.0, 2.0] => 4,
        [1.0, -Inf, NaN] => 2,
        [NaN, NaN, NaN] => 1,
        [9.0, 1.0, 1.0, 9.0] => 2,
    ]
    pos(i) = SVector(Float64(i), Float64(i))
    for (costs, winner) in cases
        particles = [
            ParallelParticleSwarms.SPSOParticle(pos(i), pos(i), c, pos(i), c)
                for (i, c) in enumerate(costs)
        ]
        gbests = [
            ParallelParticleSwarms.SPSOGBest(pos(i), c) for (i, c) in enumerate(costs)
        ]
        best = ParallelParticleSwarms._best_particle(
            ParallelParticleSwarms.adapt(backend, particles)
        )
        @test best.best_position == pos(winner)
        @test isequal(best.best_cost, costs[winner])
        best = ParallelParticleSwarms._best_particle(
            ParallelParticleSwarms.adapt(backend, gbests)
        )
        @test best.position == pos(winner)
        @test isequal(best.cost, costs[winner])
    end
end

@testset "NaN costs never win the block reduction" begin
    Random.seed!(1234)
    D = 4
    lb = SVector{D, Float64}(ntuple(_ -> -5.0, Val(D)))
    ub = SVector{D, Float64}(ntuple(_ -> 5.0, Val(D)))
    x0 = zero(lb)
    # About half the initial particles start (and stay) at a NaN personal best.
    optf = OptimizationFunction{false}(
        (x, p) -> x[1] < 0 ? NaN : sum(abs2, x), SciMLBase.NoAD()
    )
    prob = OptimizationProblem{false}(optf, x0, nothing; lb, ub)
    for opt in (
            ParallelSyncPSOKernel(64; backend, workgroupsize = 64),
            ParallelSyncPSOKernel(100; backend, workgroupsize = 32),
            ParallelSyncPSOKernel(100; backend, workgroupsize = 32, competitive = true),
            ParallelPSOKernel(100; backend, global_update = true, workgroupsize = 32),
            ParallelPSOKernel(100; backend, global_update = false, workgroupsize = 32),
        )
        sol = solve(prob, opt; maxiters = 5)
        @test isfinite(sol.objective)
        @test sol.u[1] >= 0
    end
end

@testset "block argmin matches brute force" begin
    Random.seed!(1234)
    D = 10
    lb = SVector{D, Float64}(ntuple(_ -> -5.0, Val(D)))
    ub = SVector{D, Float64}(ntuple(_ -> 5.0, Val(D)))
    x0 = zero(lb)
    # `floor(abs(x[1]))` is 0 across a whole slab, so many particles tie at the minimum.
    for f in ((x, p) -> sum(abs2, x), (x, p) -> floor(abs(x[1]))),
            n in (10, 100, 5000),
            opt_f in (
                n -> ParallelSyncPSOKernel(n; backend),
                n -> ParallelSyncPSOKernel(n; backend, competitive = true),
                n -> ParallelPSOKernel(n; backend, global_update = true),
                n -> ParallelPSOKernel(n; backend, global_update = false),
            )
        optf = OptimizationFunction{false}(f, SciMLBase.NoAD())
        prob = OptimizationProblem{false}(optf, x0, nothing; lb, ub)
        cache = init(prob, opt_f(n))
        sol = solve!(cache; maxiters = 5)
        particles = Array(cache.particles)
        best_cost = minimum(p -> p.best_cost, particles)
        # The reductions need not pick the lowest-index minimizer: the block tree and
        # the shared global best (which keeps its incumbent) may settle on any of them.
        minimizers = [p.best_position for p in particles if p.best_cost == best_cost]
        @test sol.u in minimizers
        # host f vs FMA-contracted kernel cost: each n-term sum of squares is within n*eps/2
        @test isapprox(sol.objective, best_cost; rtol = length(sol.u) * eps())
    end
end

@testset "competitive learning" begin
    Random.seed!(1234)
    PPS = ParallelParticleSwarms
    D = 5
    rastrigin(x, p) = 10length(x) + sum(x .^ 2 .- 10 .* cos.(2.0f0 * Float32(π) .* x))
    lb = SVector{D, Float32}(ntuple(_ -> -5.12f0, Val(D)))
    ub = -lb
    problem(f; kw...) = OptimizationProblem{false}(OptimizationFunction{false}(f; kw...), ub ./ 5, nothing; lb, ub)
    prob = problem(rastrigin)
    kernel(n; kw...) = ParallelSyncPSOKernel(n; backend, competitive = true, kw...)
    function step(prob, n; kw...)
        local cache = init(prob, kernel(n; kw...))
        before = Array(cache.particles)
        solve!(cache; maxiters = 1)
        return before, Array(cache.particles), cache
    end
    moved(before, after) = count(i -> before[i].position != after[i].position, eachindex(before))

    for refine in (false, true)
        @test solve(prob, kernel(1000; refine); maxiters = 1000).objective < 1.0f-3
    end
    hybrid = PPS.HybridPSO(; pso = kernel(1000), backend)
    @test solve(prob, hybrid; maxiters = 100, local_maxiters = 100).objective < 1.0f-3
    @test ParallelSyncPSOKernel(10, backend, PPS.θ_default, PPS.γ_default, sqrt, 256) ==
        ParallelSyncPSOKernel(10; backend)
    K = ParallelSyncPSOKernel{typeof(backend), typeof(PPS.θ_default), typeof(PPS.γ_default), typeof(sqrt)}
    @test K(10, backend, PPS.θ_default, PPS.γ_default, sqrt, 256) == ParallelSyncPSOKernel(10; backend)
    for φ in (0, 0.05f0, 1 // 20)
        @test kernel(10; φ).φ === Float64(φ)
    end

    # Only losers move, also when costs tie; refinement improves personal bests, not positions.
    for n in (2, 3, 101, 1000), p in (prob, problem((x, p) -> one(eltype(x))))
        @test moved(step(p, n)[1:2]...) == n ÷ 2
    end
    improved(before, after) = count(
        i -> before[i].position == after[i].position && after[i].best_cost < before[i].best_cost,
        eachindex(before)
    )
    before, after, _ = step(prob, 1000; refine = true)
    @test moved(before, after) == 500 && improved(before, after) > 0
    @test all(i -> after[i].best_cost <= before[i].best_cost, 1:1000)
    @test improved(step(prob, 1000)[1:2]...) == 0

    # φ pulls losers toward the swarm mean, so a larger φ contracts the swarm faster.
    function spread(φ)
        local cache = init(prob, kernel(1000; φ))
        solve!(cache; maxiters = 20)
        xs = [p.position for p in Array(cache.particles)]
        x̄ = sum(xs) / length(xs)
        return sum(x -> norm(x - x̄), xs) / length(xs)
    end
    @test spread(0.5) < spread(0.0)

    # Donor indices are drawn from the whole swarm, never rounded to the coordinate type:
    # Float16 cannot hold 65,536, and its spacing above 2,048 skips most indices.
    @test Set(PPS.rand_index(5) for _ in 1:1000) == Set(1:5)
    draws = [PPS.rand_index(65_536) for _ in 1:200_000]
    @test all(in(1:65_536), draws) && any(>(65_504), draws) && any(isodd, filter(>(4096), draws))
    if GROUP == "CPU"
        H = SVector{2, Float16}
        half = OptimizationProblem{false}(
            OptimizationFunction{false}((x, p) -> sum(abs2, x)), H(1, 1), nothing; lb = H(-2, -2), ub = H(2, 2)
        )
        cache = init(half, kernel(65_536; refine = true))
        solve!(cache; maxiters = 1)
        @test all(p -> isfinite(p.best_cost) && all(abs.(p.position) .<= 2), Array(cache.particles))
    end

    # Pairs are reciprocal and unrestricted; one particle sits out when n is odd.
    pairs(n) = (p = PPS.pairing(n); [PPS.partner(i, n, p) for i in 1:n])
    @test Set(pairs(6)[1] for _ in 1:200) == Set(2:6)
    counts = zeros(Int, 100)
    for _ in 1:20_000
        counts[PPS.partner(1, 100, PPS.pairing(100))] += 1
    end
    @test counts[1] == 0 && maximum(counts) < 2 * 20_000 / 99
    @test count(iszero, pairs(7)) == 1
    partner = pairs(50_000)
    @test all(i -> partner[partner[i]] == i, eachindex(partner))

    # A NaN particle loses and recovers.
    x1, x2 = SVector{1, Float32}(-0.9), SVector{1, Float32}(0.5)
    nanprob = OptimizationProblem{false}(
        OptimizationFunction{false}((x, p) -> x[1] < 0 ? NaN32 : x[1]^2), x2, nothing;
        lb = SVector{1, Float32}(-1), ub = SVector{1, Float32}(1)
    )
    cache = init(nanprob, kernel(2))
    fixture = [PPS.SPSOParticle(x1, zero(x1), NaN32, x1, NaN32), PPS.SPSOParticle(x2, zero(x2), 0.25f0, x2, 0.25f0)]
    copyto!(cache.particles, PPS.adapt(backend, fixture))
    solve!(cache; maxiters = 50)
    @test all(p -> isfinite(p.best_cost), Array(cache.particles))

    # The swarm mean of large coordinates does not overflow.
    big_lb, big_ub = 1.0f37 .+ zero(lb), 1.1f37 .+ zero(lb)
    big = OptimizationProblem{false}(OptimizationFunction{false}((x, p) -> sum(x) * 1.0f-38), big_lb, nothing; lb = big_lb, ub = big_ub)
    _, after, _ = step(big, 64)
    @test !any(p -> any(p.position .== big_ub), after)

    # Nor does the mean of identical Float64 coordinates next to the largest finite value.
    S2 = SVector{2, Float64}
    swarm(xs) = PPS.adapt(backend, [PPS.SPSOParticle(x, zero(x), 1.0, x, 1.0) for x in xs])
    xmax = S2(1, -1) .* prevfloat(floatmax(Float64))
    huge = OptimizationProblem{false}(
        OptimizationFunction{false}((x, p) -> one(eltype(x))), xmax, nothing;
        lb = S2(0, -floatmax(Float64)), ub = S2(floatmax(Float64), 0)
    )
    cache = init(huge, kernel(17))
    copyto!(cache.particles, swarm(fill(xmax, 17)))
    @test PPS.swarm_mean(cache.particles) == xmax
    solve!(cache; maxiters = 1)
    @test all(p -> p.position == xmax, Array(cache.particles))
    @test PPS.swarm_mean(swarm([S2(0, y) for y in (-1, 0.5, 0.25, 0.25)])) == S2(0, 0)

    # A penalty weight that reorders a particle's two points makes the cheaper one its best.
    S1 = SVector{1, Float32}
    reorder = OptimizationProblem{false}(
        OptimizationFunction{false}((x, p) -> 2.5f0 * (1 - x[1]); cons = (x, p) -> x), S1(0), nothing;
        lb = S1(0), ub = S1(1)
    )
    function best(generations)
        c = init(reorder, kernel(1; θ = one, γ = one, h = identity))
        copyto!(c.particles, PPS.adapt(backend, [PPS.SPSOParticle(S1(0), S1(0), 3.5f0, S1(1), 2.0f0)]))
        sol = solve!(c; maxiters = generations)
        q = Array(c.particles)[1]
        return q.best_position[1], q.best_cost, sol.u[1]
    end
    @test best(1) == (1, 4, 1)
    @test best(2) == (0, 5.5, 0)

    # An always-satisfied constraint does not change the trajectory.
    if GROUP == "CPU"
        trajectory(p) = (Random.seed!(7); c = init(p, kernel(101; refine = true)); solve!(c; maxiters = 5); map(q -> q.position, Array(c.particles)))
        @test trajectory(prob) == trajectory(problem(rastrigin; cons = (x, p) -> SVector(-one(eltype(x)))))
    end
end

@testset "Nelder-Mead polish inside the local-stage kernels" begin
    # Float32 sharp ridge with its minimum 0 at the origin. Both gradient-based local
    # stages stop short of it from these starts; the all-particle polish must finish it
    # in the kernel output itself, before any host-side selection or fallback polish.
    ridge(x, p) = x[1]^2 + 100 * sqrt(x[2]^2 + x[3]^2)
    T = Float32
    lb = SVector{3, T}(-5, -5, -5)
    ub = -lb
    starts = [
        SVector{3, T}(1, 0.5, -0.25), SVector{3, T}(-2, 1, 1),
        SVector{3, T}(3, -1, 2), SVector{3, T}(0.5, 2, -3),
    ]
    n = length(starts)
    raw = ParallelParticleSwarms.instantiate_gradient(ridge, ParallelParticleSwarms.AutoForwardDiff())
    polish = ParallelParticleSwarms._typed_polish(NelderMeadPolish(; all_particles = true), T)
    ls = ParallelParticleSwarms.StrongWolfeLineSearch(;
        autodiff = ParallelParticleSwarms.AutoForwardDiff(), c1 = T(1.0e-4), c2 = T(0.9), α_init = one(T),
        α_max = T(1.0e6), maxiters = 50, zoom_maxiters = 50
    )
    particles = ParallelParticleSwarms.adapt(
        backend, [ParallelParticleSwarms.SPSOParticle(s, zero(s), ridge(s, nothing), s, ridge(s, nothing)) for s in starts]
    )
    x0s = ParallelParticleSwarms.adapt(backend, starts)
    lbfgs = (pol) -> begin
        u, fx = similar(x0s), ParallelParticleSwarms.KernelAbstractions.allocate(backend, T, n)
        ParallelParticleSwarms.lbfgs_run!(backend)(
            ParallelParticleSwarms.as_svector_grad(raw), ridge, nothing, particles, u, fx, lb, ub, 100,
            T(1.0e-8), T(1.0e-8), ls, Val(10), pol;
            ndrange = n
        )
        ParallelParticleSwarms.KernelAbstractions.synchronize(backend)
        return Array(u), Array(fx)
    end
    broyden = (pol) -> begin
        u, fx = similar(x0s), ParallelParticleSwarms.KernelAbstractions.allocate(backend, T, n)
        ParallelParticleSwarms.simplebfgs_run!(backend)(
            ParallelParticleSwarms.as_svector_grad(ParallelParticleSwarms.BoundedGrad(raw, lb, ub)), ridge, nothing, x0s, u, fx,
            ParallelParticleSwarms.SimpleBroyden(; linesearch = ParallelParticleSwarms.StrongWolfeLineSearch()), 100,
            T(1.0e-8), T(1.0e-8), lb, ub, pol, true;
            ndrange = n
        )
        ParallelParticleSwarms.KernelAbstractions.synchronize(backend)
        return Array(u), Array(fx)
    end
    @testset "$name" for (name, run) in (("lbfgs_run!", lbfgs), ("simplebfgs_run!", broyden))
        _, base_fx = run(nothing)
        u, fx = run(polish)
        @test all(isfinite, base_fx)
        @test any(>(1.0f-6), base_fx)
        @test all(x -> all(lb .≤ x .≤ ub), u)
        @test all(fx .≤ base_fx)
        @test all(<(1.0f-6), fx)
        @test fx ≈ [ridge(x, nothing) for x in u]
    end
end

if GROUP == "CUDA"
    @testset "HybridPSO L-BFGS BBOB F8 CUDA" begin
        Random.seed!(42)
        D = 10
        f = bbob_suite(Val(D); seed = 1)[8]

        lb = SVector{D, Float32}(ntuple(_ -> -5.0f0, Val(D)))
        ub = SVector{D, Float32}(ntuple(_ -> 5.0f0, Val(D)))
        x0 = SVector{D, Float32}(ntuple(_ -> -5.0f0 + rand(Float32) * 10.0f0, Val(D)))
        optf = OptimizationFunction{false}((x, p) -> f(x), SciMLBase.NoAD())
        prob = OptimizationProblem{false}(optf, x0, nothing; lb, ub)

        sol = solve(
            prob,
            ParallelParticleSwarms.HybridPSO(;
                pso = ParallelSyncPSOKernel(5_000; backend),
                backend,
            );
            maxiters = 150,
            local_maxiters = 50,
            abstol = 1.0f-8,
            reltol = 1.0f-8,
        )

        @test isfinite(sol.objective)
        @test all(isfinite, sol.u)
        @test all(lb .≤ sol.u) && all(sol.u .≤ ub)
        @test Float32(sol.objective) - f.f_opt ≤ 1.0f-3
    end
end
