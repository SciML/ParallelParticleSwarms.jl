using ParallelParticleSwarms, KernelAbstractions, StaticArrays, Test

include("./utils.jl")

@testset "parameter_estim_ode! particle update clamps each coordinate to the box" begin
    lb = SVector(-10.0f0, -10.0f0)
    ub = SVector(10.0f0, 10.0f0)
    positions = [SVector(5.0f0, -20.0f0), SVector(-20.0f0, 5.0f0), SVector(20.0f0, -20.0f0)]
    update! = ParallelParticleSwarms.ode_update_particle_states!(backend)
    for x in positions
        particle = ParallelParticleSwarms.SPSOParticle(x, zero(x), Inf32, x, Inf32)
        single = KernelAbstractions.allocate(backend, typeof(particle), 1)
        copyto!(single, [particle])
        update!(
            single, lb, ub, ParallelParticleSwarms.SPSOGBest(x, Inf32), 0.0f0;
            ndrange = 1
        )
        KernelAbstractions.synchronize(backend)
        @test Array(single)[1].position == clamp.(x, lb, ub)
    end
end

@testset "ODE PSO loss reduction on the selected backend" begin
    data_host = [SVector(1.0f0, 2.0f0), SVector(-1.0f0, 1.0f0)]
    us_host = reshape(
        [SVector(0.0f0, 1.0f0), SVector(1.0f0, 1.0f0), SVector(1.0f0, 2.0f0), SVector(0.0f0, 0.0f0)],
        2, 2
    )
    data = KernelAbstractions.allocate(backend, eltype(data_host), size(data_host))
    us = KernelAbstractions.allocate(backend, eltype(us_host), size(us_host))
    copyto!(data, data_host)
    copyto!(us, us_host)

    for dims in ((2,), (1, 2))
        losses = KernelAbstractions.allocate(backend, Float32, dims)
        @test ParallelParticleSwarms._reduce_losses!(losses, data, us) === losses
        @test vec(Array(losses)) == Float32[6, 2]
    end
end
