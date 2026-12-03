# Batched against looped refits of one block problem on the GPU, at the sizes
# of the MethaneSAT sandbox (m = 8100, nx = 2200, nz = 350, dense), in Float64 and Float32.
# Each refit has its own random L1 weights and its own random half of the
# rows (randomized LASSO for stability selection).
#
# Run from an environment with Prism and CUDA:
#   julia --project=<env> benchmark/gpu_batched_fista.jl [device name fragment]
using Prism, CUDA, LinearAlgebra, Random, Printf
using Base.CoreLogging: with_logger, NullLogger

fragment = isempty(ARGS) ? "Blackwell" : ARGS[1]
device = only(d for d in CUDA.devices() if occursin(fragment, CUDA.name(d)))
CUDA.device!(device)
println("device: ", CUDA.name(device))

rng = MersenneTwister(1)
m, nx, nz = 8100, 2200, 350
# Smooth nonnegative columns, as footprints are, so the problem is ill conditioned.
grid = range(0, 1; length=m)
column(center, width) = exp.(-((grid .- center) ./ width) .^ 2)
A = reduce(hcat, [column(rand(rng), 0.01 + 0.05 * rand(rng)) for _ in 1:nx])
Bz = reduce(hcat, [column(rand(rng), 0.1 + 0.3 * rand(rng)) for _ in 1:nz])
truth = zeros(nx); truth[randperm(rng, nx)[1:40]] .= 5 .* rand(rng, 40)
b = A * truth .+ Bz * rand(rng, nz) .+ 0.05 .* randn(rng, m)
ridge = 1.0
stop = DualGapStop(maxiter=20_000)

function members(count)
    weights = 1 ./ (0.5 .+ 0.5 .* rand(rng, nx, count))
    halves = zeros(m, count)
    for k in 1:count
        halves[randperm(rng, m)[1:m ÷ 2], k] .= 1
    end
    return weights, halves
end

function benchmark(T, sets)
    gA, gB, gb = CuArray{T}(A), CuArray{T}(Bz), CuArray{T}(b)
    base = BlockLassoRidgeProblem(gA, gB, gb; constraint=:nonnegative)
    gamma = T(ridge)
    lambda = T(0.05) * lambda_grid(base, gamma)[1]

    # The loop that the batched solver replaces: one device problem per
    # refit, with its rows scaled by the 0/1 mask.
    function looped(weights, halves)
        iterations, converged = 0, 0
        for k in axes(weights, 2)
            rows = CuArray{T}(halves[:, k])
            problem = BlockLassoRidgeProblem(rows .* gA, rows .* gB, rows .* gb;
                                             constraint=:nonnegative,
                                             penalty=WeightedL1(T.(weights[:, k])))
            fit = solve(problem, FISTA(; stop), lambda, gamma)
            iterations += fit.iterations
            converged += fit.converged
            CUDA.unsafe_free!(rows)
        end
        return iterations, converged
    end

    batched(weights, halves) =
        solve(BatchedProblem(base; penalty_weights=weights, row_weights=halves),
              FISTA(; stop), lambda, gamma)

    # Compile, including the device kernels that only run once members stop
    # at different iterations.
    looped(sets[2][1][:, 1:1], sets[2][2][:, 1:1])
    batched(sets[2][1][:, 1:4], sets[2][2][:, 1:4])
    println(T)
    @printf("%5s %11s %12s %8s %11s %12s %10s %10s %9s\n", "B", "looped [s]",
            "batched [s]", "speedup", "loop iters", "batch iters", "loop conv",
            "batch conv", "max kkt/λ")
    for (weights, halves) in sets
        width = size(weights, 2)
        # Best of three (one for the long loop): the first run after a change
        # of size also pays for device memory that the pool has to find.
        t_loop, t_batch = Inf, Inf
        loop_iterations = loop_converged = 0
        fit = nothing
        for _ in 1:(width >= 100 ? 1 : 3)
            GC.gc(); CUDA.reclaim()
            t_loop = min(t_loop, CUDA.@elapsed((loop_iterations, loop_converged) = looped(weights, halves)))
        end
        for _ in 1:3
            GC.gc(); CUDA.reclaim()
            t_batch = min(t_batch, CUDA.@elapsed(fit = batched(weights, halves)))
        end
        @printf("%5d %11.2f %12.2f %7.1fx %11d %12d %10d %10d %9.1e\n", width,
                t_loop, t_batch, t_loop / t_batch, loop_iterations,
                sum(fit.iterations), loop_converged, count(fit.converged),
                maximum(fit.kkt_ratio))
    end
end

with_logger(NullLogger()) do
    sets = [members(count) for count in (1, 10, 100)]
    for T in (Float64, Float32)
        benchmark(T, sets)
    end
end
