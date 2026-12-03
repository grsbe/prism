@testset "CUDA batched FISTA" begin
    rng = MersenneTwister(71)
    m, nx, nz, members = 50, 14, 3, 6
    stop = KKTStop(atol=1e-6, rtol=1e-4, check_every=10, maxiter=100_000)
    for T in (Float64, Float32), sparse_design in (false, true)
        A = randn(rng, T, m, nx)
        Bz = randn(rng, T, m, nz)
        b = A[:, 3] .* 2 .+ Bz * T[0.5, -0.3, 0.2] .+ T(0.05) .* randn(rng, T, m)
        W = T(0.3) .+ 2 .* rand(rng, T, nx, members)
        mask = T.(rand(rng, m, members) .> 0.4)
        to_gpu(M) = sparse_design ? CUDA.CUSPARSE.CuSparseMatrixCSR(sparse(M)) : CuArray(M)
        to_cpu(M) = sparse_design ? sparse(M) : M
        tolerance = T == Float64 ? 1e-4 : 2e-2
        for constraint in (:signed, :nonnegative)
            cpu_lasso = LassoProblem(to_cpu(A), b; constraint)
            gpu_lasso = LassoProblem(to_gpu(A), CuArray(b); constraint)
            cpu_block = BlockLassoRidgeProblem(to_cpu(A), to_cpu(Bz), b; constraint)
            gpu_block = BlockLassoRidgeProblem(to_gpu(A), to_gpu(Bz), CuArray(b); constraint)
            for (cpu_base, gpu_base, ridge) in ((cpu_lasso, gpu_lasso, ()),
                                                (cpu_block, gpu_block, (T(0.6),)))
                # CPU matrices given to a device problem are moved next to b.
                cpu_batch = BatchedProblem(cpu_base; penalty_weights=W, row_weights=mask)
                gpu_batch = BatchedProblem(gpu_base; penalty_weights=W, row_weights=mask)
                @test gpu_batch.penalty_weights isa CuArray{T}
                for method in (FISTA(; stop), FISTA())
                    cpu = solve(cpu_batch, method, T(0.9), ridge...)
                    gpu = solve(gpu_batch, method, T(0.9), ridge...)
                    @test all(cpu.converged) && all(gpu.converged)
                    @test gpu.x isa CuArray{T} && size(gpu.x) == (nx, members)
                    @test gpu.objective ≈ cpu.objective rtol=tolerance
                    @test gpu[2].x isa CuArray{T}
                    isempty(ridge) || @test gpu.z isa CuArray{T}
                end
                cpu_grid = lambda_grid(init(cpu_batch, FISTA(; stop), ridge...); n_lambdas=3)
                gpu_solver = init(gpu_batch, FISTA(; stop), ridge...)
                gpu_grid = lambda_grid(gpu_solver; n_lambdas=3)
                @test gpu_grid[1] ≈ cpu_grid[1] rtol=10 * tolerance
                @test length(solve_path!(gpu_solver, gpu_grid)) == 3
            end
            fold_ids = repeat(1:5, 10)
            ratios = T[1.0, 0.3, 0.1]
            cpu_cv = cross_validate(cpu_block, FISTA(; stop), T(0.6); fold_ids,
                                    lambda_ratios=ratios)
            gpu_cv = cross_validate(gpu_block, FISTA(; stop), T(0.6); fold_ids,
                                    lambda_ratios=ratios, batched=true)
            @test gpu_cv.fold_scores ≈ cpu_cv.fold_scores rtol=10 * tolerance
        end
    end
end

# Device temporaries are invisible to Julia's garbage collector, so a stopping
# check must work in the solver's own buffers. CUDA's column reductions keep
# a little scratch of their own; one temporary coefficient array would be
# 16 times the bound used here.
@testset "CUDA batched checks allocate no device arrays" begin
    rng = MersenneTwister(72)
    m, nx, nz, members = 2_000, 300, 20, 16
    A, Bz, b = CUDA.randn(Float64, m, nx), CUDA.randn(Float64, m, nz), CUDA.randn(Float64, m)
    batch = BatchedProblem(BlockLassoRidgeProblem(A, Bz, b; constraint=:nonnegative);
                           penalty_weights=1 .+ rand(rng, nx, members),
                           row_weights=rand(rng, m, members) .> 0.3)
    solver = init(batch, FISTA(), 0.5)
    solve!(solver, 5.0)
    coefficient_array = sizeof(Float64) * nx * members
    Prism._batch_optimality!(solver, true)
    Prism._batch_change!(solver)
    @test (CUDA.@allocated Prism._batch_optimality!(solver, true)) < coefficient_array ÷ 16
    @test (CUDA.@allocated Prism._batch_change!(solver)) < coefficient_array ÷ 16
    Prism._batch_gradient!(solver); Prism._batch_prox!(solver)
    @test (CUDA.@allocated begin
               Prism._batch_gradient!(solver)
               Prism._batch_prox!(solver)
           end) < coefficient_array ÷ 16
end
