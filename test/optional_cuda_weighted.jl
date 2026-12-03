@testset "CUDA weighted L1" begin
    rng = MersenneTwister(51)
    m, nx, nz = 40, 12, 3
    A = randn(rng, Float32, m, nx)
    B = randn(rng, Float32, m, nz)
    b = A[:, 3] .* 2 .+ B * Float32[0.5, -0.3, 0.2] .+ 0.05f0 .* randn(rng, Float32, m)
    w = 0.3f0 .+ 2 .* rand(rng, Float32, nx)
    stop = KKTStop(atol=1e-5, rtol=1e-3, check_every=10, maxiter=50_000)
    for sparse_design in (false, true), constraint in (:signed, :nonnegative)
        to_gpu(M) = sparse_design ? CUDA.CUSPARSE.CuSparseMatrixCSR(sparse(M)) : CuArray(M)
        to_cpu(M) = sparse_design ? sparse(M) : M
        # CPU weights are moved next to b on the device by the problem.
        cpu_problem = LassoProblem(to_cpu(A), b; constraint, penalty=WeightedL1(w))
        gpu_problem = LassoProblem(to_gpu(A), CuArray(b); constraint, penalty=WeightedL1(w))
        @test gpu_problem.penalty.weights isa CuArray{Float32}
        lambda_max = lambda_grid(cpu_problem)[1]
        @test lambda_grid(gpu_problem)[1] ≈ lambda_max
        for method in (FISTA(; stop), FISTA())
            cpu = solve(cpu_problem, method, 0.2f0 * lambda_max)
            gpu = solve(gpu_problem, method, 0.2f0 * lambda_max)
            @test cpu.converged && gpu.converged
            @test gpu.x isa CuArray
            @test gpu.objective ≈ cpu.objective rtol=2e-3
            @test norm(A * (Array(gpu.x) - cpu.x)) < 2e-2 * norm(b)
        end
        cpu_block = BlockLassoRidgeProblem(to_cpu(A), to_cpu(B), b; constraint,
                                           penalty=WeightedL1(w))
        gpu_block = BlockLassoRidgeProblem(to_gpu(A), to_gpu(B), CuArray(b); constraint,
                                           penalty=WeightedL1(w))
        block_max = lambda_grid(cpu_block, 0.7f0; method=FISTA(; stop))[1]
        @test lambda_grid(gpu_block, 0.7f0; method=FISTA(; stop))[1] ≈ block_max rtol=1e-2
        for method in (FISTA(; stop), FISTA())
            cpu = solve(cpu_block, method, 0.2f0 * block_max, 0.7f0)
            gpu = solve(gpu_block, method, 0.2f0 * block_max, 0.7f0)
            @test cpu.converged && gpu.converged
            @test gpu.objective ≈ cpu.objective rtol=2e-3
        end
    end
end
