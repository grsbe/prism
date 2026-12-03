using Random, Statistics, SparseArrays, LinearAlgebra

@testset "individually weighted L1 penalty" begin
    rng = MersenneTwister(41)
    tight = KKTStop(atol=1e-12, rtol=1e-9, check_every=5, maxiter=200_000)

    @testset "validation" begin
        A, b = randn(rng, 6, 3), randn(rng, 6)
        @test_throws DimensionMismatch LassoProblem(A, b; penalty=WeightedL1([1.0, 2.0]))
        @test_throws ArgumentError LassoProblem(A, b; penalty=WeightedL1([1.0, 0.0, 2.0]))
        @test_throws ArgumentError LassoProblem(A, b; penalty=WeightedL1([1.0, -1.0, 2.0]))
        @test_throws ArgumentError LassoProblem(A, b; penalty=WeightedL1([1.0, Inf, 2.0]))
        # The problem owns a converted copy of the weights.
        weights = [1, 2, 3]
        problem = LassoProblem(Float32.(A), Float32.(b); penalty=WeightedL1(weights))
        @test problem.penalty.weights isa Vector{Float32}
        @test problem.penalty.weights == [1, 2, 3]
        @test solve(problem, FISTA(), 0.1f0).x isa Vector{Float32}
    end

    @testset "analytical solution" begin
        A = Matrix{Float64}(I, 3, 3)
        b = [2.0, -1.0, 0.5]
        w = [1.0, 2.0, 5.0]
        # Soft-thresholding of b by lambda*w, coordinate by coordinate.
        for (constraint, expected) in ((:signed, [1.8, -0.6, 0.0]),
                                       (:nonnegative, [1.8, 0.0, 0.0]))
            problem = LassoProblem(A, b; constraint, penalty=WeightedL1(w))
            for method in (FISTA(step=:exact, stop=tight), FISTA(step=:exact),
                           ADMM(stop=tight), ADMM())
                result = solve(problem, method, 0.2)
                @test result.converged
                @test result.x ≈ expected atol=1e-4
            end
            exact = solve(problem, FISTA(step=:exact, stop=tight), 0.2)
            @test exact.x ≈ expected atol=1e-9
            @test exact.kkt_ratio < 1e-8
            @test objective_value(problem, expected, 0.2) ≈
                  0.5 * sum(abs2, expected - b) + 0.2 * dot(w, abs.(expected))
            @test lasso_kkt_residual(problem, expected, 0.2) < 1e-12
            @test lasso_dual_gap(problem, expected, 0.2) < 1e-12
        end
        signed = LassoProblem(A, b; penalty=WeightedL1(w))
        @test lambda_grid(signed)[1] == 2.0          # max |b_j| / w_j
        @test lambda_grid(LassoProblem(A, [0.4, -1.0, 4.0]; constraint=:nonnegative,
                                       penalty=WeightedL1(w)))[1] == 0.8
        @test all(iszero, solve(signed, FISTA(step=:exact, stop=tight), 2.0).x)
        @test any(!iszero, solve(signed, FISTA(step=:exact, stop=tight), 1.9).x)
    end

    @testset "same as rescaling the columns" begin
        # With x_j = u_j / w_j the weighted problem is plain LASSO in u.
        m, n = 50, 20
        A = randn(rng, m, n)
        b = A[:, 4] .* 2 .- A[:, 11] .+ 0.1 .* randn(rng, m)
        w = 0.2 .+ 3 .* rand(rng, n)
        scaled = A ./ w'
        for constraint in (:signed, :nonnegative), loss in (LeastSquares(), Huber(0.8)),
            design in (A, sparse(A))
            weighted = LassoProblem(design, b; constraint, loss, penalty=WeightedL1(w))
            plain = LassoProblem(scaled, b; constraint, loss)
            @test lambda_grid(weighted)[1] ≈ lambda_grid(plain)[1]
            lambda = 0.2 * lambda_grid(plain)[1]
            fit = solve(weighted, FISTA(stop=tight), lambda)
            reference = solve(plain, FISTA(stop=tight), lambda)
            @test fit.converged && reference.converged
            @test fit.x ≈ reference.x ./ w atol=1e-6
            @test fit.objective ≈ reference.objective rtol=1e-9
            # Violations are per unit weight, so they agree with the rescaled problem.
            trial = fit.x .+ 0.01
            @test lasso_kkt_residual(weighted, trial, lambda) ≈
                  lasso_kkt_residual(plain, trial .* w, lambda) rtol=1e-9
            @test lasso_dual_gap(weighted, trial, lambda) ≈
                  lasso_dual_gap(plain, trial .* w, lambda) rtol=1e-9
            default = solve(weighted, FISTA(), lambda)
            @test default.stop_reason == :dual_gap
            @test default.diagnostics.dual_gap <= 1e-4 * 2 * Prism._loss_value(loss, b)
        end
        # Uniform weights are the ordinary L1 penalty.
        uniform = solve(LassoProblem(A, b; penalty=WeightedL1(ones(n))), FISTA(), 1.0)
        @test uniform.x == solve(LassoProblem(A, b), FISTA(), 1.0).x
        # Paths and cross-validation work as for L1.
        weighted = LassoProblem(A, b; penalty=WeightedL1(w))
        path = solve_path(weighted, FISTA(); n_lambdas=5)
        @test length(path) == 5 && all(iszero, path[1].x) && any(!iszero, path[end].x)
        fold_ids = repeat(1:5, 10)
        cv = cross_validate(weighted, FISTA(stop=tight); fold_ids, lambda_ratios=[1.0, 0.3, 0.1])
        reference_cv = cross_validate(LassoProblem(scaled, b), FISTA(stop=tight);
                                      fold_ids, lambda_ratios=[1.0, 0.3, 0.1])
        @test cv.fold_scores ≈ reference_cv.fold_scores rtol=1e-6
        @test cv.fold_lambda_max ≈ reference_cv.fold_lambda_max
    end

    @testset "sparse block of a block problem" begin
        m, nx, nz = 60, 12, 3
        A, B = randn(rng, m, nx), randn(rng, m, nz)
        b = A[:, 2] .* 1.5 .+ B * [0.5, -0.3, 0.2] .+ 0.1 .* randn(rng, m)
        w = 0.3 .+ 2 .* rand(rng, nx)
        for (xc, zc) in ((:signed, :signed), (:nonnegative, :signed)),
            sparse_design in (false, true)
            convert_design(M) = sparse_design ? sparse(M) : M
            weighted = BlockLassoRidgeProblem(convert_design(A), convert_design(B), b;
                                              x_constraint=xc, z_constraint=zc,
                                              penalty=WeightedL1(w))
            plain = BlockLassoRidgeProblem(convert_design(A ./ w'), convert_design(B), b;
                                           x_constraint=xc, z_constraint=zc)
            method = FISTA(stop=tight)
            lambda_max = lambda_grid(weighted, 0.8; method)[1]
            @test lambda_max ≈ lambda_grid(plain, 0.8; method)[1] rtol=1e-6
            fit = solve(weighted, method, 0.3 * lambda_max, 0.8)
            reference = solve(plain, method, 0.3 * lambda_max, 0.8)
            @test fit.x ≈ reference.x ./ w atol=1e-6
            @test fit.z ≈ reference.z atol=1e-6
            @test block_kkt_residual(weighted, fit.x, fit.z, fit.lambda, 0.8) < 1e-6
            default = solve(weighted, FISTA(), 0.3 * lambda_max, 0.8)
            @test default.stop_reason == :dual_gap
            @test block_dual_gap(weighted, default.x, default.z, default.lambda, 0.8) ≈
                  default.diagnostics.dual_gap rtol=1e-8 atol=1e-12
        end
    end

    @testset "posterior sampling" begin
        # Independent coefficients: each has a one-dimensional posterior with
        # its own L1 weight.
        A = Matrix{Float64}(I, 3, 3)
        b = [1.2, -0.4, 0.9]
        w = [0.5, 1.0, 3.0]
        lambda, variance = 0.8, 0.5
        method = Gibbs(warmup=500, draws=20_000, chains=4, thin=1)
        samples = sample_posterior(LassoProblem(A, b; penalty=WeightedL1(w)), method,
                                   lambda; noise_variance=variance,
                                   rng=MersenneTwister(7))
        means, stds = posterior_mean(samples), posterior_std(samples)
        for j in 1:3
            g = range(-12, 12; length=400_001)
            mu, sd = grid_moments(@.(-((g - b[j])^2 / 2 + lambda * w[j] * abs(g)) /
                                     variance), g)
            @test abs(means[j] - mu) < 0.03 * sd
            @test stds[j] ≈ sd rtol=0.03
        end
        block = BlockLassoRidgeProblem([A; zeros(1, 3)], reshape([0.0, 0, 0, 1], 4, 1),
                                       [b; 0.3]; penalty=WeightedL1(w))
        block_samples = sample_posterior(block, method, lambda, 1.5;
                                         noise_variance=variance, rng=MersenneTwister(8))
        @test posterior_mean(block_samples).x ≈ means atol=0.03
    end
end
