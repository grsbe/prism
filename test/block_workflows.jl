using Random, Statistics, SparseArrays, LinearAlgebra
using Base.CoreLogging: with_logger, NullLogger

@testset "block design operator" begin
    rng = MersenneTwister(31)
    A = sprandn(rng, 12, 7, 0.5)
    B = sprandn(rng, 12, 3, 0.7)
    b = randn(rng, 12)
    D = Prism.BlockDesign(A, B, b)
    dense = hcat(Matrix(A), Matrix(B))
    @test size(D) == (12, 10)
    @test D[4, 2] == A[4, 2] && D[4, 9] == B[4, 2]
    @test Matrix(D) == dense
    v, r = randn(rng, 10), randn(rng, 12)
    @test D * v ≈ dense * v
    @test D' * r ≈ dense' * r
    @test norm(D) ≈ norm(dense)
    @test Prism._frobenius_squared(D) ≈ sum(abs2, dense)
    @test Prism._all_finite(D)
    problem = BlockLassoRidgeProblem(A, B, b)
    @test init(problem, FISTA(step=:frobenius), 0.5).step ≈
          inv(sum(abs2, dense) + 0.5)
    @test_throws ArgumentError init(problem, FISTA(step=:exact), 0.5)
end

@testset "block lambda grid and automatic path" begin
    rng = MersenneTwister(32)
    tight = FISTA(stop=KKTStop(atol=1e-12, rtol=1e-8, check_every=5,
                               maxiter=200_000))

    # Blocks that do not share rows: the ridge fit cannot change lambda_max.
    A0 = [Matrix{Float64}(I, 3, 3); zeros(2, 3)]
    B0 = [zeros(3, 2); Matrix{Float64}(I, 2, 2)]
    b0 = [2.0, -3.0, 0.5, 1.0, -1.0]
    @test lambda_grid(BlockLassoRidgeProblem(A0, B0, b0), 0.7)[1] ≈ 3.0
    @test lambda_grid(BlockLassoRidgeProblem(A0, B0, b0;
                                             constraint=:nonnegative), 0.7)[1] ≈ 2.0

    m, nx, nz = 60, 15, 4
    A = randn(rng, m, nx)
    B = randn(rng, m, nz)
    b = A[:, 3] .* 2 .+ B * randn(rng, nz) .+ 0.1 .* randn(rng, m)
    for ridge in (0.5, 20.0)
        # Signed least squares has a closed-form ridge-only fit.
        z0 = (B' * B + ridge * I) \ (B' * b)
        expected = maximum(abs, A' * (b - B * z0))
        problem = BlockLassoRidgeProblem(A, B, b)
        grid = lambda_grid(problem, ridge; method=tight, n_lambdas=5)
        @test grid[1] ≈ expected rtol=1e-6
        @test grid[end] ≈ 1e-4 * grid[1]
        @test length(grid) == 5 && all(diff(grid) .< 0)
        # The ridge-only fit changes with the ridge, and so does lambda_max.
        @test grid[1] < maximum(abs, A' * b)
    end
    for (xc, zc) in ((:signed, :signed), (:nonnegative, :signed),
                     (:nonnegative, :nonnegative)), sparse_design in (false, true)
        problem = BlockLassoRidgeProblem(sparse_design ? sparse(A) : A,
                                         sparse_design ? sparse(B) : B, b;
                                         x_constraint=xc, z_constraint=zc)
        solver = init(problem, tight, 1.5)
        lambda_max = lambda_grid(solver)[1]
        @test all(iszero, solve!(solver, 1.001 * lambda_max).x)
        @test any(!iszero, solve!(solver, 0.9 * lambda_max).x)
    end

    problem = BlockLassoRidgeProblem(A, B, b)
    path = solve_path(problem, FISTA(); ridge=1.5, n_lambdas=6)
    @test length(path) == 6
    @test all(iszero, path[1].x) && any(!iszero, path[end].x)
    @test all(r -> r.ridge == 1.5, path)
    @test [r.lambda for r in path] ≈ lambda_grid(problem, 1.5; n_lambdas=6)
    @test length(solve_path!(init(problem, FISTA(), 1.5); n_lambdas=3)) == 3
    explicit = solve_path(problem, FISTA(), [5.0, 1.0], 1.5; z0=ones(nz))
    @test length(explicit) == 2 && explicit[2].lambda == 1.0
    @test_throws ArgumentError lambda_grid(
        BlockLassoRidgeProblem(A, B, b; penalty=Huber(1.0)), 1.5)
    @test lambda_grid(BlockLassoRidgeProblem(A, B, zeros(m)), 1.5) == [0.0]
end

@testset "cross-validation of block and group problems" begin
    rng = MersenneTwister(33)
    m, nx, nz = 90, 12, 3
    A = randn(rng, m, nx)
    B = randn(rng, m, nz)
    b = A[:, 2] .* 1.5 .- A[:, 7] .+ B * [0.5, -0.3, 0.2] .+ 0.2 .* randn(rng, m)
    fold_ids = repeat(1:3, 30)
    ratios = [1.0, 0.3, 0.1, 0.03]
    ridge = 2.0
    method = FISTA(stop=DualGapStop(tol=1e-8, maxiter=50_000))
    problem = BlockLassoRidgeProblem(A, B, b; x_constraint=:signed,
                                     z_constraint=:signed)
    cv = cross_validate(problem, method, ridge; fold_ids, lambda_ratios=ratios)
    @test size(cv.fold_scores) == (4, 3)
    @test all(cv.fold_converged)
    @test !isnothing(cv.best_index) && cv.one_se_index <= cv.best_index
    # The same numbers from an explicit loop over the folds.
    for fold in 1:3
        train, held = findall(!=(fold), fold_ids), findall(==(fold), fold_ids)
        train_problem = BlockLassoRidgeProblem(A[train, :], B[train, :], b[train])
        lambda_max = lambda_grid(train_problem, ridge; method)[1]
        @test cv.fold_lambda_max[fold] ≈ lambda_max
        path = solve_path(train_problem, method, lambda_max .* ratios, ridge)
        for (i, fit) in enumerate(path)
            prediction = A[held, :] * fit.x + B[held, :] * fit.z
            @test cv.fold_scores[i, fold] ≈
                  norm(prediction - b[held]) / sqrt(length(held)) rtol=1e-4
        end
    end
    # At the first ratio the sparse block is empty: only the ridge block predicts.
    @test cv.mean_scores[1] > minimum(cv.mean_scores)
    @test_throws ArgumentError cross_validate(
        BlockLassoRidgeProblem(A, B, b; penalty=Huber(1.0)), method, ridge;
        fold_ids)
    @test_throws MethodError cross_validate(problem, ADMM(), ridge; fold_ids)

    groups = [collect(i:i+2) for i in 1:3:nx]
    group_problem = GroupLassoProblem(A, b, groups)
    group_cv = cross_validate(group_problem, method; fold_ids,
                              lambda_ratios=ratios)
    @test all(group_cv.fold_converged)
    train = findall(!=(1), fold_ids)
    @test group_cv.fold_lambda_max[1] ≈
          lambda_grid(GroupLassoProblem(A[train, :], b[train], groups))[1]
    @test group_cv.fold_scores[1, 1] ≈
          norm(b[fold_ids .== 1]) / sqrt(30)
end

@testset "posterior sampling of the block model" begin
    quick = Gibbs(warmup=200, draws=50, chains=2, thin=1)
    rng = MersenneTwister(34)

    @testset "validation" begin
        A, B, b = randn(rng, 8, 4), randn(rng, 8, 2), randn(rng, 8)
        problem = BlockLassoRidgeProblem(A, B, b)
        @test_throws ArgumentError sample_posterior(problem, quick, 0.5, 0)
        @test_throws ArgumentError sample_posterior(problem, quick, 0, 0.5)
        @test_throws ArgumentError sample_posterior(problem, quick, 0.5, 0.5;
                                                    noise_variance=-1)
        @test_throws DimensionMismatch sample_posterior(problem, quick, 0.5, 0.5;
                                                        z0=zeros(3))
        @test_throws ArgumentError sample_posterior(
            BlockLassoRidgeProblem(A, B, b; loss=Huber(1.0)), quick, 0.5, 0.5)
        @test_throws ArgumentError sample_posterior(
            BlockLassoRidgeProblem(Float32.(A), Float32.(B), Float32.(b)),
            quick, 0.5, 0.5)
        fit = solve(problem, FISTA(), 0.5, 0.7)
        samples = with_logger(NullLogger()) do
            sample_posterior(problem, quick, fit; rng=MersenneTwister(1))
        end
        @test samples isa BlockPosteriorSamples
        @test samples.lambda == 0.5 && samples.ridge == 0.7
        @test size(samples.x) == (4, 50, 2) && size(samples.z) == (2, 50, 2)
        @test length(samples.rhat.x) == 4 && length(samples.ess.z) == 2
        @test occursin("BlockPosteriorSamples", sprint(show, samples))
        again = with_logger(NullLogger()) do
            sample_posterior(problem, quick, fit; rng=MersenneTwister(1))
        end
        @test again.x == samples.x && again.z == samples.z
    end

    @testset "independent coefficients match exact moments" begin
        # Unit columns that share no rows: every coefficient has its own
        # one-dimensional posterior, known in closed form or on a grid.
        A = [Matrix{Float64}(I, 2, 2); zeros(2, 2)]
        B = [zeros(2, 2); Matrix{Float64}(I, 2, 2)]
        b = [1.2, -0.4, 0.9, -0.6]
        lambda, ridge, variance = 0.8, 1.5, 0.5
        method = Gibbs(warmup=500, draws=20_000, chains=4, thin=1)
        for (xc, zc) in ((:signed, :signed), (:nonnegative, :nonnegative),
                         (:signed, :nonnegative))
            problem = BlockLassoRidgeProblem(A, B, b; x_constraint=xc,
                                             z_constraint=zc)
            samples = sample_posterior(problem, method, lambda, ridge;
                                       noise_variance=variance,
                                       rng=MersenneTwister(5))
            means, stds = posterior_mean(samples), posterior_std(samples)
            interval = credible_interval(samples; level=0.8)
            @test all(interval.lower.x .< means.x .< interval.upper.x)
            @test all(interval.lower.z .< means.z .< interval.upper.z)
            for j in 1:2
                gx = xc == :signed ? range(-12, 12; length=400_001) :
                                     range(0, 12; length=400_001)
                mu, sd = grid_moments(@.(-((gx - b[j])^2 / 2 + lambda * abs(gx)) /
                                         variance), gx)
                @test abs(means.x[j] - mu) < 0.03 * sd
                @test stds.x[j] ≈ sd rtol=0.03
                gz = zc == :signed ? range(-12, 12; length=400_001) :
                                     range(0, 12; length=400_001)
                mu, sd = grid_moments(@.(-((gz - b[2 + j])^2 / 2 +
                                           ridge * gz^2 / 2) / variance), gz)
                @test abs(means.z[j] - mu) < 0.03 * sd
                @test stds.z[j] ≈ sd rtol=0.03
            end
            zc == :nonnegative && @test all(>=(0), samples.z)
            xc == :nonnegative && @test all(>=(0), samples.x)
        end
    end

    @testset "coupled blocks approach the Gaussian limit" begin
        # With a negligible L1 penalty the signed posterior is Gaussian with
        # precision ([A B]'[A B] + diag(0, ridge)) / noise_variance.
        m, nx, nz = 30, 3, 2
        A, B = randn(rng, m, nx), randn(rng, m, nz)
        b = randn(rng, m)
        ridge, variance = 3.0, 0.7
        design = hcat(A, B)
        precision = design' * design + Diagonal([zeros(nx); fill(ridge, nz)])
        expected_mean = precision \ (design' * b)
        expected_std = sqrt.(variance .* diag(inv(precision)))
        method = Gibbs(warmup=500, draws=10_000, chains=4, thin=2)
        for sparse_design in (false, true)   # Gram form and residual form
            problem = BlockLassoRidgeProblem(sparse_design ? sparse(A) : A,
                                             sparse_design ? sparse(B) : B, b)
            samples = sample_posterior(problem, method, 1e-8, ridge;
                                       noise_variance=variance,
                                       rng=MersenneTwister(6))
            means, stds = posterior_mean(samples), posterior_std(samples)
            @test maximum(abs, ([means.x; means.z] .- expected_mean) ./
                               expected_std) < 0.05
            @test [stds.x; stds.z] ≈ expected_std rtol=0.05
            @test maximum([samples.rhat.x; samples.rhat.z]) < 1.02
        end
    end
end
