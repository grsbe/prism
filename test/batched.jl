using Random, Statistics, SparseArrays, LinearAlgebra
using Base.CoreLogging: with_logger, NullLogger

# The single problem that member `k` of a batch is equivalent to: rows scaled
# by the square root of the member's row weights, with its own L1 weights.
function batch_member_problem(base, k; b=nothing, penalty_weights=nothing,
                              row_weights=nothing)
    column(a) = a isa AbstractMatrix ? a[:, k] : a
    data = isnothing(b) ? base.b : column(b)
    scale = isnothing(row_weights) ? ones(length(data)) : sqrt.(column(row_weights))
    penalty = isnothing(penalty_weights) ? base.penalty : WeightedL1(column(penalty_weights))
    scaled(M) = M isa SparseMatrixCSC ? sparse(scale .* Matrix(M)) : scale .* M
    if base isa LassoProblem
        return LassoProblem(scaled(base.A), scale .* data; constraint=base.constraint,
                            loss=base.loss, penalty)
    end
    return BlockLassoRidgeProblem(scaled(base.A), scaled(base.B), scale .* data;
                                  x_constraint=base.x_constraint,
                                  z_constraint=base.z_constraint, loss=base.loss, penalty)
end

@testset "batched solves" begin
    rng = MersenneTwister(61)
    m, nx, nz, members = 60, 18, 4, 5
    A = randn(rng, m, nx)
    Bz = randn(rng, m, nz)
    b = A[:, 3] .* 2 .- A[:, 9] .+ Bz * randn(rng, nz) .+ 0.1 .* randn(rng, m)
    W = 0.3 .+ 2 .* rand(rng, nx, members)
    mask = Float64.(rand(rng, m, members) .> 0.4)
    bootstrap = 2 .* rand(rng, m, members)
    data = b .+ 0.2 .* randn(rng, m, members)
    tight = FISTA(stop=KKTStop(atol=1e-12, rtol=1e-9, check_every=5, maxiter=300_000))

    @testset "validation" begin
        base = LassoProblem(A, b)
        @test_throws ArgumentError BatchedProblem(base)
        @test_throws DimensionMismatch BatchedProblem(base; penalty_weights=W[1:3, :])
        @test_throws DimensionMismatch BatchedProblem(base; penalty_weights=W,
                                                      row_weights=mask[:, 1:2])
        @test_throws DimensionMismatch BatchedProblem(base; penalty_weights=W, batch_size=3)
        @test_throws ArgumentError BatchedProblem(base; penalty_weights=-W)
        @test_throws ArgumentError BatchedProblem(base; row_weights=-mask)
        @test_throws ArgumentError BatchedProblem(LassoProblem(A, b; penalty=Huber(1.0));
                                                  batch_size=2)
        batch = BatchedProblem(base; penalty_weights=W)
        @test length(batch) == members
        @test occursin("BatchedProblem(5", sprint(show, batch))
        @test_throws ArgumentError init(batch, FISTA(stop=GradientMappingStop()))
        @test_throws ArgumentError BatchFISTASolver(batch, 0.5)   # no ridge block
        @test_throws MethodError init(batch, ADMM())
        solver = init(batch, FISTA())
        @test_throws DimensionMismatch solve!(solver, [1.0, 2.0])
        @test_throws ArgumentError solve!(solver, -1.0)
        @test_throws DimensionMismatch init(batch, FISTA(); x0=zeros(nx, 2))
        block = BatchedProblem(BlockLassoRidgeProblem(A, Bz, b); penalty_weights=W)
        @test_throws ArgumentError BatchFISTASolver(block)        # ridge needed
        @test_throws DimensionMismatch init(block, FISTA(), [1.0, 2.0])
        # Shared settings alone need an explicit size; Float32 arrays stay Float32.
        small = BatchedProblem(LassoProblem(Float32.(A), Float32.(b)); batch_size=3)
        result32 = solve(small, FISTA(), [3.0, 1.0, 0.3])
        @test result32.x isa Matrix{Float32} && size(result32.x) == (nx, 3)
        @test result32.objective isa Vector{Float32}
    end

    @testset "members match single solves: $name" for (name, base) in (
            ("LASSO signed", LassoProblem(A, b)),
            ("LASSO nonnegative", LassoProblem(A, b; constraint=:nonnegative)),
            ("LASSO sparse design, Huber loss",
             LassoProblem(sparse(A), b; constraint=:nonnegative, loss=Huber(0.7))),
            ("block nonnegative/nonnegative",
             BlockLassoRidgeProblem(A, Bz, b; constraint=:nonnegative)),
            ("block signed/nonnegative, Huber loss",
             BlockLassoRidgeProblem(A, Bz, b; x_constraint=:signed,
                                    z_constraint=:nonnegative, loss=Huber(0.7))),
            ("block sparse designs",
             BlockLassoRidgeProblem(sparse(A), sparse(Bz), b; x_constraint=:nonnegative,
                                    z_constraint=:signed)))
        block = base isa BlockLassoRidgeProblem
        ridge = block ? (0.6,) : ()
        for options in ((; penalty_weights=W), (; row_weights=mask),
                        (; row_weights=bootstrap), (; b=data),
                        (; penalty_weights=W, row_weights=mask, b=data),
                        (; penalty_weights=W[:, 1], row_weights=mask))
            # Scaled rows reproduce general weights only for least squares.
            base.loss isa Huber && get(options, :row_weights, nothing) === bootstrap &&
                continue
            batch = BatchedProblem(base; options...)
            fit = solve(batch, tight, 0.9, ridge...)
            @test fit isa BatchSolveResult
            @test all(fit.converged) && all(==(:kkt), fit.stop_reason)
            for k in 1:members
                single = solve(batch_member_problem(base, k; options...), tight, 0.9, ridge...)
                member = fit[k]
                @test member isa SolveResult
                @test member.x ≈ single.x atol=1e-6
                @test member.objective ≈ single.objective rtol=1e-9
                @test member.residual_norm ≈ single.residual_norm rtol=1e-6 atol=1e-9
                @test member.kkt_residual < 1e-6
                block && @test member.z ≈ single.z atol=1e-6
                block && @test member.ridge == 0.6
            end
        end
    end

    @testset "row weights multiply the loss terms" begin
        # An integer weight is the same as repeating the row that many times,
        # for any loss (scaling rows would not be, for the Huber loss).
        counts = rand(rng, 0:3, m, members)
        base = LassoProblem(A, b; constraint=:nonnegative, loss=Huber(0.7))
        fit = solve(BatchedProblem(base; row_weights=counts), tight, 0.9)
        @test all(fit.converged)
        for k in 1:members
            rows = reduce(vcat, [fill(i, counts[i, k]) for i in 1:m])
            single = solve(LassoProblem(A[rows, :], b[rows]; constraint=:nonnegative,
                                        loss=Huber(0.7)), tight, 0.9)
            @test fit.x[:, k] ≈ single.x atol=1e-6
            @test fit.objective[k] ≈ single.objective rtol=1e-9
        end
    end

    @testset "per-member penalties" begin
        base = BlockLassoRidgeProblem(A, Bz, b; constraint=:nonnegative)
        lambdas = [3.0, 1.0, 0.3, 0.1, 0.0]
        ridges = [0.1, 0.5, 1.0, 5.0, 20.0]
        fit = solve(BatchedProblem(base; batch_size=members), tight, lambdas, ridges)
        @test fit.lambda == lambdas && fit.ridge == ridges
        @test fit.diagnostics.step[1] > fit.diagnostics.step[end]   # step 1/(L + ridge)
        for k in 1:members
            single = solve(base, tight, lambdas[k], ridges[k])
            @test fit.x[:, k] ≈ single.x atol=1e-6
            @test fit.z[:, k] ≈ single.z atol=1e-6
        end
        # Without ridge or L1 penalty there is no dual certificate: the
        # default stop falls back to a scaled KKT test, member by member.
        default = solve(BatchedProblem(base; batch_size=members), FISTA(), lambdas, ridges)
        @test all(default.converged)
        @test default.stop_reason == [:dual_gap, :dual_gap, :dual_gap, :dual_gap,
                                      :kkt_dual_degenerate]
        @test all(isfinite, default.diagnostics.dual_gap[1:4])
        @test isnan(default.diagnostics.dual_gap[5])
        lasso = solve(BatchedProblem(LassoProblem(A, b); batch_size=2), FISTA(), [1.0, 0.0])
        @test lasso.stop_reason == [:dual_gap, :kkt_zero_penalty]
    end

    @testset "default dual-gap stop, freezing and warm starts" begin
        base = BlockLassoRidgeProblem(A, Bz, b; constraint=:nonnegative)
        batch = BatchedProblem(base; penalty_weights=W, row_weights=mask)
        solver = init(batch, FISTA(), 0.6)
        fit = solve!(solver, 0.9)
        @test all(fit.converged) && all(==(:dual_gap), fit.stop_reason)
        @test length(unique(fit.iterations)) > 1          # members stop on their own
        for k in 1:members
            single_problem = batch_member_problem(base, k; penalty_weights=W, row_weights=mask)
            # The certificate recorded for a member holds at its returned column.
            gap = block_dual_gap(single_problem, fit.x[:, k], fit.z[:, k], 0.9, 0.6)
            @test gap ≈ fit.diagnostics.dual_gap[k] rtol=1e-8 atol=1e-12
            @test gap <= 1e-4 * sum(abs2, single_problem.b)
            @test block_kkt_residual(single_problem, fit.x[:, k], fit.z[:, k], 0.9, 0.6) ≈
                  fit.kkt_residual[k] rtol=1e-8 atol=1e-12
        end
        # Results own their arrays, and a warm start from the solution is immediate.
        saved = copy(fit.x)
        again = solve!(solver, 0.9)
        @test fit.x == saved && fit.x !== solver.x
        @test maximum(again.iterations) <= 2
        cold = solve!(solver, 0.9; warm_start=false)
        @test cold.x ≈ fit.x atol=1e-12
        @test cold.iterations == fit.iterations
        # Starting values: one column per member, or one shared column.
        started = solve!(init(batch, FISTA(), 0.6; x0=fit.x, z0=fit.z), 0.9)
        @test maximum(started.iterations) <= 2
        shared = init(batch, FISTA(), 0.6; x0=fit.x[:, 1], z0=fit.z[:, 1])
        @test shared.x[:, 3] == fit.x[:, 1]
        # Members that do not finish are reported individually.
        short = with_logger(NullLogger()) do
            solve(BatchedProblem(LassoProblem(A, b); batch_size=members),
                  FISTA(stop=DualGapStop(tol=1e-13, maxiter=30)), [1e6; fill(0.01, 4)])
        end
        @test short.converged[1] && !any(short.converged[2:end])
        @test short.stop_reason[2:end] == fill(:maxiter, 4)
        @test short.iterations[2:end] == fill(30, 4) && short.iterations[1] < 30
        @test all(iszero, short.x[:, 1])
        @test occursin("1 of 5 members converged", sprint(show, short))
    end

    @testset "lambda grids and paths" begin
        for base in (LassoProblem(A, b; constraint=:nonnegative),
                     BlockLassoRidgeProblem(A, Bz, b; constraint=:nonnegative))
            ridge = base isa BlockLassoRidgeProblem ? (0.6,) : ()
            batch = BatchedProblem(base; penalty_weights=W, row_weights=mask)
            solver = init(batch, tight, ridge...)
            grid = lambda_grid(solver; n_lambdas=4, min_ratio=1e-2)
            @test length(grid) == 4 && all(g -> length(g) == members, grid)
            for k in 1:members
                single = batch_member_problem(base, k; penalty_weights=W, row_weights=mask)
                expected = base isa LassoProblem ? lambda_grid(single)[1] :
                           lambda_grid(single, 0.6; method=tight)[1]
                @test grid[1][k] ≈ expected rtol=1e-6
                @test grid[end][k] ≈ 1e-2 * grid[1][k]
            end
            path = solve_path!(solver, grid)
            @test length(path) == 4 && isconcretetype(eltype(path))
            # At lambda_max the sparse block is zero to the solver's tolerance
            # (the ridge-only fit behind the grid is itself only that accurate).
            @test maximum(abs, path[1].x) < 1e-6
            @test all(k -> any(!iszero, path[end].x[:, k]), 1:members)
            @test length(solve_path!(init(batch, FISTA(), ridge...); n_lambdas=3)) == 3
            seen = Int[]
            @test solve_path(batch, FISTA(), [2.0, 0.5], ridge...; store=false,
                             on_result=(i, r) -> push!(seen, i)) === nothing
            @test seen == [1, 2]
        end
    end

    @testset "batched cross-validation" begin
        fold_ids = repeat(1:4, 15)
        ratios = [1.0, 0.3, 0.1, 0.03]
        method = FISTA(stop=DualGapStop(tol=1e-9, maxiter=100_000))
        for (problem, args) in ((LassoProblem(A, b; constraint=:nonnegative), ()),
                                (LassoProblem(A, b; penalty=WeightedL1(W[:, 1])), ()),
                                (BlockLassoRidgeProblem(A, Bz, b; constraint=:nonnegative), (0.6,)))
            reference = cross_validate(problem, method, args...; fold_ids, lambda_ratios=ratios)
            batched = cross_validate(problem, method, args...; fold_ids, lambda_ratios=ratios,
                                     batched=true)
            @test batched.fold_lambda_max ≈ reference.fold_lambda_max rtol=1e-5
            @test batched.fold_scores ≈ reference.fold_scores rtol=1e-4
            @test all(batched.fold_converged)
            @test batched.best_index == reference.best_index
            @test batched.validation_counts == reference.validation_counts
        end
        @test_throws ArgumentError cross_validate(
            GroupLassoProblem(A, b, [collect(i:i+2) for i in 1:3:nx]), method;
            fold_ids, batched=true)
        @test_throws ArgumentError cross_validate(LassoProblem(A, b), ADMM(); fold_ids,
                                                  batched=true)
    end

    @testset "randomized LASSO for stability selection" begin
        # Many refits at one penalty, each with random L1 weights and a random
        # half of the rows; the selection frequency is one line on the result.
        refits = 40
        weights = 1 ./ (0.5 .+ 0.5 .* rand(rng, nx, refits))
        halves = zeros(m, refits)
        for k in 1:refits
            halves[randperm(rng, m)[1:m ÷ 2], k] .= 1
        end
        base = BlockLassoRidgeProblem(A, Bz, b; x_constraint=:signed, z_constraint=:signed)
        fit = solve(BatchedProblem(base; penalty_weights=weights, row_weights=halves),
                    FISTA(), 6.0, 0.6)
        @test all(fit.converged)
        frequency = vec(mean(fit.x .!= 0; dims=2))
        @test frequency[3] == 1 && frequency[9] == 1      # the two true coefficients
        @test median(frequency) < 0.5
    end
end
