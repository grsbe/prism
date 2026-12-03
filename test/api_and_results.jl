using Random
import CommonSolve

@testset "CommonSolve interface and the unified result" begin
    rng = MersenneTwister(21)
    A = randn(rng, 40, 12)
    B = randn(rng, 40, 3)
    b = randn(rng, 40)

    @testset "init, solve and solve! are the CommonSolve functions" begin
        @test init === CommonSolve.init
        @test solve === CommonSolve.solve
        @test solve! === CommonSolve.solve!
        problem = LassoProblem(A, b)
        solver = init(problem, FISTA())
        @test solver isa FISTASolver
        @test solve!(solver, 0.5).x == solve(problem, FISTA(), 0.5).x
        @test solve(problem, FISTA(); lambda=0.5).x == solve(problem, FISTA(), 0.5).x
        @test_throws ArgumentError solve(problem, FISTA())
        # The old name still works, with a deprecation warning.
        old = @test_deprecated Prism.initialize(problem, FISTA())
        @test old isa FISTASolver
    end

    @testset "one result type for every family" begin
        lasso = solve(LassoProblem(A, b), FISTA(), 0.5)
        group = solve(GroupLassoProblem(A, b, [collect(i:i+2) for i in 1:3:12]),
                      FISTA(), 0.5)
        block = solve(BlockLassoRidgeProblem(A, B, b), FISTA(), 0.5, 0.3)
        admm = solve(LassoProblem(A, b), ADMM(), 0.5)
        ball = solve(ConstrainedLassoProblem(A, b, 1.0), FISTA())
        laplacian = solve(LaplacianLassoProblem(A, b, (3, 4), 0.2), FISTA(), 0.5)
        tv = solve(TVProblem(A, b, (3, 4), 0.2), PDHG(), 0.1)
        for result in (lasso, group, block, admm, ball, laplacian, tv)
            @test result isa SolveResult
            @test result.converged isa Bool
            @test result.objective isa Float64
            @test !isempty(sprint(show, result))
            @test occursin("SolveResult(", sprint(show, MIME"text/plain"(), result))
        end
        @test propertynames(lasso)[end-2:end] ==
              (:lambda, :kkt_residual, :kkt_ratio)
        @test (:z in propertynames(block)) && (:ridge in propertynames(block))
        @test block.ridge == 0.3 && length(block.z) == 3
        @test ball.radius == 1.0 && ball.optimality_residual >= 0
        @test laplacian.smooth == 0.2
        @test tv.tv_weight == 0.2 && tv.dual_feasibility_residual >= 0
        @test_throws Exception lasso.ridge
        # Reading a family-specific property is as cheap as reading a field.
        @test (@inferred (r -> r.kkt_ratio)(lasso)) isa Float64
        @test (@inferred (r -> r.z)(block)) isa Vector{Float64}
    end

    @testset "paths are concretely typed when their points agree" begin
        problem = LassoProblem(A, b)
        path = solve_path(problem, FISTA(); n_lambdas=5)
        @test isconcretetype(eltype(path))
        # A point that stops at maxiter carries different diagnostics; the
        # vector widens instead of failing.
        mixed = solve_path(problem, FISTA(stop=DualGapStop(maxiter=3)),
                           lambda_grid(problem; n_lambdas=4))
        @test length(mixed) == 4
        @test eltype(mixed) <: SolveResult
        @test any(r -> !r.converged, mixed)
        @test ADMM().stop isa DualGapStop
        @test isconcretetype(typeof(ADMM()))
        @test isconcretetype(fieldtype(typeof(init(problem, ADMM())), :stop))
    end

    @testset "one step-size rule for every solver" begin
        problem = LassoProblem(A, b)
        exact = inv(opnorm(A)^2)
        @test init(problem, FISTA(step=:exact)).step ≈ exact
        @test init(problem, FISTA(step=:auto)).step ≈ exact
        @test init(problem, FISTA(step=:frobenius)).step ≈ inv(sum(abs2, A))
        power = init(problem, FISTA(step=:power)).step
        @test 0.7 * exact <= power <= exact
        @test init(problem, FISTA(step=0.01)).step == 0.01
        @test_throws ArgumentError init(problem, FISTA(step=:unknown))
        @test_throws ArgumentError init(problem, FISTA(step=-1.0))
        tv = TVProblem(A, b, (3, 4), 0.2)
        @test init(tv, PDHG(step=:power)).step <= init(tv, PDHG(step=:frobenius)).step * 4
        @test_throws ArgumentError init(tv, PDHG(step=:unknown))
    end
end
