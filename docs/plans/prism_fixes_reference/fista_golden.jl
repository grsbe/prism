# Records the exact behaviour of every FISTA-based Prism solver on a fixed set
# of problems. Usage:
#   julia --project=<prism checkout> fista_golden.jl <output file>
# Compare two recordings with fista_golden_compare.jl.
using Prism, LinearAlgebra, SparseArrays, Random, Serialization, Logging

record = Dict{String,Any}()
const initialize = isdefined(Prism, :init) ? Prism.init : Prism.initialize
function keep!(name, result)
    fields = Dict{Symbol,Any}()
    for f in propertynames(result)
        f === :details && continue
        v = getproperty(result, f)
        fields[f] = v isa AbstractArray ? collect(v) : v
    end
    haskey(record, name) && error("duplicate case name $name")
    record[name] = fields
end

stops = Dict(
    "gap" => DualGapStop(maxiter=3_000),
    "gap5" => DualGapStop(tol=1e-6, check_every=5, maxiter=3_000),
    "kkt" => KKTStop(rtol=1e-5, check_every=7, maxiter=3_000),
    "map" => GradientMappingStop(rtol=1e-5, maxiter=3_000),
    "short" => DualGapStop(tol=1e-12, maxiter=40),
)

with_logger(NullLogger()) do
    for T in (Float64, Float32)
        rng = MersenneTwister(42)
        m, n = 30, 48
        A = randn(rng, T, m, n)
        truth = zeros(T, n); truth[[3, 17, 30, 41]] = T[2, -1.5, 1, 3]
        b = A * truth + T(0.05) * randn(rng, T, m)
        b_outlier = copy(b); b_outlier[5] += 25
        B = randn(rng, T, m, 3)
        lambdas = T[3, 0.5, 0]
        for (sname, stop) in stops, constraint in (:signed, :nonnegative), step in (:exact, :power)
            tag = "$T/$sname/$constraint/$step"
            method = FISTA(; step, stop)
            # plain LASSO, both losses and penalties, warm-started path
            for (lname, loss) in (("ls", LeastSquares()), ("huber", Huber(1.0))),
                (pname, penalty) in (("l1", L1()), ("hpen", Huber(0.5)))
                rhs = lname == "huber" ? b_outlier : b
                solver = initialize(LassoProblem(A, rhs; constraint, loss, penalty), method)
                for (k, lambda) in enumerate(lambdas)
                    keep!("lasso/$tag/$lname/$pname/$k", solve!(solver, lambda))
                end
                keep!("lasso/$tag/$lname/$pname/cold", solve!(solver, lambdas[2]; warm_start=false))
            end
            # sparse matrix
            keep!("sparse/$tag", solve(LassoProblem(sparse(A), b; constraint), FISTA(; step=:power, stop), lambdas[2]))
            # group LASSO
            groups = [collect(i:i+3) for i in 1:4:n]
            for (lname, loss) in (("ls", LeastSquares()), ("huber", Huber(1.0)))
                solver = initialize(GroupLassoProblem(A, lname == "huber" ? b_outlier : b, groups; constraint, loss), method)
                for (k, lambda) in enumerate(lambdas)
                    keep!("group/$tag/$lname/$k", solve!(solver, lambda))
                end
            end
            # block: dense and matrix-free, ridge positive and zero
            for (dname, AA, BB) in (("dense", A, B), ("free", sparse(A), sparse(B))), ridge in T[0.7, 0]
                dname == "free" && step == :exact && continue
                for (pname, penalty) in (("l1", L1()), ("hpen", Huber(0.5)))
                    problem = BlockLassoRidgeProblem(AA, BB, b; x_constraint=constraint, z_constraint=:signed, penalty, loss=Huber(2.0))
                    solver = initialize(problem, method, ridge)
                    for (k, lambda) in enumerate(lambdas)
                        keep!("block/$tag/$dname/$ridge/$pname/$k", solve!(solver, lambda))
                    end
                end
                problem = BlockLassoRidgeProblem(AA, BB, b; x_constraint=:signed, z_constraint=:nonnegative)
                keep!("blockz/$tag/$dname/$ridge", solve(problem, method, lambdas[2], ridge))
            end
            # graph-Laplacian smoothing
            for smooth in T[0.3, 0]
                solver = initialize(LaplacianLassoProblem(A, b, (6, 8), smooth; constraint), method)
                for (k, lambda) in enumerate(lambdas)
                    keep!("laplacian/$tag/$smooth/$k", solve!(solver, lambda))
                end
            end
            # L1-ball constrained
            for radius in T[0, 2, 1000]
                solver = initialize(ConstrainedLassoProblem(A, b, radius; constraint), method)
                keep!("constrained/$tag/$radius/1", solve!(solver))
                keep!("constrained/$tag/$radius/2", solve!(solver))
                keep!("constrained/$tag/$radius/cold", solve!(solver; warm_start=false))
            end
        end
        # ADMM (penalized and L1-ball) and TV-PDHG
        for constraint in (:signed, :nonnegative),
            (sname, stop) in (("gap", DualGapStop(maxiter=3_000)), ("kkt", KKTStop(rtol=1e-5, check_every=3, maxiter=3_000)),
                              ("short", DualGapStop(tol=1e-12, maxiter=40)))
            for (wname, AA) in (("wide", A), ("tall", A[:, 1:20]))
                solver = initialize(LassoProblem(AA, b; constraint), ADMM(; stop, rho=T(1.5)))
                for (k, lambda) in enumerate(lambdas)
                    keep!("admm/$T/$sname/$constraint/$wname/$k", solve!(solver, lambda))
                end
                keep!("admm/$T/$sname/$constraint/$wname/cold", solve!(solver, lambdas[2]; warm_start=false))
                for radius in T[0, 2, 1000]
                    cs = initialize(ConstrainedLassoProblem(AA, b, radius; constraint), ADMM(; stop))
                    keep!("cadmm/$T/$sname/$constraint/$wname/$radius/1", solve!(cs))
                    keep!("cadmm/$T/$sname/$constraint/$wname/$radius/2", solve!(cs))
                    keep!("cadmm/$T/$sname/$constraint/$wname/$radius/cold", solve!(cs; warm_start=false))
                end
            end
            sname == "gap" || continue
            for isotropic in (true, false), step in (:auto, :exact, :frobenius)
                tv = initialize(TVProblem(A, b, (6, 8), T(0.2); constraint, isotropic),
                                PDHG(; step, stop=KKTStop(rtol=1e-4, maxiter=2_000)))
                for (k, lambda) in enumerate(lambdas)
                    keep!("tv/$T/$constraint/$isotropic/$step/$k", solve!(tv, lambda))
                end
            end
        end
        # automatic path and cross-validation
        for constraint in (:signed, :nonnegative)
            p = LassoProblem(A, b; constraint)
            for (k, r) in enumerate(solve_path(p, FISTA(); n_lambdas=6))
                keep!("path/$T/$constraint/$k", r)
            end
            cv = cross_validate(p, FISTA(); fold_ids=repeat(1:3, 10), lambda_ratios=[1.0, 0.3, 0.1, 0.03])
            keep!("cv/$T/$constraint", cv)
        end
    end
end
serialize(ARGS[1], record)
println("recorded ", length(record), " cases to ", ARGS[1])
