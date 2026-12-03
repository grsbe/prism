# The single ADMM iteration shared by the penalized and the L1-ball solver.
#
# A solver type takes part by defining these hooks:
#   _admm_base(solver)             -> the ADMMSolver holding x, z, u, the
#                                     cached factorization and the stop rule
#   _admm_z_step!(solver, lambda)  write the z-update (prox of x + u) into z
#   _admm_certificate(solver, lambda) -> (passed, reason, diagnostics): the
#                                     optimality test at the returned point z
#   _admm_diagnostics(solver, primal, dual) -> NamedTuple for the result
#   _admm_result(solver, lambda, converged, reason, iterations, diagnostics)

"""
    ADMMSolver(problem; rho=1, stop=DualGapStop(), feasibility_atol=1e-8,
               feasibility_rtol=1e-4)

CPU ADMM for LASSO. A tall problem factors `A'A + rho*I`; a wide problem
factors the smaller `AA' + rho*I` and uses Woodbury. Rho is fixed for the
life of the solver because its factorization is cached. A result converges
only when primal and dual residuals pass their tests, and a returned-point
dual gap passes (or KKT for the zero-penalty fallback).
"""
struct ADMMSolver{P,V,F,T,S<:Union{DualGapStop,KKTStop}}
    problem::P
    x::V
    z::V
    u::V
    z_previous::V
    q::V
    Atb::V
    factor::F
    wide::Bool
    rho::T
    stop::S
    feasibility_atol::T
    feasibility_rtol::T
end

function ADMMSolver(problem::LassoProblem; rho=1.0, stop=DualGapStop(),
                    feasibility_atol=1e-8, feasibility_rtol=1e-4,
                    x0=nothing)
    stop isa Union{DualGapStop,KKTStop} ||
        throw(ArgumentError("ADMM stop must be DualGapStop or KKTStop"))
    problem.A isa StridedMatrix ||
        throw(ArgumentError("ADMM currently requires a CPU dense matrix; use FISTA for device arrays"))
    problem.loss isa LeastSquares ||
        throw(ArgumentError("ADMM supports only the least-squares loss; use FISTA for Huber"))
    problem.penalty isa L1 ||
        throw(ArgumentError("ADMM supports only the L1 penalty; use FISTA for Huber"))
    rho isa Real && isfinite(rho) && rho > 0 ||
        throw(ArgumentError("rho must be a finite positive real"))
    _validate_stop_number(feasibility_atol, "feasibility_atol")
    _validate_stop_number(feasibility_rtol, "feasibility_rtol")
    A, b = problem.A, problem.b
    T = eltype(b)
    n, m = size(A, 2), size(A, 1)
    z = zeros(T, n)
    if !isnothing(x0)
        length(x0) == n || throw(DimensionMismatch("x0 has wrong length"))
        copyto!(z, x0)
    end
    problem.constraint == :nonnegative && minimum(z) < 0 &&
        throw(ArgumentError("x0 must be nonnegative"))
    ρ = T(rho)
    wide = n > m
    gram = wide ? A * adjoint(A) : adjoint(A) * A
    factor = cholesky(Hermitian(gram + ρ * I))
    return ADMMSolver(problem, similar(z), z, zeros(T, n), similar(z),
                      similar(z), adjoint(A) * b, factor, wide, ρ, stop,
                      T(feasibility_atol), T(feasibility_rtol))
end

function _admm_x_step!(solver::ADMMSolver)
    A, ρ = solver.problem.A, solver.rho
    @. solver.q = solver.Atb + ρ * (solver.z - solver.u)
    if solver.wide
        temporary = solver.factor \ (A * solver.q)
        mul!(solver.x, adjoint(A), temporary)
        @. solver.x = (solver.q - solver.x) / ρ
    else
        copyto!(solver.x, solver.factor \ solver.q)
    end
    return nothing
end

function _admm_solve!(solver, lambda; warm_start=true)
    base = _admm_base(solver)
    ρ, stop = base.rho, base.stop
    if !warm_start
        fill!(base.z, zero(eltype(base.z)))
        fill!(base.u, zero(eltype(base.u)))
    end
    passed, reason, certificate = _admm_certificate(solver, lambda)
    if passed
        diagnostics = merge(_admm_diagnostics(solver, zero(ρ), zero(ρ)),
                            certificate)
        return _admm_result(solver, lambda, true, reason, 0, diagnostics)
    end
    primal = oftype(ρ, Inf)
    dual = oftype(ρ, Inf)
    for iteration in 1:stop.maxiter
        _admm_x_step!(base)
        copyto!(base.z_previous, base.z)
        _admm_z_step!(solver, lambda)
        @. base.u = base.u + base.x - base.z

        if iteration % stop.check_every == 0 || iteration == stop.maxiter
            primal = norm(base.x - base.z)
            dual = ρ * norm(base.z - base.z_previous)
            primal_tol = sqrt(length(base.z)) * base.feasibility_atol +
                         base.feasibility_rtol * max(norm(base.x), norm(base.z))
            dual_tol = sqrt(length(base.z)) * base.feasibility_atol +
                       base.feasibility_rtol * ρ * norm(base.u)
            if primal <= primal_tol && dual <= dual_tol
                passed, reason, certificate = _admm_certificate(solver, lambda)
                if passed
                    diagnostics = merge(_admm_diagnostics(solver, primal, dual),
                                        certificate)
                    return _admm_result(solver, lambda, true,
                                        Symbol(:feasibility_and_, reason),
                                        iteration, diagnostics)
                end
            end
        end
    end
    return _admm_result(solver, lambda, false, :maxiter, stop.maxiter,
                        _admm_diagnostics(solver, primal, dual))
end

"""Solve with cached factorization; the returned coefficient vector is owned."""
function solve!(solver::ADMMSolver, lambda; warm_start=true)
    _validate_lambda(lambda)
    return _admm_solve!(solver, lambda; warm_start)
end

_admm_base(solver::ADMMSolver) = solver

function _admm_z_step!(solver::ADMMSolver, lambda)
    threshold = lambda / solver.rho
    if solver.problem.constraint == :nonnegative
        @. solver.z = max(solver.x + solver.u - threshold, 0)
    else
        @. solver.z = sign(solver.x + solver.u) *
                       max(abs(solver.x + solver.u) - threshold, 0)
    end
    return nothing
end

function _admm_certificate(solver::ADMMSolver, lambda)
    problem, z, stop = solver.problem, solver.z, solver.stop
    if stop isa DualGapStop && !iszero(lambda)
        gap = lasso_dual_gap(problem, z, lambda)
        return gap <= _dual_gap_tolerance(problem.b, stop), :dual_gap,
               (dual_gap=gap,)
    end
    kkt = lasso_kkt_residual(problem, z, lambda)
    tolerance = stop isa DualGapStop ?
                stop.tol * norm(adjoint(problem.A) * problem.b, Inf) :
                _kkt_tolerance(stop, lambda)
    reason = stop isa DualGapStop ? :kkt_zero_penalty : :kkt
    return kkt <= tolerance, reason, (kkt_residual=kkt,)
end

_admm_diagnostics(solver::ADMMSolver, primal, dual) =
    (primal_residual=primal, dual_residual=dual, rho=solver.rho,
     feasibility_atol=solver.feasibility_atol,
     feasibility_rtol=solver.feasibility_rtol)

_admm_result(solver::ADMMSolver, lambda, converged, reason, iterations,
             diagnostics) =
    _make_result(solver.problem, solver.z, lambda, converged, reason,
                 iterations, diagnostics)
