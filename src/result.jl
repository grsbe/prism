"""
    DualGapStop(; tol=1e-4, check_every=1, maxiter=10_000)

FISTA stopping for an unnormalized least-squares objective. First require
`norm(x_new - x_old, Inf) <= tol * norm(x_new, Inf)`, then certify the
returned iterate with a primal-dual gap no larger than `tol * norm(b)^2`.
The latter is equivalent to scikit-learn's `tol * norm(b)^2/n` for its
objective divided by `n`. Models without a usable dual certificate use a
documented optimality-residual fallback.
"""
struct DualGapStop{T<:AbstractFloat}
    tol::T
    check_every::Int
    maxiter::Int
end

function DualGapStop(; tol=1e-4, check_every=1, maxiter=10_000)
    _validate_stop_number(tol, "tol")
    check_every, maxiter = _validate_iterations(check_every, maxiter)
    T = float(typeof(tol))
    return DualGapStop{T}(T(tol), check_every, maxiter)
end

"""KKT-based stopping; both `atol` and `rtol*lambda` are in gradient units."""
struct KKTStop{T<:AbstractFloat}
    atol::T
    rtol::T
    check_every::Int
    maxiter::Int
end

function KKTStop(; atol=1e-10, rtol=1e-3, check_every=10, maxiter=10_000)
    _validate_stop_number(atol, "atol")
    _validate_stop_number(rtol, "rtol")
    check_every, maxiter = _validate_iterations(check_every, maxiter)
    T = float(promote_type(typeof(atol), typeof(rtol)))
    return KKTStop{T}(T(atol), T(rtol), check_every, maxiter)
end

"""
    GradientMappingStop(; atol=0, rtol=1e-3, check_every=1,
                        maxiter=10_000, warn_optimality_ratio=0.1)

Optional FISTA stopping rule. At the extrapolated iterate `y`, test
`norm((y - prox(y - step*gradient(y)))/step, Inf)` against a gradient-scaled
tolerance. Signed LASSO and the other FISTA families use
`atol + rtol*max(norm(gradient(y), Inf), eps(step))`. For nonnegative LASSO
with positive lambda, the scale ignores positive gradients at coefficients
that remain zero and is at least lambda. This is **not** the KKT
residual at the returned coefficients; that residual is still reported.
`warn_optimality_ratio` controls only the constrained FISTA
projected-gradient warning. For penalized models, a final KKT/λ warning at
0.1 is issued regardless of the selected stop rule.
"""
struct GradientMappingStop{T<:AbstractFloat}
    atol::T
    rtol::T
    check_every::Int
    maxiter::Int
    warn_optimality_ratio::T
end

function GradientMappingStop(; atol=0, rtol=1e-3, check_every=1,
                             maxiter=10_000, warn_optimality_ratio=0.1)
    _validate_stop_number(atol, "atol")
    _validate_stop_number(rtol, "rtol")
    check_every, maxiter = _validate_iterations(check_every, maxiter)
    _validate_stop_number(warn_optimality_ratio, "warn_optimality_ratio")
    T = float(promote_type(typeof(atol), typeof(rtol),
                           typeof(warn_optimality_ratio)))
    return GradientMappingStop{T}(T(atol), T(rtol), check_every, maxiter,
                                  T(warn_optimality_ratio))
end

"""
    SolveResult

Owned snapshot of a solve, returned by every Prism solver. `x` is copied out
of the reusable solver workspace. `converged` means that the stated stopping
conditions were met, not that the physical model or the selected penalty is
scientifically correct.

Fields common to all problem families: `x`, `objective`, `residual_norm`
(`‖Ax - b‖₂`, including the ridge block where there is one), `converged`,
`stop_reason`, `iterations` and `diagnostics` (solver-specific numbers such
as the step or the dual gap).

What is specific to a family lives in the `details` NamedTuple and is read
like a field, e.g. `result.lambda` or `result.kkt_ratio`:

| family | properties |
|---|---|
| LASSO, group LASSO | `lambda`, `kkt_residual`, `kkt_ratio` |
| sparse-plus-ridge block | `z`, `lambda`, `ridge`, `kkt_residual`, `kkt_ratio` |
| Laplacian (experimental) | `lambda`, `smooth`, `kkt_residual`, `kkt_ratio` |
| L1 ball (experimental) | `radius`, `optimality_residual` |
| total variation (experimental) | `lambda`, `tv_weight`, `stationarity_residual`, `data_dual_residual`, `tv_complementarity_gap`, `dual_feasibility_residual` |

`propertynames(result)` lists what a given result offers.
"""
struct SolveResult{V,T,F<:NamedTuple,D<:NamedTuple}
    x::V
    objective::T
    residual_norm::T
    converged::Bool
    stop_reason::Symbol
    iterations::Int
    details::F
    diagnostics::D
end

Base.propertynames(r::SolveResult) =
    (fieldnames(SolveResult)..., keys(getfield(r, :details))...)

Base.getproperty(r::SolveResult, name::Symbol) =
    hasfield(SolveResult, name) ? getfield(r, name) :
    getproperty(getfield(r, :details), name)

function Base.show(io::IO, r::SolveResult)
    print(io, "SolveResult(", r.converged ? "converged" : "not converged",
          ", stop_reason=:", r.stop_reason, ", iterations=", r.iterations,
          ", objective=", r.objective)
    for (name, value) in pairs(r.details)
        value isa Number && print(io, ", ", name, "=", value)
    end
    print(io, ", ", length(r.x), " coefficients")
    hasproperty(r, :z) && print(io, " + ", length(r.z), " ridge coefficients")
    print(io, ")")
end

Base.show(io::IO, ::MIME"text/plain", r::SolveResult) = show(io, r)

_kkt_tolerance(stop::KKTStop, lambda) = stop.atol + stop.rtol * lambda

function _warn_fista_optimality(ratio, stop::GradientMappingStop, label)
    if ratio > stop.warn_optimality_ratio
        @warn "FISTA returned with a large final optimality residual" quantity=label ratio=ratio threshold=stop.warn_optimality_ratio
    end
    return nothing
end

_warn_fista_optimality(ratio, stop::KKTStop, label) = nothing

function _warn_kkt_ratio(ratio, lambda, reason)
    if !iszero(lambda) && ratio > 0.1
        @warn "Solver returned with a large final optimality residual" quantity=:kkt_over_lambda ratio threshold=0.1 stop_reason=reason
    end
    return nothing
end

# `kkt / (lambda * slope)`; at zero penalty the ratio is 0 or Inf.
_kkt_ratio(kkt, lambda, slope=1) =
    iszero(lambda) ? (iszero(kkt) ? zero(kkt) : oftype(kkt, Inf)) :
    kkt / (lambda * slope)

"""
Assemble the result of a penalized family. `parameters` are the penalties the
solve was conditional on (`lambda` first); `extra` holds further owned arrays
such as the ridge block `z`. All scalars share one float type.
"""
function _penalized_result(x, objective, residual_norm, kkt, parameters,
                           converged, reason, iterations, diagnostics;
                           slope=1, extra=(;))
    lambda = parameters.lambda
    ratio = _kkt_ratio(kkt, lambda, slope)
    T = promote_type(typeof(objective),
                     map(v -> typeof(float(v)), values(parameters))...)
    _warn_kkt_ratio(ratio, lambda, reason)
    details = merge(extra, map(T, parameters),
                    (kkt_residual=T(kkt), kkt_ratio=T(ratio)))
    return SolveResult(x, T(objective), T(residual_norm), converged, reason,
                       iterations, details, diagnostics)
end

function _make_result(problem::LassoProblem, x, lambda, converged, reason,
                      iterations, diagnostics)
    owned_x = copy(x)
    residual = problem.A * owned_x - problem.b
    objective = _loss_value(problem.loss, residual) +
                lambda * _penalty_value(problem.penalty, owned_x)
    kkt = lasso_kkt_residual(problem, owned_x, lambda)
    return _penalized_result(owned_x, objective, norm(residual), kkt,
                             (; lambda), converged, reason, iterations,
                             diagnostics;
                             slope=_penalty_slope(problem.penalty))
end
