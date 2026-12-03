const DEFAULT_LASSO_PATH_MIN_RATIO = 1e-4
const DEFAULT_LASSO_PATH_POINTS = 30

"""Solvers whose `solve!(solver, lambda; warm_start)` can be chained into a path."""
const PathSolver = Union{FISTASolver,GroupFISTASolver,BlockFISTASolver,
                         ADMMSolver,LaplacianFISTASolver,TVPDHGSolver}

# Results along a path usually share one concrete type; keep the vector
# concretely typed then, and widen it only when a point differs (for example
# a point that stopped at `:maxiter` carries fewer diagnostics).
_push_widen(results::Vector{T}, result::T) where {T} = push!(results, result)
function _push_widen(results::Vector, result)
    widened = Vector{typejoin(eltype(results), typeof(result))}(results)
    return push!(widened, result)
end

"""
    solve_path!(solver, lambdas; on_result=nothing, store=true,
                stop_on_failure=false, restart=false)

Solve in the supplied order, warm-starting from the solver's current state.
Set `restart=true` to reset to zero before the first point. Results are
owned snapshots. `on_result(index, result)` runs immediately after each point,
so callers can persist a path incrementally. `store=false` avoids retaining
the entire coefficient path in memory and returns `nothing`. A block solver
keeps its ridge penalty fixed along the path.
"""
function solve_path!(solver::PathSolver, lambdas; kwargs...)
    values = collect(lambdas)
    foreach(_validate_lambda, values)
    return _solve_path!(solver, values; kwargs...)
end

# A result counts as failed when it, or any member of a batch, did not converge.
_all_converged(result) = all(result.converged)

# The loop behind every `solve_path!`; `values` are already validated.
function _solve_path!(solver, values; on_result=nothing, store=true,
                      stop_on_failure=false, restart=false)
    isempty(values) && throw(ArgumentError("lambdas must be nonempty"))
    results = nothing
    for (index, lambda) in enumerate(values)
        result = solve!(solver, lambda; warm_start=index > 1 || !restart)
        if store
            results = isnothing(results) ? [result] :
                      _push_widen(results, result)
        end
        isnothing(on_result) || on_result(index, result)
        stop_on_failure && !_all_converged(result) && break
    end
    return results
end

function _validate_grid(min_ratio, n_lambdas)
    min_ratio isa Real && isfinite(min_ratio) && 0 < min_ratio < 1 ||
        throw(ArgumentError("min_ratio must be finite and between 0 and 1"))
    n_lambdas isa Integer && n_lambdas >= 2 ||
        throw(ArgumentError("n_lambdas must be an integer of at least 2"))
    return nothing
end

# Descending logarithmic grid from `lambda_max` to `min_ratio * lambda_max`.
function _log_grid(lambda_max, min_ratio, n_lambdas)
    iszero(lambda_max) && return [lambda_max]
    T = typeof(lambda_max)
    values = lambda_max .* exp.(range(zero(T), log(T(min_ratio));
                                      length=n_lambdas))
    values[1] = lambda_max
    values[end] = lambda_max * T(min_ratio)
    return values
end

# Smallest penalty with the all-zero solution (`_lambda_max` for group and
# block problems lives next to their solvers).
function _lambda_max(problem::LassoProblem)
    _require_zero_solution_lambda(problem.penalty)
    correlations = _loss_correlations(problem.A, problem.b, problem.loss)
    return _zero_solution_lambda(problem.penalty, correlations,
                                 problem.constraint)
end

_lambda_max(solver::Union{FISTASolver,GroupFISTASolver,ADMMSolver}) =
    _lambda_max(solver.problem)

"""
    lambda_grid(problem; min_ratio=1e-4, n_lambdas=30)
    lambda_grid(solver; min_ratio=1e-4, n_lambdas=30)
    lambda_grid(problem::BlockLassoRidgeProblem, ridge; method=FISTA(), ...)

Return a descending, logarithmically spaced grid from the smallest penalty
with zero (sparse) solution, `lambda_max`, through `min_ratio * lambda_max`.

- Signed LASSO: `lambda_max = maximum(abs, A' * ψ(b))`; nonnegative LASSO:
  `max(0, maximum(A' * ψ(b)))`, where `ψ` is the loss derivative (`ψ(b) = b`
  for least squares). With `WeightedL1`, each correlation is divided by its
  weight first.
- Group LASSO: the largest group norm of those correlations over its weight.
- Sparse-plus-ridge block problems: the same formula with `b` replaced by the
  residual of the ridge-only fit, which depends on the ridge penalty. That fit
  is solved numerically (to the method's stopping tolerance), so pass the
  ridge, or a solver, which is left warm-started at the ridge-only fit.

If `lambda_max == 0`, return the single value `[0]`. The Huber penalty has
no zero-solution penalty, so it throws; pass explicit lambdas instead.
This grid does not select a scientifically appropriate penalty.
"""
function lambda_grid(target::Union{LassoProblem,GroupLassoProblem,FISTASolver,
                                   GroupFISTASolver,ADMMSolver,BlockFISTASolver};
                     min_ratio=DEFAULT_LASSO_PATH_MIN_RATIO,
                     n_lambdas=DEFAULT_LASSO_PATH_POINTS)
    _validate_grid(min_ratio, n_lambdas)
    return _log_grid(_lambda_max(target), min_ratio, n_lambdas)
end

function lambda_grid(problem::BlockLassoRidgeProblem, ridge; method=FISTA(),
                     kwargs...)
    return lambda_grid(init(problem, method, ridge); kwargs...)
end

"""
    solve_path!(solver; min_ratio=1e-4, n_lambdas=30, kwargs...)

Solve an automatically generated path from the zero-solution penalty
through `min_ratio * lambda_max` (see [`lambda_grid`](@ref)). The entire grid
is attempted unless `stop_on_failure=true`; there is no fit-plateau early
stop. To continue a particular grid or use another endpoint, pass `lambdas`
explicitly.
"""
function solve_path!(solver::Union{FISTASolver,GroupFISTASolver,ADMMSolver,
                                   BlockFISTASolver};
                     min_ratio=DEFAULT_LASSO_PATH_MIN_RATIO,
                     n_lambdas=DEFAULT_LASSO_PATH_POINTS, kwargs...)
    values = lambda_grid(solver; min_ratio, n_lambdas)
    return solve_path!(solver, values; kwargs...)
end

"""
    release_memory(reclaim=nothing; full=true)

Free memory held by objects that are no longer referenced. It runs Julia's
garbage collector (`full=false` for a quick, incremental collection) and then
calls `reclaim()` if one is given.

This matters on a GPU. Julia's collector sees only the small host-side handle
of a device array, so dropped solvers, results and designs can hold device
memory without ever prompting a collection. If device memory grows in a
long-lived process, call this after dropping them and pass the device
library's pool release, for example with CUDA.jl:

```julia
for ridge in ridges
    solver = init(problem, FISTA(), ridge)
    path = solve_path!(solver, lambdas)
    # ... save what you need from `path` ...
    solver = path = nothing
    release_memory(CUDA.reclaim)
end
```

Prism has no CUDA dependency, hence the explicit `reclaim` argument. On the
CPU the call is unnecessary.
"""
function release_memory(reclaim=nothing; full::Bool=true)
    GC.gc(full)
    isnothing(reclaim) || reclaim()
    return nothing
end

"""
    release_memory_callback(reclaim=nothing; every=1, full=false)

An `on_result` callback for `solve_path!` that calls
[`release_memory`](@ref) after every `every`-th path point:

```julia
solve_path!(solver, lambdas; store=false,
            on_result=release_memory_callback(CUDA.reclaim))
```

It frees the snapshots of earlier path points (with `store=false`). It cannot
free anything the solver itself still holds; for that, call `release_memory`
after the solver is dropped. A collection takes time, so prefer a larger
`every` or the per-solver call when the path points are quick.
"""
function release_memory_callback(reclaim=nothing; every::Integer=1,
                                 full::Bool=false)
    every > 0 || throw(ArgumentError("every must be a positive integer"))
    return (index, result) -> begin
        index % every == 0 && release_memory(reclaim; full)
        return nothing
    end
end
