# `init(problem, method, ...)` builds the reusable solver of each family.
# `init`, `solve` and `solve!` are the CommonSolve.jl functions, so Prism can
# be loaded next to other packages that follow that interface.

init(problem::LassoProblem, method::FISTA; x0=nothing) =
    FISTASolver(problem; step=method.step, stop=method.stop, x0,
                power_iterations=method.power_iterations,
                power_safety=method.power_safety)

init(problem::LassoProblem, method::ADMM; x0=nothing) =
    ADMMSolver(problem; rho=method.rho, stop=method.stop, x0,
               feasibility_atol=method.feasibility_atol,
               feasibility_rtol=method.feasibility_rtol)

init(problem::GroupLassoProblem, method::FISTA; x0=nothing) =
    GroupFISTASolver(problem; step=method.step, stop=method.stop, x0,
                     power_iterations=method.power_iterations,
                     power_safety=method.power_safety)

Base.@deprecate initialize(args...; kwargs...) init(args...; kwargs...)

# Starting values go to `init`; everything else is for the path.
_init_keywords(x0, z0) = isnothing(z0) ? (; x0) : (; x0, z0)

"""
    solve(problem, method, lambda; x0=nothing)
    solve(problem, method; lambda, x0=nothing)
    solve(problem::BlockLassoRidgeProblem, method, lambda, ridge;
          x0=nothing, z0=nothing)

Build a solver with `init` and solve once. `args` after `lambda` are the
further arguments of `init` (the ridge penalty of a block problem). Keep the
solver from `init` and call `solve!` or `solve_path!` yourself to reuse its
workspace and warm starts.
"""
function solve(problem::AbstractProblem, method, lambda, args...;
               x0=nothing, z0=nothing)
    return solve!(init(problem, method, args...; _init_keywords(x0, z0)...),
                  lambda)
end

function solve(problem::AbstractProblem, method; lambda=nothing, kwargs...)
    isnothing(lambda) &&
        throw(ArgumentError("pass the penalty: solve(problem, method, lambda) or solve(problem, method; lambda)"))
    return solve(problem, method, lambda; kwargs...)
end

"""
    solve_path(problem, method, lambdas; x0=nothing, kwargs...)
    solve_path(problem, method; min_ratio=1e-4, n_lambdas=30, x0=nothing,
               kwargs...)
    solve_path(problem::BlockLassoRidgeProblem, method, lambdas, ridge; ...)
    solve_path(problem::BlockLassoRidgeProblem, method; ridge, ...)

Initialize a solver and compute a warm-started path, over the given penalties
or over the default grid (see [`lambda_grid`](@ref)). Remaining keywords are
those of [`solve_path!`](@ref).
"""
function solve_path(problem::AbstractProblem, method, lambdas, args...;
                    x0=nothing, z0=nothing, kwargs...)
    solver = init(problem, method, args...; _init_keywords(x0, z0)...)
    return solve_path!(solver, lambdas; kwargs...)
end

function solve_path(problem::AbstractProblem, method; ridge=nothing,
                    x0=nothing, z0=nothing, kwargs...)
    args = isnothing(ridge) ? () : (ridge,)
    solver = init(problem, method, args...; _init_keywords(x0, z0)...)
    return solve_path!(solver; kwargs...)
end
