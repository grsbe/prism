"""
    BlockLassoRidgeProblem(A, B, b; constraint=:signed,
                           x_constraint=constraint, z_constraint=constraint,
                           loss=LeastSquares(), penalty=L1())

The design for `min ℓ(Ax+Bz-b) + λR(x) + γ/2‖z‖²`, where the loss `ℓ`
defaults to ½‖r‖² and `loss=Huber(delta)` selects the Huber loss. The
sparse-block penalty `R` defaults to `L1()`; `penalty=Huber(delta)` selects
the (non-sparse) Huber penalty. With
`x_constraint` and `z_constraint` independently select `:signed` or
`:nonnegative`. The legacy `constraint` keyword sets both unless overridden.
"""
struct BlockLassoRidgeProblem{MA<:AbstractMatrix,MB<:AbstractMatrix,VB<:AbstractVector,
                              L<:DataLoss,R<:CoefficientPenalty} <: AbstractProblem
    A::MA
    B::MB
    b::VB
    x_constraint::Symbol
    z_constraint::Symbol
    loss::L
    penalty::R
end

function BlockLassoRidgeProblem(A::AbstractMatrix, B::AbstractMatrix,
                                b::AbstractVector; constraint=:signed,
                                x_constraint=constraint, z_constraint=constraint,
                                loss=LeastSquares(), penalty=L1())
    validated = LassoProblem(A, b; constraint=x_constraint, loss, penalty)
    z_constraint in (:signed, :nonnegative) ||
        throw(ArgumentError("z_constraint must be :signed or :nonnegative"))
    size(B, 1) == length(b) ||
        throw(DimensionMismatch("B rows must match length(b)"))
    size(B, 2) > 0 || throw(ArgumentError("B must have at least one column"))
    eltype(B) == eltype(b) ||
        throw(ArgumentError("A, B, and b must have the same float element type"))
    _all_finite(B) || throw(ArgumentError("B must be finite"))
    return BlockLassoRidgeProblem(A, B, b, x_constraint, z_constraint,
                                  validated.loss, validated.penalty)
end

"""
    block_dual_gap(problem, x, z, lambda, ridge)

Primal-dual gap for a positive ridge penalty and positive L1 penalty.
The loss derivative `u = ψ(Ax+Bz-b)` is scaled to satisfy the sparse-block
dual constraint.
The ridge-block conjugate is quadratic; for nonnegative ridge coefficients
it uses only the negative part of `B'u`.
"""
function block_dual_gap(problem::BlockLassoRidgeProblem, x, z,
                        lambda, ridge)
    _validate_lambda(lambda)
    ridge > 0 || throw(ArgumentError("ridge must be positive for the dual gap"))
    lambda > 0 || throw(ArgumentError("lambda must be positive for the dual gap"))
    problem.x_constraint == :nonnegative && minimum(x) < 0 &&
        throw(ArgumentError("x must be nonnegative"))
    problem.z_constraint == :nonnegative && minimum(z) < 0 &&
        throw(ArgumentError("z must be nonnegative"))
    residual = problem.A * x + problem.B * z - problem.b
    primal = _block_primal(problem, x, z, lambda, ridge, residual)
    u = _loss_derivative!(problem.loss, residual)
    return _block_gap_from_dual(problem, primal, u, adjoint(problem.A) * u,
                                adjoint(problem.B) * u, lambda, ridge)
end

# The two halves of the gap, shared by the allocating public function above
# and the solver's workspace version (`_fista_gap`). Neither allocates arrays.
_block_primal(problem, x, z, lambda, ridge, residual) =
    _loss_value(problem.loss, residual) +
    lambda * _penalty_value(problem.penalty, x) +
    0.5 * ridge * sum(abs2, z)

# `u = ψ(Ax+Bz-b)`, `gx = A'u`, `gz = B'u`.
function _block_gap_from_dual(problem, primal, u, gx, gz, lambda, ridge)
    scale, penalty_dual = _penalty_dual(problem.penalty, gx, lambda,
                                        problem.x_constraint)
    ridge_dual = problem.z_constraint == :signed ?
                 sum(abs2, gz) : _negative_part_energy(gz)
    gap = primal + _loss_conjugate(problem.loss, u) / scale^2 +
          dot(problem.b, u) / scale +
          ridge_dual / (2 * ridge * scale^2) + penalty_dual / scale^2
    return max(zero(gap), gap)
end

function block_kkt_residual(problem::BlockLassoRidgeProblem, x, z,
                            lambda, ridge)
    _validate_lambda(lambda)
    _validate_lambda(ridge)
    length(x) == size(problem.A, 2) ||
        throw(DimensionMismatch("x must match the A columns"))
    length(z) == size(problem.B, 2) ||
        throw(DimensionMismatch("z must match the B columns"))
    problem.x_constraint == :nonnegative && minimum(x) < 0 &&
        throw(ArgumentError("x must be nonnegative"))
    problem.z_constraint == :nonnegative && minimum(z) < 0 &&
        throw(ArgumentError("z must be nonnegative"))
    residual = _loss_derivative!(problem.loss,
                                 problem.A * x + problem.B * z - problem.b)
    gx = adjoint(problem.A) * residual
    gz = adjoint(problem.B) * residual .+ ridge .* z
    vx = _kkt_violation.(problem.penalty, x, gx, lambda,
                         problem.x_constraint == :nonnegative)
    vz = problem.z_constraint == :nonnegative ?
         ifelse.(z .> 0, abs.(gz), max.(-gz, 0)) : abs.(gz)
    return max(maximum(vx), maximum(vz))
end

function _block_result(problem, coefficients, nx, lambda, ridge,
                       converged, reason, iterations, diagnostics)
    x = copy(view(coefficients, 1:nx))
    z = copy(view(coefficients, nx+1:length(coefficients)))
    r = problem.A * x + problem.B * z - problem.b
    objective = _block_primal(problem, x, z, lambda, ridge, r)
    kkt = block_kkt_residual(problem, x, z, lambda, ridge)
    return _penalized_result(x, objective, norm(r), kkt, (; lambda, ridge),
                             converged, reason, iterations, diagnostics;
                             slope=_penalty_slope(problem.penalty),
                             extra=(; z))
end

"""
Matrix-free `[A B]` operator, preserving dense or sparse device storage. The
solvers only use `mul!` with it and with its adjoint, `norm` and `size`.
Element access works too, so generic `AbstractMatrix` code (display,
`Matrix(D)`, fallbacks) is correct, but it is slow and not for hot loops.
"""
struct BlockDesign{T,MA,MB,V} <: AbstractMatrix{T}
    A::MA
    B::MB
    x::V
    z::V
    observations::V
    gradient_x::V
    gradient_z::V
end

function BlockDesign(A, B, b)
    T = eltype(b)
    make(n) = similar(b, T, n)
    x = make(size(A, 2))
    return BlockDesign{T,typeof(A),typeof(B),typeof(x)}(
        A, B, x, make(size(B, 2)), make(length(b)),
        make(size(A, 2)), make(size(B, 2)))
end

Base.size(D::BlockDesign) = (size(D.A, 1), size(D.A, 2) + size(D.B, 2))
Base.size(D::BlockDesign, i::Integer) = i == 1 ? size(D.A, 1) :
    i == 2 ? size(D.A, 2) + size(D.B, 2) : 1
LinearAlgebra.norm(D::BlockDesign) = sqrt(sum(abs2, D.A) + sum(abs2, D.B))

Base.@propagate_inbounds function Base.getindex(D::BlockDesign, i::Int, j::Int)
    nx = size(D.A, 2)
    return j <= nx ? D.A[i, j] : D.B[i, j - nx]
end

_frobenius_squared(D::BlockDesign) = sum(abs2, D.A) + sum(abs2, D.B)
_all_finite(D::BlockDesign) = _all_finite(D.A) && _all_finite(D.B)

# A one-line summary instead of printing every element of a large design.
function Base.show(io::IO, D::BlockDesign)
    print(io, size(D, 1), "×", size(D, 2), " BlockDesign{", eltype(D),
          "} [A B] with ", size(D.A, 2), " + ", size(D.B, 2), " columns")
end
Base.show(io::IO, ::MIME"text/plain", D::BlockDesign) = show(io, D)

function LinearAlgebra.mul!(out::AbstractVector, D::BlockDesign,
                            coefficients::AbstractVector)
    nx = size(D.A, 2)
    @views D.x .= coefficients[1:nx]
    @views D.z .= coefficients[nx+1:length(coefficients)]
    mul!(out, D.A, D.x)
    mul!(D.observations, D.B, D.z)
    out .+= D.observations
    return out
end

function LinearAlgebra.mul!(out::AbstractVector,
                            Dt::Adjoint{<:Any,<:BlockDesign},
                            residual::AbstractVector)
    D = parent(Dt)
    nx = size(D.A, 2)
    mul!(D.gradient_x, adjoint(D.A), residual)
    mul!(D.gradient_z, adjoint(D.B), residual)
    @views out[1:nx] .= D.gradient_x
    @views out[nx+1:length(out)] .= D.gradient_z
    return out
end

"""
Reusable FISTA solver for the sparse-plus-ridge block objective. CPU dense
designs materialize `[A B]`; all other designs (CPU sparse, and dense or CSR
device arrays) use a matrix-free block operator that stores no design copy.
"""
struct BlockFISTASolver{P,S,T}
    problem::P
    base::S
    nx::Int
    ridge::T
    step::T
end

# Dense matrix stored in host memory (an `Array`, or a strided view of one).
_host_dense(M) = M isa StridedMatrix && _root_array(M) isa Array
_root_array(M) = parent(M) === M ? M : _root_array(parent(M))

function BlockFISTASolver(problem::BlockLassoRidgeProblem, ridge;
                          step=:auto, stop=DualGapStop(), x0=nothing,
                          z0=nothing, power_iterations=50,
                          power_safety=1.2)
    _validate_lambda(ridge)
    T = eltype(problem.b)
    nx, nz = size(problem.A, 2), size(problem.B, 2)
    x_initial = similar(problem.b, T, nx)
    z_initial = similar(problem.b, T, nz)
    length(isnothing(x0) ? x_initial : x0) == nx ||
        throw(DimensionMismatch("x0 has wrong length"))
    length(isnothing(z0) ? z_initial : z0) == nz ||
        throw(DimensionMismatch("z0 has wrong length"))
    isnothing(x0) ? fill!(x_initial, zero(T)) : copyto!(x_initial, x0)
    isnothing(z0) ? fill!(z_initial, zero(T)) : copyto!(z_initial, z0)
    all(isfinite, x_initial) && all(isfinite, z_initial) ||
        throw(ArgumentError("initial coefficients must be finite"))
    problem.x_constraint == :nonnegative && minimum(x_initial) < 0 &&
        throw(ArgumentError("x0 must be nonnegative"))
    problem.z_constraint == :nonnegative && minimum(z_initial) < 0 &&
        throw(ArgumentError("z0 must be nonnegative"))
    # Only host-memory dense designs are materialized. A dense device array is
    # also a `StridedMatrix`, but copying it would hold a second design on the
    # device for the solver's lifetime, invisible to Julia's garbage collector.
    dense_cpu = _host_dense(problem.A) && _host_dense(problem.B)
    combined = dense_cpu ? hcat(problem.A, problem.B) :
               BlockDesign(problem.A, problem.B, problem.b)
    combined isa BlockDesign && step === :exact &&
        throw(ArgumentError("step=:exact needs a dense CPU design; use :power or :frobenius for sparse or device matrices"))
    # The two constituent matrices and b were validated by the block problem.
    # The ridge block is handled in the gradient and prox hooks below, so the
    # base problem only carries the design, the data and the loss.
    base_problem = _unvalidated_lasso_problem(combined, problem.b, :signed,
                                              problem.loss, L1())
    initial = similar(problem.b, T, nx+nz)
    @views initial[1:nx] .= x_initial
    @views initial[nx+1:end] .= z_initial
    base = FISTASolver(base_problem; step, stop, x0=initial,
                       power_iterations, power_safety)
    # A numeric step is interpreted as the step for the full block objective.
    actual_step = step isa Real ? base.step : inv(inv(base.step) + ridge)
    actual_step > 0 || throw(ArgumentError("block step underflowed to zero"))
    return BlockFISTASolver(problem, base, nx, T(ridge), T(actual_step))
end

function solve!(solver::BlockFISTASolver, lambda; warm_start=true)
    _validate_lambda(lambda)
    return _fista_solve!(solver, lambda; warm_start)
end

_fista_workspace(solver::BlockFISTASolver) = solver.base
_fista_step(solver::BlockFISTASolver) = solver.step
_block_sparse(solver::BlockFISTASolver) = view(solver.base.x, 1:solver.nx)
_block_smooth(solver::BlockFISTASolver) =
    view(solver.base.x, solver.nx+1:length(solver.base.x))

function _fista_gradient!(solver::BlockFISTASolver, y)
    p, base, nx = solver.problem, solver.base, solver.nx
    mul!(base.residual, base.problem.A, y)
    @. base.residual = base.residual - p.b
    _loss_derivative!(p.loss, base.residual)
    mul!(base.gradient, adjoint(base.problem.A), base.residual)
    @views base.gradient[nx+1:end] .+= solver.ridge .* y[nx+1:end]
    return nothing
end

function _fista_prox!(solver::BlockFISTASolver, step, lambda)
    p, base, nx = solver.problem, solver.base, solver.nx
    @views begin
        sparse_input = base.prox_input[1:nx]
        smooth_input = base.prox_input[nx+1:end]
        sparse_output = base.x[1:nx]
        smooth_output = base.x[nx+1:end]
        _penalty_prox!(p.penalty, sparse_output, sparse_input,
                       step * lambda, p.x_constraint)
        if p.z_constraint == :nonnegative
            @. smooth_output = max(smooth_input, 0)
        else
            copyto!(smooth_output, smooth_input)
        end
    end
    return nothing
end

# Workspace versions of the optimality checks. They overwrite the workspace
# residual and gradient, which are free once the prox step is done.
# Write `[A B]·coefficients - b` into the workspace residual and return it.
function _block_workspace_residual!(solver::BlockFISTASolver)
    p, base = solver.problem, solver.base
    mul!(base.residual, base.problem.A, base.x)
    @. base.residual = base.residual - p.b
    return base.residual
end

# Write `[A B]'u` into the workspace gradient; return its two blocks as views.
function _block_workspace_gradient!(solver::BlockFISTASolver, u)
    base, nx = solver.base, solver.nx
    mul!(base.gradient, adjoint(base.problem.A), u)
    return view(base.gradient, 1:nx),
           view(base.gradient, nx+1:length(base.gradient))
end

# Same quantity as `block_kkt_residual`, computed in the workspace: the prox
# output needs no validation and no array is allocated.
function _fista_kkt(solver::BlockFISTASolver, lambda)
    p, base, nx = solver.problem, solver.base, solver.nx
    x, z = _block_sparse(solver), _block_smooth(solver)
    u = _loss_derivative!(p.loss, _block_workspace_residual!(solver))
    gx, gz = _block_workspace_gradient!(solver, u)
    gz .+= solver.ridge .* z
    vx = view(base.prox_input, 1:nx)
    vz = view(base.prox_input, nx+1:length(base.prox_input))
    vx .= _kkt_violation.(p.penalty, x, gx, lambda,
                          p.x_constraint == :nonnegative)
    if p.z_constraint == :nonnegative
        @. vz = ifelse(z > 0, abs(gz), max(-gz, 0))
    else
        @. vz = abs(gz)
    end
    return max(maximum(vx), maximum(vz))
end

# The dual certificate needs both penalties to be positive.
_fista_gap_degenerate(solver::BlockFISTASolver, lambda) =
    iszero(lambda) || iszero(solver.ridge)
_fista_degenerate_reason(solver::BlockFISTASolver) = :kkt_dual_degenerate

function _fista_kkt_scale(solver::BlockFISTASolver)
    p = solver.problem
    return max(norm(_loss_correlations(p.A, p.b, p.loss), Inf),
               norm(_loss_correlations(p.B, p.b, p.loss), Inf), 1)
end

# Same quantity as `block_dual_gap`, computed in the workspace.
function _fista_gap(solver::BlockFISTASolver, lambda)
    p = solver.problem
    residual = _block_workspace_residual!(solver)
    primal = _block_primal(p, _block_sparse(solver), _block_smooth(solver),
                           lambda, solver.ridge, residual)
    u = _loss_derivative!(p.loss, residual)
    gx, gz = _block_workspace_gradient!(solver, u)
    return _block_gap_from_dual(p, primal, u, gx, gz, lambda, solver.ridge)
end

_fista_gap_tolerance(solver::BlockFISTASolver, stop) =
    _dual_gap_tolerance(solver.problem.b, solver.problem.loss, stop)

_fista_result(solver::BlockFISTASolver, lambda, converged, reason, iterations,
              diagnostics) =
    _block_result(solver.problem, solver.base.x, solver.nx, lambda,
                  solver.ridge, converged, reason, iterations, diagnostics)

init(problem::BlockLassoRidgeProblem, method::FISTA, ridge;
     x0=nothing, z0=nothing) =
    BlockFISTASolver(problem, ridge; step=method.step, stop=method.stop,
                      power_iterations=method.power_iterations,
                      power_safety=method.power_safety, x0, z0)

"""
Smallest sparse-block penalty at which `x = 0` solves the block problem at the
solver's ridge. Unlike plain LASSO this depends on the ridge block: it is
`maximum(abs, A'ψ(b - B*z₀))` (signed) or `max(0, maximum(A'ψ(b - B*z₀)))`
(nonnegative), where `z₀` is the ridge-only fit. `z₀` is computed with the
solver itself, to the solver's stopping tolerance, and is left in the
workspace as the warm start for the first path point.
"""
function _lambda_max(solver::BlockFISTASolver)
    p = solver.problem
    p.penalty isa L1 ||
        throw(ArgumentError("lambda_grid needs the L1 penalty; the Huber penalty has no zero-solution lambda_max, so pass lambdas explicitly"))
    # ‖A'ψ(r)‖∞ ≤ ‖A‖_F √(2ℓ(b)) at every point no worse than zero, so the
    # sparse block is exactly zero at this penalty.
    certain = sqrt(_frobenius_squared(p.A) * 2 * _loss_value(p.loss, p.b))
    iszero(certain) && return certain
    fit = solve!(solver, certain; warm_start=false)
    fit.converged ||
        @warn "The ridge-only fit behind lambda_max did not converge; the grid is approximate" stop_reason=fit.stop_reason
    u = _loss_derivative!(p.loss, p.B * fit.z - p.b)
    g = adjoint(p.A) * u
    return p.x_constraint == :signed ? maximum(abs, g) :
           max(zero(eltype(g)), -minimum(g))
end
