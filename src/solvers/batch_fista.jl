# Batched FISTA: many problems that share one design, solved in one run.
#
# The coefficients are an n × B matrix, so every iteration does matrix–matrix
# products with the design instead of B separate matrix–vector products.
# Everything that may differ between the B members enters by broadcasting:
# an array with B columns is per member, a vector or a scalar is shared.
# That holds for the data, the row weights, the L1 weights, the penalties
# and the step, so a new per-member quantity needs no new code path.
#
# Each member stops by its own test. A member that has passed is frozen: its
# column is no longer updated, so the returned column is exactly the point
# that passed, as in a single solve. All members still iterating share one
# momentum sequence, because they all started together.

"""
    BatchedProblem(problem; batch_size=nothing, b=nothing,
                   penalty_weights=nothing, row_weights=nothing)

`batch_size` variants of a `LassoProblem` or `BlockLassoRidgeProblem` that
share its design matrices, loss and constraints, to be solved together by
`FISTA`. Member `k` minimizes

    ∑ᵢ mᵢₖ ℓ(rᵢₖ) + λₖ ∑ⱼ wⱼₖ|xⱼₖ|  (+ γₖ/2 ‖zₖ‖²),   r = A*x (+ B*z) - b

What differs between members is given as a matrix with one column per
member; a vector is shared by all members; `nothing` keeps the base problem's
choice:

- `b`: the observations (`m × batch_size`).
- `penalty_weights`: positive L1 weights as in `WeightedL1`
  (`n × batch_size`, for a block problem one row per sparse-block column).
- `row_weights`: nonnegative weights of the observations in the loss
  (`m × batch_size`). A 0/1 matrix selects rows (cross-validation folds,
  subsampling); other values weight them (bootstrap), and an integer weight
  equals repeating the row. For least squares, member `k` is the ordinary
  problem with rows scaled by `sqrt.(row_weights[:, k])`.

The penalty `lambda` passed to `solve!` and the ridge penalty passed to
`init` may each be one number or one value per member. `batch_size` is
inferred from the matrices and is needed only when none is given.

The arrays are copied next to `b` of the base problem (same device and
element type). The Huber penalty is not supported; the Huber loss is.

```julia
batch = BatchedProblem(problem; penalty_weights=W, row_weights=mask)
solver = init(batch, FISTA(), ridge)      # no ridge for a LassoProblem
result = solve!(solver, lambda)           # result.x is n × batch_size
result.converged; result.iterations       # one entry per member
result[3]                                 # member 3 as an ordinary SolveResult
```
"""
struct BatchedProblem{P<:Union{LassoProblem,BlockLassoRidgeProblem},MB,MW,MR} <: AbstractProblem
    problem::P
    batch_size::Int
    b::MB
    penalty_weights::MW
    row_weights::MR
end

_sparse_design(p::LassoProblem) = p.A
_sparse_design(p::BlockLassoRidgeProblem) = p.A
_ridge_design(::LassoProblem) = nothing
_ridge_design(p::BlockLassoRidgeProblem) = p.B
_sparse_constraint(p::LassoProblem) = p.constraint
_sparse_constraint(p::BlockLassoRidgeProblem) = p.x_constraint
_ridge_constraint(::LassoProblem) = :signed
_ridge_constraint(p::BlockLassoRidgeProblem) = p.z_constraint

# Copy a per-member or shared array next to `template` (device, element type).
function _batch_array(template, values, rows, name)
    values isa AbstractVecOrMat ||
        throw(ArgumentError("$name must be a vector (shared) or a matrix with one column per member"))
    size(values, 1) == rows ||
        throw(DimensionMismatch("$name must have $rows rows"))
    out = similar(template, eltype(template), size(values)...)
    copyto!(out, values)
    return out
end

function BatchedProblem(problem::Union{LassoProblem,BlockLassoRidgeProblem};
                        batch_size=nothing, b=nothing, penalty_weights=nothing,
                        row_weights=nothing)
    problem.penalty isa Huber &&
        throw(ArgumentError("batched solves support the L1 and WeightedL1 penalties, not the Huber penalty"))
    m, n = size(_sparse_design(problem))
    data = isnothing(b) ? problem.b : _batch_array(problem.b, b, m, "b")
    all(isfinite, data) || throw(ArgumentError("b must be finite"))
    weights = if isnothing(penalty_weights)
        problem.penalty isa WeightedL1 ? problem.penalty.weights : nothing
    else
        w = _batch_array(problem.b, penalty_weights, n, "penalty_weights")
        all(v -> isfinite(v) && v > 0, w) ||
            throw(ArgumentError("penalty_weights must be finite and positive"))
        w
    end
    rows = if isnothing(row_weights)
        nothing
    else
        r = _batch_array(problem.b, row_weights, m, "row_weights")
        all(v -> isfinite(v) && v >= 0, r) ||
            throw(ArgumentError("row_weights must be finite and nonnegative"))
        r
    end
    sizes = unique([size(a, 2) for a in (data, weights, rows)
                    if a isa AbstractMatrix])
    length(sizes) <= 1 ||
        throw(DimensionMismatch("b, penalty_weights and row_weights disagree on the number of members: $sizes"))
    if isnothing(batch_size)
        isempty(sizes) &&
            throw(ArgumentError("pass batch_size when no argument has one column per member"))
        batch_size = only(sizes)
    end
    batch_size isa Integer && batch_size > 0 ||
        throw(ArgumentError("batch_size must be a positive integer"))
    isempty(sizes) || only(sizes) == batch_size ||
        throw(DimensionMismatch("batch_size is $batch_size but the matrices have $(only(sizes)) columns"))
    return BatchedProblem(problem, Int(batch_size), data, weights, rows)
end

Base.length(p::BatchedProblem) = p.batch_size

function Base.show(io::IO, p::BatchedProblem)
    per_member = [name for (name, a) in (("b", p.b),
                                         ("penalty_weights", p.penalty_weights),
                                         ("row_weights", p.row_weights))
                  if a isa AbstractMatrix]
    print(io, "BatchedProblem(", p.batch_size, " × ",
          nameof(typeof(p.problem)), ", per member: ",
          isempty(per_member) ? "penalties only" : join(per_member, ", "), ")")
end

"""
    BatchSolveResult

Owned snapshot of a batched solve. `x` (and `z` for a block problem) has one
column per member. `objective`, `residual_norm`, `converged`, `stop_reason`,
`iterations`, `lambda`, `kkt_residual`, `kkt_ratio` (and `ridge`) are host
vectors with one entry per member. `residual_norm` includes the row weights,
as in the equivalent row-scaled single problem. `result[k]` is member `k` as
an ordinary [`SolveResult`](@ref); `length(result)` is the batch size.
"""
struct BatchSolveResult{M,T,F<:NamedTuple,D<:NamedTuple}
    x::M
    objective::Vector{T}
    residual_norm::Vector{T}
    converged::Vector{Bool}
    stop_reason::Vector{Symbol}
    iterations::Vector{Int}
    details::F
    diagnostics::D
end

Base.propertynames(r::BatchSolveResult) =
    (fieldnames(BatchSolveResult)..., keys(getfield(r, :details))...)

Base.getproperty(r::BatchSolveResult, name::Symbol) =
    hasfield(BatchSolveResult, name) ? getfield(r, name) :
    getproperty(getfield(r, :details), name)

Base.length(r::BatchSolveResult) = length(r.converged)
Base.firstindex(r::BatchSolveResult) = 1
Base.lastindex(r::BatchSolveResult) = length(r)

_member(values::AbstractMatrix, k) = values[:, k]
_member(values::AbstractVector, k) = values[k]
_member(value, k) = value

function Base.getindex(r::BatchSolveResult, k::Integer)
    1 <= k <= length(r) || throw(BoundsError(r, k))
    return SolveResult(_member(r.x, k), r.objective[k], r.residual_norm[k],
                       r.converged[k], r.stop_reason[k], r.iterations[k],
                       map(v -> _member(v, k), r.details),
                       map(v -> _member(v, k), r.diagnostics))
end

function Base.show(io::IO, r::BatchSolveResult)
    print(io, "BatchSolveResult(", count(r.converged), " of ", length(r),
          " members converged, ", size(r.x, 1), " coefficients")
    hasproperty(r, :z) && print(io, " + ", size(r.z, 1), " ridge coefficients")
    print(io, ", iterations ", minimum(r.iterations), "–",
          maximum(r.iterations), ")")
end

Base.show(io::IO, ::MIME"text/plain", r::BatchSolveResult) = show(io, r)

"""
Reusable batched FISTA workspace for a [`BatchedProblem`](@ref). All
coefficient, gradient and residual arrays have one column per member and stay
on the device of the data; per-member penalties and steps are `1 × B` rows.

During a solve the members still iterating are kept in the leading `width`
columns: a member that stops is swapped behind them, so every product runs
only on the members that still need it. `order` records which member each
column holds. Outside a solve the columns are in member order.
"""
struct BatchFISTASolver{P,DB,DW,DR,M,Z,R,W,T,S}
    problem::P
    b::DB                 # per-member data: own copies that follow `order`;
    penalty_weights::DW   # shared data is the problem's (vector or number)
    row_weights::DR
    x::M                  # n × B sparse-block coefficients
    y::M
    x_previous::M
    gradient_x::M
    work_x::M
    z::Z                  # nz × B ridge-block coefficients, or nothing
    yz::Z
    z_previous::Z
    gradient_z::Z
    work_z::Z
    residual::R           # m × B
    work_rows::R
    lambda::W             # 1 × B rows on the device
    ridge::W
    step::W
    row::W                # scratch for column reductions
    order::Vector{Int}    # member held by each working column
    width::Base.RefValue{Int}   # leading columns still iterating
    ridges::Vector{T}     # host copies, in member order
    steps::Vector{T}
    gap_scale::Vector{T}  # 2∑mℓ(b) per member, the dual-gap tolerance scale
    kkt_scale::Vector{T}  # zero-penalty fallback scale per member
    stop::S
end

# A per-member setting as a host vector of length B.
function _member_values(value, B, T, name)
    values = value isa Real ? fill(T(value), B) : T.(vec(collect(value)))
    length(values) == B ||
        throw(DimensionMismatch("$name must be one number or one value per member ($B)"))
    all(v -> isfinite(v) && v >= 0, values) ||
        throw(ArgumentError("$name must be finite and nonnegative"))
    return values
end

_batch_one(p::BatchedProblem) = one(eltype(p.problem.b))
_row_weights(p::BatchedProblem) =
    isnothing(p.row_weights) ? _batch_one(p) : p.row_weights
_l1_weights(p::BatchedProblem) =
    isnothing(p.penalty_weights) ? _batch_one(p) : p.penalty_weights

# The leading `k` columns of a per-member array; shared data is unchanged.
_cols(a::AbstractMatrix, k) = view(a, :, 1:k)
_cols(a, k) = a

"""
The solver's arrays restricted to the members still iterating (all members
outside a solve). Views of the leading columns are contiguous, so products
stay BLAS and device calls.
"""
function _active(solver::BatchFISTASolver)
    k = solver.width[]
    return (x=_cols(solver.x, k), y=_cols(solver.y, k),
            x_previous=_cols(solver.x_previous, k),
            gradient_x=_cols(solver.gradient_x, k),
            work_x=_cols(solver.work_x, k), z=_cols(solver.z, k),
            yz=_cols(solver.yz, k), z_previous=_cols(solver.z_previous, k),
            gradient_z=_cols(solver.gradient_z, k),
            work_z=_cols(solver.work_z, k),
            residual=_cols(solver.residual, k),
            work_rows=_cols(solver.work_rows, k),
            lambda=_cols(solver.lambda, k), ridge=_cols(solver.ridge, k),
            step=_cols(solver.step, k), row=_cols(solver.row, k),
            b=_cols(solver.b, k), W=_cols(solver.penalty_weights, k),
            M=_cols(solver.row_weights, k))
end

# Column sums / maxima of a work array, returned on the host.
function _column_sums!(row, buffer)
    sum!(row, buffer)
    return vec(Array(row))
end

function _column_maxima!(row, buffer)
    maximum!(row, buffer)
    return vec(Array(row))
end

function _batch_start(template, start, rows, B, name, nonnegative)
    out = similar(template, eltype(template), rows, B)
    if isnothing(start)
        fill!(out, zero(eltype(out)))
    else
        size(start, 1) == rows && size(start, 2) in (1, B) ||
            throw(DimensionMismatch("$name must have $rows rows and 1 or $B columns"))
        out .= start
        all(isfinite, out) || throw(ArgumentError("$name must be finite"))
        nonnegative && minimum(out) < 0 &&
            throw(ArgumentError("$name must be nonnegative"))
    end
    return out
end

function BatchFISTASolver(problem::BatchedProblem, ridge=nothing;
                          step=:auto, stop=DualGapStop(), x0=nothing,
                          z0=nothing, power_iterations=50, power_safety=1.2)
    stop isa Union{DualGapStop,KKTStop} ||
        throw(ArgumentError("batched FISTA stops by DualGapStop or KKTStop"))
    base = problem.problem
    A, Bz = _sparse_design(base), _ridge_design(base)
    has_ridge = !isnothing(Bz)
    has_ridge == !isnothing(ridge) ||
        throw(ArgumentError(has_ridge ? "a block problem needs its ridge penalty: init(problem, method, ridge)" :
                                        "a LassoProblem has no ridge penalty"))
    isnothing(z0) || has_ridge ||
        throw(ArgumentError("z0 needs a block problem"))
    T, B = eltype(base.b), problem.batch_size
    m, n = size(A)
    ridges = has_ridge ? _member_values(ridge, B, T, "ridge") : zeros(T, B)

    x = _batch_start(base.b, x0, n, B, "x0", _sparse_constraint(base) == :nonnegative)
    z = has_ridge ? _batch_start(base.b, z0, size(Bz, 2), B, "z0",
                                 _ridge_constraint(base) == :nonnegative) : nothing
    like(a) = isnothing(a) ? nothing : similar(a)
    row(values) = copyto!(similar(base.b, T, 1, B), values)
    own(a) = a isa AbstractMatrix ? copy(a) : a

    # Without row weights all members share the Lipschitz bound of the
    # design. With row weights, `:auto` and `:power` estimate the bound of
    # every member's own weighted design (below, in the finished workspace),
    # which is what a single solve of that member would use; `:exact` and
    # `:frobenius` scale the shared bound by the member's largest weight.
    # The ridge adds to the bound, member by member.
    member_power = !isnothing(problem.row_weights) && step in (:auto, :power)
    steps = if step isa Real
        isfinite(step) && step > 0 ||
            throw(ArgumentError("step must be :auto, :exact, :power, :frobenius, or positive"))
        fill(T(step), B)
    elseif member_power
        ones(T, B)
    else
        design = !has_ridge ? A :
                 _host_dense(A) && _host_dense(Bz) ? hcat(A, Bz) :
                 BlockDesign(A, Bz, base.b)
        design isa BlockDesign && step === :exact &&
            throw(ArgumentError("step=:exact needs a dense CPU design; use :power or :frobenius for sparse or device matrices"))
        bound = _squared_norm(design, base.b, step; power_iterations,
                              power_safety)
        lipschitz = iszero(bound) ? one(T) : T(bound)
        weights = problem.row_weights
        largest = isnothing(weights) ? ones(T, B) :
                  weights isa AbstractMatrix ? vec(Array(maximum(weights; dims=1))) :
                  fill(T(maximum(weights)), B)
        [inv(lipschitz * (iszero(largest[k]) ? one(T) : largest[k]) + ridges[k])
         for k in 1:B]
    end
    all(s -> isfinite(s) && s > 0, steps) ||
        throw(ArgumentError("a batched step is not finite and positive"))

    residual = similar(base.b, T, m, B)
    solver = BatchFISTASolver(problem, own(problem.b),
                              own(_l1_weights(problem)),
                              own(_row_weights(problem)), x, copy(x),
                              similar(x), similar(x), similar(x), z, like(z),
                              like(z), like(z), like(z), residual,
                              similar(residual), row(zeros(T, B)),
                              row(ridges), row(steps), row(zeros(T, B)),
                              collect(1:B), Ref(B), ridges, steps,
                              zeros(T, B), zeros(T, B), stop)
    if member_power
        bounds = _batch_power_bounds!(solver; iterations=power_iterations,
                                      safety=power_safety)
        solver.steps .= inv.(ifelse.(iszero.(bounds .+ ridges), one(T),
                                     bounds .+ ridges))
        all(s -> isfinite(s) && s > 0, solver.steps) ||
            throw(ArgumentError("a batched step is not finite and positive"))
        copyto!(solver.step, solver.steps)
    end
    _batch_data_scales!(solver)
    return solver
end

"""
Power estimate of `‖√mₖ ⊙ [A B]‖₂²` for every member at once, times
`safety`: the batched form of `_power_squared_norm`, in the solver's own
arrays. A member whose estimate vanishes (no weighted rows) gets the
Frobenius bound instead.
"""
function _batch_power_bounds!(solver::BatchFISTASolver; iterations=50,
                              safety=1.2)
    iterations isa Integer && iterations > 0 ||
        throw(ArgumentError("power iterations must be positive"))
    safety > 1 || throw(ArgumentError("power safety must exceed 1"))
    base = solver.problem.problem
    A, Bz = _sparse_design(base), _ridge_design(base)
    has_ridge = !isnothing(Bz)
    T = eltype(base.b)
    v = _active(solver)
    start = inv(sqrt(T(size(A, 2) + (has_ridge ? size(Bz, 2) : 0))))
    fill!(v.y, start)
    has_ridge && fill!(v.yz, start)
    function apply!()
        mul!(v.residual, A, v.y)
        has_ridge && mul!(v.residual, Bz, v.yz, true, true)
        return nothing
    end
    for _ in 1:iterations
        apply!()
        v.residual .= v.M .* v.residual
        mul!(v.gradient_x, adjoint(A), v.residual)
        v.work_x .= v.gradient_x .^ 2
        squares = _column_sums!(v.row, v.work_x)
        if has_ridge
            mul!(v.gradient_z, adjoint(Bz), v.residual)
            v.work_z .= v.gradient_z .^ 2
            squares .+= _column_sums!(v.row, v.work_z)
        end
        copyto!(v.row, [iszero(s) ? one(T) : sqrt(s) for s in squares])
        v.y .= v.gradient_x ./ v.row
        has_ridge && (v.yz .= v.gradient_z ./ v.row)
    end
    apply!()
    v.work_rows .= v.M .* v.residual .^ 2
    bounds = T(safety) .* _column_sums!(v.row, v.work_rows)
    if any(iszero, bounds)
        frobenius = T(_frobenius_squared(A) +
                      (has_ridge ? _frobenius_squared(Bz) : 0))
        v.work_rows .= v.M .* one(T)
        largest = _column_maxima!(v.row, v.work_rows)
        bounds .= ifelse.(iszero.(bounds), frobenius .* largest, bounds)
    end
    return bounds
end

init(problem::BatchedProblem{<:LassoProblem}, method::FISTA; x0=nothing) =
    BatchFISTASolver(problem; step=method.step, stop=method.stop, x0,
                     power_iterations=method.power_iterations,
                     power_safety=method.power_safety)

init(problem::BatchedProblem{<:BlockLassoRidgeProblem}, method::FISTA, ridge;
     x0=nothing, z0=nothing) =
    BatchFISTASolver(problem, ridge; step=method.step, stop=method.stop, x0,
                     z0, power_iterations=method.power_iterations,
                     power_safety=method.power_safety)

Base.length(solver::BatchFISTASolver) = solver.problem.batch_size

function Base.show(io::IO, solver::BatchFISTASolver)
    print(io, "BatchFISTASolver(", solver.problem, ", ",
          nameof(typeof(solver.stop)), ")")
end

Base.show(io::IO, ::MIME"text/plain", solver::BatchFISTASolver) =
    show(io, solver)

_loss_rho(::LeastSquares, r) = r^2 / 2
_loss_rho(loss::Huber, r) = _huber_rho(r, loss.delta)

# Exchange two columns of a per-member array; shared data has none.
function _swap_columns!(a::AbstractMatrix, i, j, scratch)
    left, right = view(a, :, i), view(a, :, j)
    copyto!(scratch, left)
    copyto!(left, right)
    copyto!(right, scratch)
    return nothing
end
_swap_columns!(a, i, j, scratch) = nothing

# Exchange working columns `i` and `j` in everything a member owns. The
# gradient, residual, work and extrapolation arrays are recomputed before
# they are read again, so they are not moved (the work arrays are scratch).
function _batch_swap!(solver::BatchFISTASolver, i, j)
    i == j && return nothing
    coefficient = view(solver.work_x, :, 1)
    observation = view(solver.work_rows, :, 1)
    single = view(solver.row, :, 1)
    _swap_columns!(solver.x, i, j, coefficient)
    _swap_columns!(solver.x_previous, i, j, coefficient)
    _swap_columns!(solver.penalty_weights, i, j, coefficient)
    if !isnothing(solver.z)
        ridge_coefficient = view(solver.work_z, :, 1)
        _swap_columns!(solver.z, i, j, ridge_coefficient)
        _swap_columns!(solver.z_previous, i, j, ridge_coefficient)
    end
    _swap_columns!(solver.b, i, j, observation)
    _swap_columns!(solver.row_weights, i, j, observation)
    _swap_columns!(solver.lambda, i, j, single)
    _swap_columns!(solver.ridge, i, j, single)
    _swap_columns!(solver.step, i, j, single)
    solver.order[i], solver.order[j] = solver.order[j], solver.order[i]
    return nothing
end

# Put the per-member data back in member order and make all members active.
# The coefficients are restored by the caller (or are a valid start anyway).
function _batch_restore!(solver::BatchFISTASolver)
    p = solver.problem
    B = p.batch_size
    solver.width[] = B
    issorted(solver.order) && return nothing
    solver.b isa AbstractMatrix && copyto!(solver.b, p.b)
    solver.penalty_weights isa AbstractMatrix &&
        copyto!(solver.penalty_weights, p.penalty_weights)
    solver.row_weights isa AbstractMatrix &&
        copyto!(solver.row_weights, p.row_weights)
    copyto!(solver.ridge, solver.ridges)
    copyto!(solver.step, solver.steps)
    solver.order .= 1:B
    return nothing
end

# Write the correlations `A'(m ⊙ ψ(R))` of the array in `residual` into
# `gradient_x` (and `gradient_z`).
function _batch_correlations!(solver::BatchFISTASolver, v=_active(solver))
    base = solver.problem.problem
    A, Bz = _sparse_design(base), _ridge_design(base)
    R = v.residual
    _loss_derivative!(base.loss, R)
    R .= v.M .* R
    mul!(v.gradient_x, adjoint(A), R)
    isnothing(Bz) || mul!(v.gradient_z, adjoint(Bz), R)
    return nothing
end

# Per-member scales that depend only on the data: the dual-gap tolerance
# scale 2∑mℓ(b) and the zero-penalty fallback scale max(‖A'(mψ(b))‖∞, 1).
function _batch_data_scales!(solver::BatchFISTASolver)
    base = solver.problem.problem
    v = _active(solver)
    R = v.residual
    R .= v.b
    v.work_rows .= v.M .* _loss_rho.(Ref(base.loss), R)
    solver.gap_scale .= 2 .* _column_sums!(v.row, v.work_rows)
    _batch_correlations!(solver, v)
    v.work_x .= abs.(v.gradient_x)
    scale = _column_maxima!(v.row, v.work_x)
    if !isnothing(v.z)
        v.work_z .= abs.(v.gradient_z)
        scale = max.(scale, _column_maxima!(v.row, v.work_z))
    end
    solver.kkt_scale .= max.(scale, one(eltype(scale)))
    return nothing
end

# Residual `A*x (+ B*z) - b` of the active members at the given coefficients.
function _batch_residual!(solver::BatchFISTASolver, v, x, z)
    base = solver.problem.problem
    A, Bz = _sparse_design(base), _ridge_design(base)
    R = v.residual
    mul!(R, A, x)
    isnothing(Bz) || mul!(R, Bz, z, true, true)
    R .= R .- v.b
    return R
end

"""
Optimality of the active members at the current coefficients: objective,
weighted residual norm, KKT residual (per unit L1 weight) and, if
`with_gap`, the primal-dual gap. Overwrites the gradient, residual and work
arrays, which are free between a prox step and the next gradient. Returns
host vectors, one entry per working column.
"""
function _batch_optimality!(solver::BatchFISTASolver, with_gap::Bool,
                            v=_active(solver))
    base = solver.problem.problem
    A, Bz = _sparse_design(base), _ridge_design(base)
    M, W, X, Z, lam, gamma = v.M, v.W, v.x, v.z, v.lambda, v.ridge
    nonnegative_x = _sparse_constraint(base) == :nonnegative
    nonnegative_z = _ridge_constraint(base) == :nonnegative
    has_ridge = !isnothing(Bz)
    lambdas, ridges = vec(Array(lam)), vec(Array(gamma))

    R = _batch_residual!(solver, v, X, Z)
    S = v.work_rows
    S .= M .* _loss_rho.(Ref(base.loss), R)
    loss = _column_sums!(v.row, S)
    S .= M .* R .^ 2
    residual_norm = sqrt.(_column_sums!(v.row, S))
    v.work_x .= W .* abs.(X)
    primal = loss .+ lambdas .* _column_sums!(v.row, v.work_x)
    if has_ridge
        v.work_z .= Z .^ 2
        primal .+= ridges ./ 2 .* _column_sums!(v.row, v.work_z)
    end

    _loss_derivative!(base.loss, R)                 # R = ψ(r)
    conjugate = data_term = nothing
    if with_gap
        S .= M .* R .^ 2
        conjugate = _column_sums!(v.row, S) ./ 2
        S .= v.b .* M .* R
        data_term = _column_sums!(v.row, S)
    end
    R .= M .* R                                     # R = u = m ⊙ ψ(r)
    Gx = v.gradient_x
    mul!(Gx, adjoint(A), R)
    has_ridge && mul!(v.gradient_z, adjoint(Bz), R)

    gap = fill(eltype(primal)(NaN), length(primal))
    if with_gap
        # Branch outside the broadcast: a ternary would allocate its result.
        if nonnegative_x
            v.work_x .= .-Gx ./ W
        else
            v.work_x .= abs.(Gx) ./ W
        end
        bound = max.(_column_maxima!(v.row, v.work_x), 0)
        ridge_dual = zero(primal)
        if has_ridge
            Gz = v.gradient_z
            if nonnegative_z
                v.work_z .= min.(Gz, 0) .^ 2
            else
                v.work_z .= Gz .^ 2
            end
            ridge_dual = _column_sums!(v.row, v.work_z)
        end
        for k in eachindex(gap)
            # No dual certificate without both penalties.
            (iszero(lambdas[k]) || (has_ridge && iszero(ridges[k]))) && continue
            scale = max(one(bound[k]), bound[k] / lambdas[k])
            value = primal[k] + conjugate[k] / scale^2 + data_term[k] / scale
            has_ridge &&
                (value += ridge_dual[k] / (2 * ridges[k] * scale^2))
            gap[k] = max(zero(value), value)
        end
    end

    v.work_x .= _kkt_violation.(L1(), X, Gx, lam .* W, nonnegative_x) ./ W
    kkt = _column_maxima!(v.row, v.work_x)
    if has_ridge
        Gz = v.gradient_z
        if nonnegative_z
            v.work_z .= ifelse.(Z .> 0, abs.(Gz .+ gamma .* Z),
                                max.(.-(Gz .+ gamma .* Z), 0))
        else
            v.work_z .= abs.(Gz .+ gamma .* Z)
        end
        kkt = max.(kkt, _column_maxima!(v.row, v.work_z))
    end
    return (objective=primal, residual_norm=residual_norm, kkt=kkt, gap=gap,
            lambda=lambdas)
end

# Largest change and largest magnitude of every active member's coefficients.
function _batch_change!(solver::BatchFISTASolver, v=_active(solver))
    v.work_x .= abs.(v.x .- v.x_previous)
    change = _column_maxima!(v.row, v.work_x)
    v.work_x .= abs.(v.x)
    magnitude = _column_maxima!(v.row, v.work_x)
    if !isnothing(v.z)
        v.work_z .= abs.(v.z .- v.z_previous)
        change = max.(change, _column_maxima!(v.row, v.work_z))
        v.work_z .= abs.(v.z)
        magnitude = max.(magnitude, _column_maxima!(v.row, v.work_z))
    end
    return change, magnitude
end

# Working columns whose stopping test passes now, as `(column => reason)`
# pairs. `dual_gap` (member order) records the certificate of members
# stopped by it.
function _batch_passed!(solver::BatchFISTASolver, stop::KKTStop, v, dual_gap)
    optimality = _batch_optimality!(solver, false, v)
    return [j => :kkt for j in eachindex(optimality.kkt)
            if optimality.kkt[j] <= _kkt_tolerance(stop, optimality.lambda[j])]
end

function _batch_passed!(solver::BatchFISTASolver, stop::DualGapStop, v,
                        dual_gap)
    change, magnitude = _batch_change!(solver, v)
    gated = change .<= stop.tol .* magnitude
    any(gated) || return Pair{Int,Symbol}[]
    optimality = _batch_optimality!(solver, true, v)
    fallback = isnothing(solver.z) ? :kkt_zero_penalty : :kkt_dual_degenerate
    passed = Pair{Int,Symbol}[]
    for j in eachindex(gated)
        gated[j] || continue
        member = solver.order[j]
        if isnan(optimality.gap[j])       # no certificate: scaled KKT instead
            optimality.kkt[j] <= stop.tol * solver.kkt_scale[member] &&
                push!(passed, j => fallback)
        elseif optimality.gap[j] <= stop.tol * solver.gap_scale[member]
            dual_gap[member] = optimality.gap[j]
            push!(passed, j => :dual_gap)
        end
    end
    return passed
end

function _batch_gradient!(solver::BatchFISTASolver, v=_active(solver))
    base = solver.problem.problem
    A, Bz = _sparse_design(base), _ridge_design(base)
    R = _batch_residual!(solver, v, v.y, v.yz)
    _loss_derivative!(base.loss, R)
    R .= v.M .* R
    mul!(v.gradient_x, adjoint(A), R)
    if !isnothing(Bz)
        mul!(v.gradient_z, adjoint(Bz), R)
        v.gradient_z .+= v.ridge .* v.yz
    end
    return nothing
end

# Proximal step of every active member.
function _batch_prox!(solver::BatchFISTASolver, v=_active(solver))
    base = solver.problem.problem
    W, step, lam = v.W, v.step, v.lambda
    X, Y, G = v.x, v.y, v.gradient_x
    if _sparse_constraint(base) == :nonnegative
        @. X = max(Y - step * G - step * lam * W, 0)
    else
        @. X = sign(Y - step * G) * max(abs(Y - step * G) - step * lam * W, 0)
    end
    if !isnothing(v.z)
        Z, Yz, Gz = v.z, v.yz, v.gradient_z
        if _ridge_constraint(base) == :nonnegative
            @. Z = max(Yz - step * Gz, 0)
        else
            @. Z = Yz - step * Gz
        end
    end
    return nothing
end

"""After a stopping test at iteration `i`, the next is at least `i ÷ 20` later."""
const BATCH_CHECK_SPACING = 20

"""
    solve!(solver::BatchFISTASolver, lambda; warm_start=true)

Solve every member at `lambda` (one number, or one value per member) and
return a [`BatchSolveResult`](@ref). By default the current coefficients
initialize the solve; `warm_start=false` resets them to zero. Each member
stops by the solver's rule applied to that member alone (`DualGapStop` or
`KKTStop`, as in a single solve). A stopped member keeps the point that
passed and costs nothing afterwards; the run ends when all members have
stopped or at `maxiter`.

A stopping test costs about one iteration of the whole batch, so tests are
spaced: after a test at iteration `i` the next one is
`max(check_every, i ÷ 20)` iterations later. A member therefore stops at
most 5 % later than its test would first pass, at a point that is at least
as converged.
"""
function solve!(solver::BatchFISTASolver, lambda; warm_start=true)
    p, stop = solver.problem, solver.stop
    T, B = eltype(p.problem.b), p.batch_size
    lambdas = _member_values(lambda, B, T, "lambda")
    _batch_restore!(solver)        # only after an interrupted solve
    copyto!(solver.lambda, lambdas)
    has_ridge = !isnothing(solver.z)
    if !warm_start
        fill!(solver.x, zero(T))
        has_ridge && fill!(solver.z, zero(T))
    end

    iterations = fill(stop.maxiter, B)
    reasons = fill(:maxiter, B)
    converged = fill(false, B)
    dual_gap = fill(T(NaN), B)
    # Record the members that passed and move them behind the active ones.
    # From the last column down, so that the column swapped in is active.
    function freeze!(passed, iteration)
        for (j, reason) in sort!(passed; by=first, rev=true)
            member = solver.order[j]
            iterations[member], reasons[member] = iteration, reason
            converged[member] = true
            _batch_swap!(solver, j, solver.width[])
            solver.width[] -= 1
        end
        return _active(solver)
    end
    v = _active(solver)
    # As in a single solve, a KKT stop first tests the starting point.
    stop isa KKTStop &&
        (v = freeze!(_batch_passed!(solver, stop, v, dual_gap), 0))
    copyto!(v.y, v.x)
    has_ridge && copyto!(v.yz, v.z)

    t = one(T)
    next_check = stop.check_every
    for iteration in 1:stop.maxiter
        solver.width[] == 0 && break
        copyto!(v.x_previous, v.x)
        has_ridge && copyto!(v.z_previous, v.z)
        _batch_gradient!(solver, v)
        _batch_prox!(solver, v)
        if iteration >= next_check || iteration == stop.maxiter
            passed = _batch_passed!(solver, stop, v, dual_gap)
            isempty(passed) || (v = freeze!(passed, iteration))
            next_check = iteration + max(stop.check_every,
                                         iteration ÷ BATCH_CHECK_SPACING)
        end
        next_t = (one(t) + sqrt(one(t) + 4t^2)) / 2
        momentum = (t - one(t)) / next_t
        @. v.y = v.x + momentum * (v.x - v.x_previous)
        has_ridge && @. v.yz = v.z + momentum * (v.z - v.z_previous)
        t = next_t
    end
    return _batch_result(solver, lambdas, converged, reasons, iterations,
                         dual_gap)
end

# Final diagnostics of all members, then everything back in member order.
function _batch_result(solver::BatchFISTASolver, lambdas, converged, reasons,
                       iterations, dual_gap)
    solver.width[] = solver.problem.batch_size
    optimality = _batch_optimality!(solver, false)
    position = invperm(solver.order)      # working column of each member
    moved = !issorted(solver.order)
    member_order(values) = moved ? values[position] : values
    kkt = member_order(optimality.kkt)
    x = moved ? solver.x[:, position] : copy(solver.x)
    moved && copyto!(solver.x, x)
    z = nothing
    if !isnothing(solver.z)
        z = moved ? solver.z[:, position] : copy(solver.z)
        moved && copyto!(solver.z, z)
    end
    _batch_restore!(solver)
    copyto!(solver.lambda, lambdas)

    ratio = [_kkt_ratio(kkt[k], lambdas[k]) for k in eachindex(lambdas)]
    large = [!iszero(lambdas[k]) && ratio[k] > 0.1 for k in eachindex(lambdas)]
    if any(large)
        @warn "Batched solver returned members with a large final optimality residual" quantity=:kkt_over_lambda members=count(large) largest_ratio=maximum(ratio[large]) threshold=0.1
    end
    penalties = (lambda=lambdas, kkt_residual=kkt, kkt_ratio=ratio)
    details = isnothing(z) ? penalties :
              merge((z=z,), penalties, (ridge=copy(solver.ridges),))
    diagnostics = (step=copy(solver.steps), dual_gap=dual_gap)
    return BatchSolveResult(x, member_order(optimality.objective),
                            member_order(optimality.residual_norm), converged,
                            reasons, iterations, details, diagnostics)
end

"""
Smallest penalty of every member at which its sparse block is zero, as a
host vector. For a block problem this solves the ridge-only fit of all
members once and leaves it in the workspace (see `lambda_grid`).
"""
function _lambda_max(solver::BatchFISTASolver)
    base = solver.problem.problem
    T = eltype(base.b)
    if !isnothing(solver.z)
        # ‖A'(m⊙ψ(r))‖∞ ≤ ‖A‖_F √(max m) √(2∑mℓ(b)): no member keeps a
        # nonzero sparse block at this penalty.
        largest = T(maximum(solver.row_weights))
        certain = sqrt.(_frobenius_squared(_sparse_design(base)) .* largest .*
                        solver.gap_scale)
        all(iszero, certain) && return certain
        fit = solve!(solver, certain; warm_start=false)
        all(fit.converged) ||
            @warn "The ridge-only fit behind lambda_max did not converge for every member; the grid is approximate" members=count(!, fit.converged)
    end
    v = _active(solver)
    R = v.residual
    if isnothing(v.z)
        R .= v.b
    else
        mul!(R, _ridge_design(base), v.z)
        R .= v.b .- R
    end
    _batch_correlations!(solver, v)
    signed = _sparse_constraint(base) == :signed
    if signed
        v.work_x .= abs.(v.gradient_x) ./ v.W
    else
        v.work_x .= v.gradient_x ./ v.W
    end
    return max.(_column_maxima!(v.row, v.work_x), zero(T))
end

"""
    lambda_grid(solver::BatchFISTASolver; min_ratio=1e-4, n_lambdas=30)

Descending grid for a batch: a vector of `n_lambdas` entries, each holding
one penalty per member, `ratio * lambda_max` of that member with the same
logarithmic ratios for all. Pass it to `solve_path!`.
"""
function lambda_grid(solver::BatchFISTASolver;
                     min_ratio=DEFAULT_LASSO_PATH_MIN_RATIO,
                     n_lambdas=DEFAULT_LASSO_PATH_POINTS)
    _validate_grid(min_ratio, n_lambdas)
    largest = _lambda_max(solver)
    ratios = _log_grid(one(eltype(largest)), min_ratio, n_lambdas)
    return [largest .* ratio for ratio in ratios]
end

"""
    solve_path!(solver::BatchFISTASolver, lambdas; kwargs...)
    solve_path!(solver::BatchFISTASolver; min_ratio=1e-4, n_lambdas=30, kwargs...)

Warm-started path of a batch. Each entry of `lambdas` is one number (shared)
or one value per member; without `lambdas`, the grid of `lambda_grid(solver)`
is used. Keywords are those of the single-problem `solve_path!`;
`stop_on_failure` stops when any member fails to converge.
"""
solve_path!(solver::BatchFISTASolver, lambdas; kwargs...) =
    _solve_path!(solver, collect(lambdas); kwargs...)

function solve_path!(solver::BatchFISTASolver;
                     min_ratio=DEFAULT_LASSO_PATH_MIN_RATIO,
                     n_lambdas=DEFAULT_LASSO_PATH_POINTS, kwargs...)
    return _solve_path!(solver, lambda_grid(solver; min_ratio, n_lambdas);
                        kwargs...)
end
