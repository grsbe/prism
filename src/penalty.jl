"""
`L1()`: the default coefficient penalty `λ‖x‖₁`, which produces exact zeros.
Select a penalty with the `penalty` keyword of `LassoProblem` (and for the
sparse block of `BlockLassoRidgeProblem`). `WeightedL1(weights)` gives every
coefficient its own weight. The non-sparse alternative is
`penalty=Huber(delta)`, i.e. `λ∑ρ_δ(xⱼ)`: quadratic (ridge-like) for
`|xⱼ| ≤ delta` and linear with slope `λ*delta` beyond. It does **not**
produce sparsity; zeros arise only from the nonnegativity constraint.
"""
struct L1 end

"""
    WeightedL1(weights)

Individually weighted L1 penalty `λ∑ⱼwⱼ|xⱼ|` (the penalty of the adaptive
LASSO), with one positive, finite weight per coefficient. A larger weight
shrinks its coefficient harder; `WeightedL1(ones(n))` is `L1()`. Select it
with `penalty=WeightedL1(weights)` in `LassoProblem` or for the sparse block
of `BlockLassoRidgeProblem`. The problem keeps its own copy of the weights,
converted to the element type and array type (CPU or device) of `b`.

Optimality is reported per unit weight: the KKT residual is the largest
violation divided by its weight, as for group LASSO, so `kkt_ratio` and
`KKTStop` keep their meaning relative to `λ`.

A weight of zero (an unpenalized coefficient) is not allowed, because the
dual certificate behind the default stopping rule does not exist then. Put
unpenalized columns in the ridge block of a `BlockLassoRidgeProblem` with a
small ridge instead.
"""
struct WeightedL1{W<:AbstractVector}
    weights::W
end

const CoefficientPenalty = Union{L1,Huber,WeightedL1}

# Pass a scalar penalty to broadcast kernels as one value (it is isbits, so
# GPU-safe). `WeightedL1` is never broadcast itself; its weights are.
Base.broadcastable(p::Union{L1,Huber}) = Ref(p)

# Match a penalty to the problem: scalar parameters take the element type of
# `b`, weights are also checked and copied next to `b` (same device).
_adapt_penalty(p::L1, b, n) = p
_adapt_penalty(p::Huber, b, n) = Huber{eltype(b)}(p.delta)
function _adapt_penalty(p::WeightedL1, b, n)
    length(p.weights) == n ||
        throw(DimensionMismatch("WeightedL1 needs one weight per column of A"))
    all(w -> w isa Real && isfinite(w) && w > 0, p.weights) ||
        throw(ArgumentError("WeightedL1 weights must be finite and positive"))
    weights = similar(b, eltype(b), n)
    copyto!(weights, p.weights)
    return WeightedL1(weights)
end
_adapt_penalty(p, b, n) =
    throw(ArgumentError("penalty must be L1(), WeightedL1(weights) or Huber(delta)"))

"""Penalty value per unit λ: `‖x‖₁` or `∑ρ_δ(xⱼ)`."""
_penalty_value(::L1, x) = sum(abs, x)
_penalty_value(p::Huber, x) = _loss_value(p, x)
_penalty_value(p::WeightedL1, x) =
    mapreduce((w, v) -> w * abs(v), +, p.weights, x)

# Largest pull per unit λ; KKT residuals are reported relative to λ times this.
_penalty_slope(::L1) = 1
_penalty_slope(p::Huber) = p.delta
_penalty_slope(::WeightedL1) = 1   # its violations are already per unit weight

"""Write `prox_{threshold*penalty + I_C}(v)` into `x` (elementwise)."""
function _penalty_prox!(::L1, x, v, threshold, constraint)
    if constraint == :nonnegative
        @. x = max(v - threshold, zero(eltype(x)))
    else
        @. x = sign(v) * max(abs(v) - threshold, zero(eltype(x)))
    end
    return x
end

function _penalty_prox!(p::WeightedL1, x, v, threshold, constraint)
    w = p.weights
    if constraint == :nonnegative
        @. x = max(v - threshold * w, zero(eltype(x)))
    else
        @. x = sign(v) * max(abs(v) - threshold * w, zero(eltype(x)))
    end
    return x
end

function _penalty_prox!(p::Huber, x, v, threshold, constraint)
    delta = p.delta
    shrink = 1 + threshold
    # Quadratic region if the result stays within delta, otherwise linear.
    @. x = ifelse(abs(v) <= delta * shrink, v / shrink,
                  v - threshold * delta * sign(v))
    if constraint == :nonnegative  # separable 1D: clipping the prox is exact
        @. x = max(x, zero(eltype(x)))
    end
    return x
end

"""KKT violation of one coefficient `x` with smooth-part gradient `g`."""
function _kkt_violation(::L1, x, g, lambda, nonnegative)
    nonnegative && return ifelse(x > 0, abs(g + lambda), max(-g - lambda, 0))
    return ifelse(x > 0, abs(g + lambda),
                  ifelse(x < 0, abs(g - lambda), max(abs(g) - lambda, 0)))
end

function _kkt_violation(p::Huber, x, g, lambda, nonnegative)
    s = g + lambda * clamp(x, -p.delta, p.delta)  # Huber is differentiable
    return nonnegative ? ifelse(x > 0, abs(s), max(-s, 0)) : abs(s)
end

"""
Write the KKT violation of every coefficient into `out` and return it. For
`WeightedL1` each violation is divided by its weight.
"""
function _kkt_violations!(out, p::Union{L1,Huber}, x, g, lambda, nonnegative)
    out .= _kkt_violation.(p, x, g, lambda, nonnegative)
    return out
end

function _kkt_violations!(out, p::WeightedL1, x, g, lambda, nonnegative)
    w = p.weights
    out .= _kkt_violation.(L1(), x, g, lambda .* w, nonnegative) ./ w
    return out
end

_kkt_violations(p, x, g, lambda, nonnegative) =
    _kkt_violations!(similar(g), p, x, g, lambda, nonnegative)

"""
Smallest penalty at which zero coefficients are optimal, given the
correlations `c = A'ψ(b)` (for a block problem, with the residual of the
ridge-only fit in place of `b`).
"""
_zero_solution_lambda(::L1, c, constraint) =
    constraint == :signed ? maximum(abs, c) : max(zero(eltype(c)), maximum(c))
function _zero_solution_lambda(p::WeightedL1, c, constraint)
    constraint == :signed &&
        return mapreduce((v, w) -> abs(v) / w, max, c, p.weights)
    return max(zero(eltype(c)), mapreduce(/, max, c, p.weights))
end

# Fail early, before any solve, for a penalty without such a lambda.
_require_zero_solution_lambda(::Union{L1,WeightedL1}) = nothing
_require_zero_solution_lambda(::Huber) =
    throw(ArgumentError("lambda_grid needs the L1 or WeightedL1 penalty; the Huber penalty has no zero-solution lambda_max, so pass lambdas explicitly"))

# L1 weight of every coefficient at penalty `lambda`, as a plain CPU vector.
_l1_weights(::L1, lambda, n) = fill(Float64(lambda), n)
_l1_weights(p::WeightedL1, lambda, n) = Float64(lambda) .* Vector{Float64}(p.weights)

"""
Dual feasibility scale and conjugate term for the coefficient penalty, given
`g = A'u` at an unscaled dual point `u`. The gap adds `term / scale^2`.
L1: `‖g‖∞ ≤ λ` (or `-g ≤ λ`), conjugate zero. Huber: the conjugate of
`λρ_δ` at `w = -g` is `w²/(2λ)` for `|w| ≤ λδ` (only `w₊` for `x ≥ 0`).
"""
function _penalty_dual(::L1, g, lambda, constraint)
    bound = constraint == :signed ? maximum(abs, g) :
            max(zero(lambda), -minimum(g))
    return max(one(float(lambda)), bound / lambda), zero(float(lambda))
end

# The dual constraint is `|gⱼ| ≤ λwⱼ` (or `-gⱼ ≤ λwⱼ`), conjugate zero.
function _penalty_dual(p::WeightedL1, g, lambda, constraint)
    bound = constraint == :signed ?
            mapreduce((v, w) -> abs(v) / w, max, g, p.weights) :
            max(zero(eltype(g)), mapreduce((v, w) -> -v / w, max, g, p.weights))
    return max(one(float(lambda)), bound / lambda), zero(float(lambda))
end

# `∑ min(gⱼ, 0)²` as one reduction, without a temporary array.
_negative_part_energy(g) = sum(v -> abs2(min(v, zero(v))), g)

function _penalty_dual(p::Huber, g, lambda, constraint)
    if constraint == :signed
        bound, energy = maximum(abs, g), sum(abs2, g)
    else
        bound = max(zero(lambda), -minimum(g))
        energy = _negative_part_energy(g)
    end
    scale = max(one(float(lambda)), bound / (lambda * p.delta))
    return scale, energy / (2 * lambda)
end
