# Step sizes for every solver come from one estimate of the squared spectral
# norm `‖A‖₂²`, selected by a rule:
#   :exact      `opnorm(A)^2` (needs a dense host matrix)
#   :power      power iteration times a safety factor; fast, but an estimate
#               and not a certified upper bound
#   :frobenius  `‖A‖_F²`, always an upper bound, usually a loose one
#   :auto       :exact for small dense host matrices, otherwise :power

"""Largest dense matrix (in elements) for which `:auto` computes the exact norm."""
const EXACT_NORM_MAX_ELEMENTS = 250_000

_frobenius_squared(A) = sum(abs2, A)

# Power estimate of `‖A‖₂²`, already multiplied by `safety`; zero for a zero matrix.
function _power_squared_norm(A, b; iterations=50, safety=1.2)
    iterations isa Integer && iterations > 0 ||
        throw(ArgumentError("power iterations must be positive"))
    safety > 1 || throw(ArgumentError("power safety must exceed 1"))
    T = eltype(b)
    v = similar(b, T, size(A, 2))
    fill!(v, inv(sqrt(T(length(v)))))
    Av = similar(b, T, size(A, 1))
    AtAv = similar(b, T, size(A, 2))
    for _ in 1:iterations
        mul!(Av, A, v)
        mul!(AtAv, adjoint(A), Av)
        magnitude = norm(AtAv)
        if iszero(magnitude)
            iszero(norm(A)) && return zero(T)
            throw(ArgumentError("power start lies in nullspace; pass an explicit step"))
        end
        @. v = AtAv / magnitude
    end
    mul!(Av, A, v)
    return T(safety) * norm(Av)^2
end

_auto_norm_rule(A) =
    A isa StridedMatrix && length(A) <= EXACT_NORM_MAX_ELEMENTS ? :exact : :power

"""
Squared spectral norm of `A` (or its estimate) under `rule`, one of `:auto`,
`:exact`, `:power`, `:frobenius`. `b` supplies the element and array type of
the work vectors.
"""
function _squared_norm(A, b, rule=:auto; power_iterations=50, power_safety=1.2)
    chosen = rule === :auto ? _auto_norm_rule(A) : rule
    if chosen === :exact
        return opnorm(A)^2
    elseif chosen === :power
        return _power_squared_norm(A, b; iterations=power_iterations,
                                   safety=power_safety)
    elseif chosen === :frobenius
        return _frobenius_squared(A)
    end
    throw(ArgumentError("step must be :auto, :exact, :power, :frobenius, or positive"))
end

"""
Gradient step `1/‖A‖₂²` for the element type of `b`. `step` is a rule accepted
by `_squared_norm`, or a positive number that is used as given. A zero matrix
gets step one.
"""
function _gradient_step(A, b, step; power_iterations=50, power_safety=1.2)
    T = eltype(b)
    if step isa Real
        isfinite(step) && step > 0 ||
            throw(ArgumentError("step must be :auto, :exact, :power, :frobenius, or positive"))
        return T(step)
    end
    lipschitz = _squared_norm(A, b, step; power_iterations, power_safety)
    return iszero(lipschitz) ? one(T) : inv(T(lipschitz))
end
