# Log of the standard normal cumulative distribution function, accurate in
# both tails (logerfc comes from SpecialFunctions).
_log_normal_cdf(t) = logerfc(-t / sqrt(2)) - log(2)

# One draw from Normal(mu, sigma^2) restricted to x >= 0.
function _rand_truncated_normal(rng, mu, sigma)
    alpha = -mu / sigma                  # lower bound in standard units
    if alpha <= 0                        # at least half the mass is allowed
        while true
            z = randn(rng)
            z >= alpha && return mu + sigma * z
        end
    else                                 # tail: shifted-exponential rejection
        a = (alpha + sqrt(alpha^2 + 4)) / 2
        while true
            z = alpha + randexp(rng) / a
            log(rand(rng)) <= -(z - a)^2 / 2 && return max(mu + sigma * z, 0.0)
        end
    end
end

# One draw from the density proportional to
#     exp(-(x - center)^2 / (2 sigma^2) - shift * |x| / sigma^2)
# on the whole real line. It is a normal centred at `center - shift` cut to
# x >= 0, glued to a normal centred at `center + shift` cut to x <= 0.
function _rand_two_sided_normal(rng, center, shift, sigma)
    log_positive = -center * shift / sigma^2 +
                   _log_normal_cdf((center - shift) / sigma)
    log_negative = center * shift / sigma^2 +
                   _log_normal_cdf(-(center + shift) / sigma)
    if rand(rng) < 1 / (1 + exp(log_negative - log_positive))
        return _rand_truncated_normal(rng, center - shift, sigma)
    else
        return -_rand_truncated_normal(rng, -(center + shift), sigma)
    end
end

# The model one chain samples from, with a penalty per coefficient:
#     p(x | b) ∝ exp(-(½‖Ax - b‖² + Σᵢ l1ᵢ|xᵢ| + ½ Σᵢ ridgeᵢ xᵢ²) / noise_variance)
# with xᵢ ≥ 0 where `signed[i]` is false. Plain LASSO has `l1 = λ` and
# `ridge = 0` everywhere; the block model has `[A B]` as its design, `λ` on the
# sparse columns and the ridge penalty on the others.
struct _GibbsWork{M<:AbstractMatrix{Float64}}
    A::M                                 # Matrix{Float64} or SparseMatrixCSC
    b::Vector{Float64}
    l1::Vector{Float64}
    ridge::Vector{Float64}
    noise_variance::Float64
    signed::Vector{Bool}                 # false means x >= 0
    column_squares::Vector{Float64}      # squared 2-norm of every column of A
    gram_form::Bool                      # true for a dense A with m > n
    K::Matrix{Float64}                   # A'A in Gram form, 0x0 otherwise
end

function _GibbsWork(A, b, l1::AbstractVector, ridge::AbstractVector,
                    noise_variance, signed::AbstractVector)
    gram_form = A isa Matrix && size(A, 1) > size(A, 2)
    return _GibbsWork(A, b, Vector{Float64}(l1), Vector{Float64}(ridge),
                      Float64(noise_variance), Vector{Bool}(signed),
                      vec(sum(abs2, A; dims=1)), gram_form,
                      gram_form ? A' * A : zeros(0, 0))
end

# Plain LASSO: one penalty and one constraint for every coefficient.
function _GibbsWork(A, b, lambda::Real, noise_variance, signed::Bool)
    n = size(A, 2)
    return _GibbsWork(A, b, fill(Float64(lambda), n), zeros(n),
                      noise_variance, fill(signed, n))
end

# dot(A[:, i], r) and r .-= change .* A[:, i], for dense and sparse columns.
_column_dot(A::Matrix, i, r) = dot(view(A, :, i), r)
function _column_dot(A::SparseMatrixCSC, i, r)
    rows, values = rowvals(A), nonzeros(A)
    total = 0.0
    @inbounds for k in nzrange(A, i)
        total += values[k] * r[rows[k]]
    end
    return total
end

_column_subtract!(r, change, A::Matrix, i) = (@views r .-= change .* A[:, i]; r)
function _column_subtract!(r, change, A::SparseMatrixCSC, i)
    rows, values = rowvals(A), nonzeros(A)
    @inbounds for k in nzrange(A, i)
        r[rows[k]] -= change * values[k]
    end
    return r
end

# Residual form keeps r = b - A*x (length m); Gram form keeps A'(b - A*x)
# (length n). Either lets one coordinate update cost one column operation.
_gibbs_state(p::_GibbsWork, x) =
    p.gram_form ? p.A' * (p.b - p.A * x) : p.b - p.A * x

# One systematic Gibbs sweep over all coefficients; updates x and state.
function _gibbs_sweep!(rng, p::_GibbsWork, x, state)
    for i in eachindex(x)
        d = p.column_squares[i]
        curvature = d + p.ridge[i]
        if curvature == 0                # zero column: only the L1 prior acts
            magnitude = randexp(rng) * p.noise_variance / p.l1[i]
            x[i] = p.signed[i] && rand(rng, Bool) ? -magnitude : magnitude
            continue
        end
        correlation = d == 0 ? 0.0 :
                      p.gram_form ? state[i] : _column_dot(p.A, i, state)
        center = x[i] * (d / curvature) + correlation / curvature
        sigma = sqrt(p.noise_variance / curvature)
        shift = p.l1[i] / curvature
        new = if !p.signed[i]
            _rand_truncated_normal(rng, center - shift, sigma)
        elseif shift == 0                # no L1 term: a plain normal
            center + sigma * randn(rng)
        else
            _rand_two_sided_normal(rng, center, shift, sigma)
        end
        change = new - x[i]
        if change != 0
            if d != 0
                if p.gram_form
                    @views state .-= change .* p.K[:, i]
                else
                    _column_subtract!(state, change, p.A, i)
                end
            end
            x[i] = new
        end
    end
    return x
end

# Width of the random offset between the chains' starting points: a tenth of
# each coefficient's prior scale.
_gibbs_start_scale(p::_GibbsWork, i) =
    p.l1[i] > 0 ? 0.1 * p.noise_variance / p.l1[i] :
    0.1 * sqrt(p.noise_variance / p.ridge[i])

# One chain: returns an n × draws matrix of stored coefficient vectors.
function _gibbs_chain(rng, p::_GibbsWork, start; warmup, draws, thin)
    n = length(start)
    scale = [_gibbs_start_scale(p, i) for i in 1:n]
    x = if all(p.signed)
        start .+ scale .* randn(rng, n)
    elseif !any(p.signed)
        max.(start, 0.0) .+ scale .* randexp(rng, n)
    else
        [p.signed[i] ? start[i] + scale[i] * randn(rng) :
         max(start[i], 0.0) + scale[i] * randexp(rng) for i in 1:n]
    end
    state = _gibbs_state(p, x)
    stored = zeros(n, draws)
    for it in 1:(warmup + draws * thin)
        if it % 100 == 0                 # remove accumulated rounding
            state = _gibbs_state(p, x)
        end
        _gibbs_sweep!(rng, p, x, state)
        if it > warmup && (it - warmup) % thin == 0
            stored[:, (it - warmup) ÷ thin] = x
        end
    end
    return stored
end

# Split R-hat of one scalar quantity; `x` is a draws × chains matrix.
function _split_rhat(x::AbstractMatrix)
    half = size(x, 1) ÷ 2
    half >= 2 || return NaN
    parts = hcat(x[1:half, :], x[half+1:2half, :])
    within = mean(var(parts; dims=1))
    between = var(vec(mean(parts; dims=1)))
    within > 0 || return NaN
    return sqrt(((half - 1) / half * within + between) / within)
end

# Effective sample size of one scalar quantity (Geyer's initial positive
# sequence on the chain-averaged autocorrelation); `x` is draws × chains.
function _effective_sample_size(x::AbstractMatrix)
    N, M = size(x)
    N >= 4 || return NaN
    centered = x .- mean(x; dims=1)
    within = mean(var(x; dims=1))
    between = M > 1 ? var(vec(mean(x; dims=1))) : zero(within)
    total = (N - 1) / N * within + between
    total > 0 || return NaN
    rho(t) = 1 - (within - mean(sum(view(centered, 1:N-t, j) .*
                                    view(centered, t+1:N, j)) / N
                                for j in 1:M)) / total
    tau = -1.0
    t = 0
    while t + 1 < N
        pair = rho(t) + rho(t + 1)
        pair > 0 || break
        tau += 2 * pair
        t += 2
    end
    return N * M / max(tau, 1 / log10(N * M))
end

"""
    Gibbs(; warmup=1_000, draws=2_000, chains=4, thin=5)

Coordinate Gibbs sampler for [`sample_posterior`](@ref). Each chain runs
`warmup + draws*thin` sweeps over all coefficients and stores every `thin`-th
sweep after warm-up, so `draws` is the number of stored draws per chain. There
is no step size and nothing to tune; if the reported effective sample sizes
are too small, increase `thin` or `draws`.
"""
struct Gibbs
    warmup::Int
    draws::Int
    chains::Int
    thin::Int
end

function Gibbs(; warmup=1_000, draws=2_000, chains=4, thin=5)
    all(v -> v isa Integer, (warmup, draws, chains, thin)) ||
        throw(ArgumentError("warmup, draws, chains and thin must be integers"))
    warmup >= 0 || throw(ArgumentError("warmup must be nonnegative"))
    draws >= 4 || throw(ArgumentError("draws must be at least 4"))
    chains >= 1 || throw(ArgumentError("chains must be at least 1"))
    thin >= 1 || throw(ArgumentError("thin must be at least 1"))
    return Gibbs(Int(warmup), Int(draws), Int(chains), Int(thin))
end

"""
Posterior draws returned by [`sample_posterior`](@ref).

- `x`: `n × draws × chains` array of coefficient draws.
- `lambda`, `noise_variance`, `constraint`: what the draws are conditional on.
- `rhat`: split R-hat per coefficient; values near 1 mean the chains agree.
- `ess`: effective sample size per coefficient, out of `draws*chains`.

Summarize with [`posterior_mean`](@ref), [`posterior_std`](@ref),
[`posterior_quantile`](@ref) and [`credible_interval`](@ref).
"""
struct PosteriorSamples
    x::Array{Float64,3}
    lambda::Float64
    noise_variance::Float64
    constraint::Symbol
    rhat::Vector{Float64}
    ess::Vector{Float64}
end

function Base.show(io::IO, s::PosteriorSamples)
    n, draws, chains = size(s.x)
    rhat = filter(isfinite, s.rhat)
    ess = filter(isfinite, s.ess)
    print(io, "PosteriorSamples(", n, " coefficients, ", draws, " draws × ",
          chains, " chains, ", s.constraint, ", lambda=", s.lambda,
          ", noise_variance=", s.noise_variance,
          ", max rhat=", isempty(rhat) ? NaN : round(maximum(rhat); digits=3),
          ", min ess=", isempty(ess) ? NaN : round(minimum(ess); digits=1),
          ")")
end

Base.show(io::IO, ::MIME"text/plain", s::PosteriorSamples) = show(io, s)

"""
    sample_posterior(problem::LassoProblem, [Gibbs()], lambda;
                     noise_variance=1.0, x0=nothing, rng=Random.default_rng())
    sample_posterior(problem::LassoProblem, [Gibbs()], result::SolveResult; ...)

Draw coefficient vectors from the posterior

    p(x | b) ∝ exp(-(0.5‖Ax - b‖² + λ‖x‖₁) / noise_variance)

(with `λ∑ⱼwⱼ|xⱼ|` in place of `λ‖x‖₁` for the `WeightedL1` penalty)

restricted to `x ≥ 0` when `problem.constraint == :nonnegative`. Its most
probable point is the LASSO solution at the same `lambda` and constraint, so
the draws describe the uncertainty around one point of a LASSO path. Passing a
`SolveResult` uses its `lambda` and starts the chains at its solution.

`noise_variance` is the variance of the noise in each entry of `b`, in the
units of `b` as passed in; the default `1` is correct for whitened data. The
draws are conditional on `lambda` and `noise_variance`: uncertainty about
either is not included. Posterior draws are never exactly zero.

Supported: least-squares loss, L1 or weighted L1 penalty, `lambda > 0`, and a
`Matrix{Float64}` or `SparseMatrixCSC{Float64}` on the CPU. A seeded `rng`
makes the result reproducible. A warning is issued when the chains have not
mixed (`rhat > 1.05` or `ess < 100` for some coefficient).
"""
function sample_posterior(problem::LassoProblem, method::Gibbs, lambda::Real;
                          noise_variance=1.0, x0=nothing,
                          rng=Random.default_rng())
    problem.loss isa LeastSquares ||
        throw(ArgumentError("sample_posterior supports only the least-squares loss"))
    problem.penalty isa Union{L1,WeightedL1} ||
        throw(ArgumentError("sample_posterior supports only the L1 and WeightedL1 penalties"))
    A, b = problem.A, problem.b
    (A isa Matrix{Float64} || A isa SparseMatrixCSC{Float64}) &&
        b isa Vector{Float64} ||
        throw(ArgumentError("sample_posterior needs a Matrix{Float64} or " *
                            "SparseMatrixCSC{Float64} and a Vector{Float64} " *
                            "on the CPU"))
    isfinite(lambda) && lambda > 0 ||
        throw(ArgumentError("lambda must be finite and positive; the " *
                            "posterior is not defined without the penalty"))
    noise_variance isa Real && isfinite(noise_variance) && noise_variance > 0 ||
        throw(ArgumentError("noise_variance must be finite and positive"))
    n = size(A, 2)
    if !isnothing(x0)
        length(x0) == n ||
            throw(DimensionMismatch("x0 must have one entry per column of A"))
        all(isfinite, x0) || throw(ArgumentError("x0 must be finite"))
    end

    work = _GibbsWork(A, b, _l1_weights(problem.penalty, lambda, n), zeros(n),
                      noise_variance,
                      fill(problem.constraint == :signed, n))
    start = isnothing(x0) ? zeros(n) : Vector{Float64}(x0)
    x = _gibbs_chains(rng, work, start, method)
    rhat, ess = _gibbs_diagnostics(x)
    return PosteriorSamples(x, Float64(lambda), Float64(noise_variance),
                            problem.constraint, rhat, ess)
end

# Run all chains from `start`; returns an n × draws × chains array.
function _gibbs_chains(rng, work::_GibbsWork, start, method::Gibbs)
    seeds = rand(rng, UInt64, method.chains)
    x = zeros(length(start), method.draws, method.chains)
    for k in 1:method.chains
        x[:, :, k] = _gibbs_chain(Xoshiro(seeds[k]), work, start;
                                  warmup=method.warmup, draws=method.draws,
                                  thin=method.thin)
    end
    return x
end

# Split R-hat and effective sample size per coefficient, with the mixing warning.
function _gibbs_diagnostics(x)
    n = size(x, 1)
    rhat = [_split_rhat(view(x, i, :, :)) for i in 1:n]
    ess = [_effective_sample_size(view(x, i, :, :)) for i in 1:n]
    finite_rhat = filter(isfinite, rhat)
    finite_ess = filter(isfinite, ess)
    if !isempty(finite_rhat) && !isempty(finite_ess)
        max_rhat, min_ess = maximum(finite_rhat), minimum(finite_ess)
        if max_rhat > 1.05 || min_ess < 100
            @warn "Posterior chains have not mixed; increase warmup, draws or thin" max_rhat min_ess
        end
    end
    return rhat, ess
end

function _validate_noise_variance(noise_variance)
    noise_variance isa Real && isfinite(noise_variance) && noise_variance > 0 ||
        throw(ArgumentError("noise_variance must be finite and positive"))
    return Float64(noise_variance)
end

function _validated_start(start, n, name)
    isnothing(start) && return zeros(n)
    length(start) == n ||
        throw(DimensionMismatch("$name has the wrong length"))
    all(isfinite, start) || throw(ArgumentError("$name must be finite"))
    return Vector{Float64}(start)
end

sample_posterior(problem::LassoProblem, method::Gibbs, result::SolveResult;
                 kwargs...) =
    sample_posterior(problem, method, result.lambda; x0=result.x, kwargs...)

sample_posterior(problem::LassoProblem, lambda_or_result; kwargs...) =
    sample_posterior(problem, Gibbs(), lambda_or_result; kwargs...)

"""
Posterior draws of a sparse-plus-ridge block model, returned by
[`sample_posterior`](@ref) for a `BlockLassoRidgeProblem`.

- `x`, `z`: `n × draws × chains` arrays of sparse-block and ridge-block draws.
- `lambda`, `ridge`, `noise_variance`, `x_constraint`, `z_constraint`: what
  the draws are conditional on.
- `rhat`, `ess`: split R-hat and effective sample size per coefficient, each
  as `(x=..., z=...)`.

The summary functions return `(x=..., z=...)` for these samples.
"""
struct BlockPosteriorSamples
    x::Array{Float64,3}
    z::Array{Float64,3}
    lambda::Float64
    ridge::Float64
    noise_variance::Float64
    x_constraint::Symbol
    z_constraint::Symbol
    rhat::@NamedTuple{x::Vector{Float64},z::Vector{Float64}}
    ess::@NamedTuple{x::Vector{Float64},z::Vector{Float64}}
end

function Base.show(io::IO, s::BlockPosteriorSamples)
    nx, draws, chains = size(s.x)
    rhat = filter(isfinite, vcat(s.rhat.x, s.rhat.z))
    ess = filter(isfinite, vcat(s.ess.x, s.ess.z))
    print(io, "BlockPosteriorSamples(", nx, " sparse + ", size(s.z, 1),
          " ridge coefficients, ", draws, " draws × ", chains, " chains, ",
          s.x_constraint, "/", s.z_constraint, ", lambda=", s.lambda,
          ", ridge=", s.ridge, ", noise_variance=", s.noise_variance,
          ", max rhat=", isempty(rhat) ? NaN : round(maximum(rhat); digits=3),
          ", min ess=", isempty(ess) ? NaN : round(minimum(ess); digits=1),
          ")")
end

Base.show(io::IO, ::MIME"text/plain", s::BlockPosteriorSamples) = show(io, s)

"""
    sample_posterior(problem::BlockLassoRidgeProblem, [Gibbs()], lambda, ridge;
                     noise_variance=1.0, x0=nothing, z0=nothing, rng=...)
    sample_posterior(problem::BlockLassoRidgeProblem, [Gibbs()], result; ...)

Draw from the posterior of the sparse-plus-ridge block model

    p(x, z | b) ∝ exp(-(0.5‖Ax + Bz - b‖² + λ‖x‖₁ + 0.5γ‖z‖²) / noise_variance)

with each block restricted to nonnegative values where the problem says so.
Its most probable point is the block solution at the same `lambda` and
`ridge`. The ridge block has a normal prior with variance
`noise_variance / ridge`, so `ridge` must be positive. Passing the
`SolveResult` of a block solve uses its penalties and starts the chains at
its solution. Returns [`BlockPosteriorSamples`](@ref).

Supported: least-squares loss, L1 or weighted L1 penalty on the sparse block,
`lambda > 0`,
`ridge > 0`, and `Matrix{Float64}` or `SparseMatrixCSC{Float64}` designs on
the CPU. Everything else is as for a `LassoProblem`.
"""
function sample_posterior(problem::BlockLassoRidgeProblem, method::Gibbs,
                          lambda::Real, ridge::Real; noise_variance=1.0,
                          x0=nothing, z0=nothing, rng=Random.default_rng())
    problem.loss isa LeastSquares ||
        throw(ArgumentError("sample_posterior supports only the least-squares loss"))
    problem.penalty isa Union{L1,WeightedL1} ||
        throw(ArgumentError("sample_posterior supports only the L1 and WeightedL1 penalties"))
    A, B, b = problem.A, problem.B, problem.b
    supported(M) = M isa Matrix{Float64} || M isa SparseMatrixCSC{Float64}
    supported(A) && supported(B) && b isa Vector{Float64} ||
        throw(ArgumentError("sample_posterior needs Matrix{Float64} or " *
                            "SparseMatrixCSC{Float64} designs and a " *
                            "Vector{Float64} on the CPU"))
    isfinite(lambda) && lambda > 0 ||
        throw(ArgumentError("lambda must be finite and positive; the " *
                            "posterior is not defined without the penalty"))
    isfinite(ridge) && ridge > 0 ||
        throw(ArgumentError("ridge must be finite and positive; without it " *
                            "the ridge block has no proper prior"))
    variance = _validate_noise_variance(noise_variance)
    nx, nz = size(A, 2), size(B, 2)
    start = vcat(_validated_start(x0, nx, "x0"), _validated_start(z0, nz, "z0"))
    design = A isa Matrix && B isa Matrix ? hcat(A, B) :
             hcat(sparse(A), sparse(B))
    work = _GibbsWork(design, b,
                      vcat(_l1_weights(problem.penalty, lambda, nx), zeros(nz)),
                      vcat(zeros(nx), fill(Float64(ridge), nz)), variance,
                      vcat(fill(problem.x_constraint == :signed, nx),
                           fill(problem.z_constraint == :signed, nz)))
    draws = _gibbs_chains(rng, work, start, method)
    rhat, ess = _gibbs_diagnostics(draws)
    return BlockPosteriorSamples(draws[1:nx, :, :], draws[nx+1:end, :, :],
                                 Float64(lambda), Float64(ridge), variance,
                                 problem.x_constraint, problem.z_constraint,
                                 (x=rhat[1:nx], z=rhat[nx+1:end]),
                                 (x=ess[1:nx], z=ess[nx+1:end]))
end

sample_posterior(problem::BlockLassoRidgeProblem, method::Gibbs,
                 result::SolveResult; kwargs...) =
    sample_posterior(problem, method, result.lambda, result.ridge;
                     x0=result.x, z0=result.z, kwargs...)

sample_posterior(problem::BlockLassoRidgeProblem, lambda::Real, ridge::Real;
                 kwargs...) =
    sample_posterior(problem, Gibbs(), lambda, ridge; kwargs...)

sample_posterior(problem::BlockLassoRidgeProblem, result::SolveResult;
                 kwargs...) =
    sample_posterior(problem, Gibbs(), result; kwargs...)

const _AnyPosteriorSamples = Union{PosteriorSamples,BlockPosteriorSamples}

# Apply a per-coefficient summary of an `n × draws × chains` array to the
# draws of a LASSO posterior, or to both blocks of a block posterior.
_summarize(f, s::PosteriorSamples) = f(s.x)
_summarize(f, s::BlockPosteriorSamples) = (x=f(s.x), z=f(s.z))

"""Posterior mean of every coefficient, pooled over all chains."""
posterior_mean(s::_AnyPosteriorSamples) =
    _summarize(draws -> vec(mean(draws; dims=(2, 3))), s)

"""Posterior standard deviation of every coefficient, pooled over all chains."""
posterior_std(s::_AnyPosteriorSamples) =
    _summarize(draws -> vec(std(draws; dims=(2, 3))), s)

"""
    posterior_quantile(samples, p)

The `p`-quantile (`0 ≤ p ≤ 1`) of every coefficient, pooled over all chains.
"""
function posterior_quantile(s::_AnyPosteriorSamples, p::Real)
    0 <= p <= 1 || throw(ArgumentError("p must be between 0 and 1"))
    return _summarize(draws -> [quantile(vec(view(draws, i, :, :)), p)
                                for i in axes(draws, 1)], s)
end

"""
    credible_interval(samples; level=0.9)

Central credible interval of every coefficient as `(lower=..., upper=...)`:
the `(1 - level)/2` and `(1 + level)/2` posterior quantiles.
"""
function credible_interval(s::_AnyPosteriorSamples; level=0.9)
    0 < level < 1 || throw(ArgumentError("level must be between 0 and 1"))
    return (lower=posterior_quantile(s, (1 - level) / 2),
            upper=posterior_quantile(s, (1 + level) / 2))
end
