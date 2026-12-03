# Prism.jl

Sparse and smooth reconstruction for linear inverse problems in Julia.
Given observations $b$ and a forward operator $A$, Prism estimates sparse
coefficients $x$ with optional nonnegativity and spatial regularization.
The core choices are explicit: **problem**, **solver**, **stopping rule**,
and **regularization path**.

Prism is a new package under development, not a drop-in replacement for
SparseReconstructionToolkit (SRT). The SRT-style entry points
(`lasso_fista`, `LassoFISTASolver`, ...) were removed in version 0.2; SRT
itself remains unchanged as the snapshot of that interface.

## Install

Prism requires Julia 1.11 or newer. It is not registered yet; install it
from GitHub, preferably pinned to a release tag so that results do not change
with later commits:

```julia
using Pkg
Pkg.add(url="https://github.com/grsbe/prism.git", rev="v0.2.2")
using Prism
```

In the Julia package REPL, the equivalent is
`pkg> add https://github.com/grsbe/prism.git`. To work on the source
instead, use `Pkg.develop(path="/home/tobias-grasberger/prism")` in your
project environment. From the checkout itself, run
`julia --project=. -e 'using Pkg; Pkg.instantiate(); using Prism'`
to verify it loads.

CPU solvers need no optional packages. The regular dependencies are
`SpecialFunctions` (posterior sampling) and `CommonSolve` (the shared
`init`/`solve`/`solve!` names); an environment that already uses a local
checkout through `Pkg.develop` must run `Pkg.resolve()` once to pick up a
new one. For GPU FISTA, add `CUDA` to the
*calling project's* environment (`Pkg.add("CUDA")`), then check
`CUDA.functional()` before moving the matrix and observations to the GPU.
The optional Gurobi backend requires `JuMP`, `Gurobi`, and a working Gurobi
license in that environment.

## What is provided

| Reconstruction problem | Solver | Current support |
| --- | --- | --- |
| Signed or nonnegative penalized LASSO | FISTA, ADMM; optional Gurobi QP | FISTA: dense/sparse CPU and dense/CSR CUDA; ADMM: dense CPU |
| Disjoint group LASSO, signed or nonnegative | FISTA | Dense/sparse CPU and dense/CSR CUDA |
| Sparse block plus smooth ridge block; independent nonnegativity on each block | FISTA | Dense/sparse CPU, GPU dense/CSR |
| Posterior samples for LASSO or the block model at fixed penalties | Gibbs | Dense/sparse CPU, Float64 |
| *Experimental:* signed or nonnegative least squares in an L1 ball | FISTA, ADMM | Dense CPU |
| *Experimental:* L1 plus squared graph-Laplacian smoothing | FISTA | Dense CPU |
| *Experimental:* L1 plus 2D isotropic or anisotropic total variation | PDHG | Dense CPU |

The three **experimental** families (`ConstrainedLassoProblem`,
`LaplacianLassoProblem`, `TVProblem`) are CPU dense and least squares only,
their optimality checks allocate, and they have no path grid,
cross-validation or sampler. They are tested, but their interface may change
or be removed in a minor release.

For group sparsity, provide a partition of coefficient indices; every column
must belong to exactly one nonempty group. For example:

```julia
problem = GroupLassoProblem(A, b, [[1, 2], [3]];
                            constraint=:nonnegative)
result = solve(problem, FISTA(), 0.2)
```

The default group weight is `sqrt(length(group))`; pass `weights` to override
it. This selects whole groups, not individual coefficients within a selected
group. Groups need not be contiguous. Overlapping groups are not supported.
A group path uses the same `lambda_grid`, `solve_path!` and `cross_validate`
workflow as LASSO.

The central problem is

$$
\min_{x\in C}\ \frac12\|Ax-b\|_2^2+\lambda\|x\|_1,
$$

where $C$ is the full space or the nonnegative orthant. The other problem
types replace or augment the regularizer; they do not hide all choices behind
a single constructor. For a block problem, use `BlockLassoRidgeProblem(A, B, b;
x_constraint=:nonnegative, z_constraint=:signed)` (or reverse the two)
to control the L1 and L2 blocks independently. The `constraint` keyword
still sets both blocks together. The ridge penalty is an argument next to
the problem, and everything available for LASSO is available at a fixed
ridge:

```julia
problem = BlockLassoRidgeProblem(A, B, b; x_constraint=:nonnegative,
                                 z_constraint=:signed)
solver = init(problem, FISTA(), ridge)
lambdas = lambda_grid(solver; n_lambdas=40)   # λmax depends on the ridge
path = solve_path!(solver, lambdas)            # each result has .x and .z
cv = cross_validate(problem, FISTA(), ridge; fold_ids)
samples = sample_posterior(problem, path[12])  # (x=..., z=...) summaries
```

For a block problem the smallest penalty with an empty sparse block is not
`maximum(A'b)`: the ridge block first absorbs what it can. `lambda_grid`
therefore solves the ridge-only fit once (to the method's stopping
tolerance) and leaves it in the solver as the warm start of the path.

### Robust data fit: Huber loss

`LassoProblem`, `GroupLassoProblem`, and `BlockLassoRidgeProblem` accept
`loss=Huber(delta)` in place of the default `loss=LeastSquares()`. It
replaces $\frac12\|r\|^2$ by $\sum_i\rho_\delta(r_i)$, quadratic for
$|r_i|\le\delta$ and linear beyond, so a few gross outliers in $b$ have
bounded influence:

```julia
problem = LassoProblem(A, b; constraint=:nonnegative, loss=Huber(1.345))
result = solve(problem, FISTA(), 0.2)
```

`delta` is in residual units, so weight (whiten) the observations first.
The Huber loss is supported by FISTA on CPU and GPU (dense and CSR),
including dual-gap stopping and `lambda_grid`. ADMM and the Gurobi backend
reject it. Cross-validation keeps its RMSE default score; pass a robust
`score` if outliers are present in held-out rows.

### Individually weighted L1 penalty

`LassoProblem` and the sparse block of `BlockLassoRidgeProblem` accept
`penalty=WeightedL1(weights)`, i.e. $\lambda\sum_j w_j|x_j|$ with one
positive weight per coefficient (the adaptive-LASSO penalty). A larger
weight shrinks its coefficient harder:

```julia
problem = LassoProblem(A, b; constraint=:nonnegative,
                       penalty=WeightedL1(weights))
path = solve_path(problem, FISTA())
```

Everything available for `L1()` works: FISTA on CPU and GPU, ADMM,
dual-gap stopping, `lambda_grid`, paths, `cross_validate` and
`sample_posterior`, with either loss. The weights may be a CPU vector; the
problem copies them to the device and element type of `b`. $\lambda_{\max}$
divides each correlation by its weight, and the KKT residual is reported per
unit weight, so `kkt_ratio` keeps its meaning relative to $\lambda$. Weights
must be positive: a zero weight (an unpenalized coefficient) has no dual
certificate; put such columns in the ridge block of a block problem. The
Gurobi backend does not support weights.

### Batched solves: many refits of one design

Stability selection, cross-validation and the bootstrap solve the same
design many times with small changes. `BatchedProblem` describes all those
variants at once, and FISTA solves them in one run: the coefficients are an
`n × B` matrix, so each iteration is a matrix–matrix product instead of `B`
matrix–vector products.

```julia
base = BlockLassoRidgeProblem(A, B, b; constraint=:nonnegative)
batch = BatchedProblem(base; penalty_weights=W,   # n × members
                             row_weights=mask)    # m × members, 0/1 or weights
result = solve(batch, FISTA(), lambda, ridge)     # lambda, ridge: one number
                                                  # or one value per member
result.x                 # n × members
result.converged         # one entry per member, as are iterations,
                         # stop_reason, kkt_ratio, objective
result[3]                # member 3 as an ordinary SolveResult
```

What differs between members is a matrix with one column per member; a
vector is shared by all:

| Argument | Meaning | Typical use |
| --- | --- | --- |
| `b` | observations | synthetic data, noise realizations |
| `penalty_weights` | L1 weights as in `WeightedL1` | randomized LASSO |
| `row_weights` | weight of each observation in the loss | 0/1 for subsamples and folds, counts for the bootstrap |
| `lambda`, ridge | penalties | a grid solved at once |

Each member stops by its own test (`DualGapStop` or `KKTStop`) and then
costs nothing more, so a member's solution is the one a single solve of that
member returns, to the stopping tolerance. `init(batch, FISTA(), ridge)`
gives a reusable workspace for `solve!`, `lambda_grid` and `solve_path!`
(warm-started, one grid per member), and
`cross_validate(problem, FISTA(), ridge; fold_ids, batched=true)` fits all
folds at once. Works on CPU and GPU, dense and CSR, with either loss; the
Huber penalty and ADMM are not supported. For timings and the choice of
`Float32` on the GPU see [performance](docs/performance.md).

### Huber penalty

`LassoProblem` and the sparse block of `BlockLassoRidgeProblem` also accept
`penalty=Huber(delta)` in place of the default `penalty=L1()`, i.e.
$\lambda\sum_j\rho_\delta(x_j)$: ridge-like for $|x_j|\le\delta$ and linear
(slope $\lambda\delta$) beyond. It is a dense, heavy-tailed prior and does
**not** produce sparsity; exact zeros come only from nonnegativity. There is
no zero-solution $\lambda_{\max}$, so `lambda_grid` and the automatic
`solve_path!(solver)` throw; pass explicit lambdas. It combines with either
loss, runs with FISTA on CPU and GPU, and uses dual-gap stopping. ADMM and
Gurobi reject it. `kkt_ratio` is reported relative to $\lambda\delta$.
`cross_validate` also rejects it, because its lambda ratios are relative to
`lambda_max`.

```julia
problem = LassoProblem(A, b; constraint=:nonnegative, penalty=Huber(0.5))
results = solve_path!(init(problem, FISTA()), [10.0, 3.0, 1.0])
```

A LASSO solver can be reused across a descending
$\lambda$ path with warm starts. Results own their coefficient arrays and
report numerical diagnostics rather than only a vector.

Prism does **not** select a scientifically appropriate $\lambda$, estimate
transport/model error, build footprints, or turn coefficient positivity into
physical field positivity. Form the design, subtract backgrounds or priors,
and apply measurement weighting before creating a problem.

## Start here

```julia
using Prism, LinearAlgebra

A = Matrix{Float64}(I, 3, 3)
b = [2.0, -1.0, 0.5]
problem = LassoProblem(A, b; constraint=:nonnegative)
method = FISTA(step=:auto)  # iterate-change gate, then dual-gap certificate
result = solve(problem, method, 0.2)

@show result.x result.converged result.kkt_ratio

# Reuse workspaces and warm-start a descending path.
solver = init(problem, method)
results = solve_path!(solver)  # 30 log-spaced λ, from λmax to 1e-4 λmax
# Or inspect/customize the grid; explicit paths still work:
lambdas = lambda_grid(problem; min_ratio=1e-2, n_lambdas=50)
results = solve_path!(solver, lambdas)
```

`init`, `solve` and `solve!` are the functions of
[CommonSolve.jl](https://github.com/SciML/CommonSolve.jl), so Prism can be
loaded next to other packages that use those names. Every solver returns the
same `SolveResult`; what is specific to a problem family (`lambda`,
`kkt_ratio`, the ridge block `z`, ...) is read like a field, and
`propertynames(result)` lists it.

The automatic LASSO path computes its full grid by default; a flat RMSE
does not stop it or imply stable coefficients. Choose a λ using a separate
criterion (for example, an uncertainty-based discrepancy), not simply the
last path point. The `1e-4` endpoint is a coverage default, not a
scientific optimum.

`result.converged` means the selected **numerical** stop passed. It does
not validate $A$, $b$, the background, uncertainty model, or choice of
$\lambda$. The default `DualGapStop(tol=1e-4)` first checks whether the largest
coefficient update is at most `tol` times the largest coefficient; only
then does it check a returned-point primal-dual gap against
`tol * norm(b)^2`. The latter matches scikit-learn's normalization for
Prism's unnormalized objective. `KKTStop` and the older
`GradientMappingStop` remain explicit alternatives. For a zero L1 penalty (or zero ridge penalty in the block model), the
FISTA default uses a scaled KKT fallback; ADMM uses an absolute KKT
fallback at zero L1 penalty. No dual gap is claimed in these cases.

For example, choose the older gradient-mapping rule explicitly:

```julia
method = FISTA(stop=GradientMappingStop(rtol=1e-4))
result = solve(problem, method, 0.2)
@show result.stop_reason result.kkt_ratio
```

The optional gradient-mapping rule uses the already-computed gradient at
FISTA's extrapolated point.
It is cheaper to check, but is **not** the exact KKT test at the returned
coefficients. FISTA and ADMM use dual-gap stopping by default where a
certificate is implemented; ADMM also requires primal and dual feasibility.
TV-PDHG keeps its existing primal–dual/KKT checks. Penalized results always
warn when the final returned-point KKT residual exceeds `0.1 * λ`, even if
a dual-gap stop passed. A warning is a diagnostic, not a reversal of
`converged=true`. See [optimality](docs/optimality.md).

For a path too large to retain in memory:

```julia
solve_path!(solver, [2.0, 0.5, 0.2]; store=false,
            on_result=(i, r) -> println(i, " ", r.kkt_ratio))
```

A callback can write each result to your own checkpoint. On-disk resume is
not yet integrated. For a GPU path, the solver keeps its matrix, observations,
and workspaces on the GPU across lambda values; it does not re-upload them at
each point. `store=true` retains a separate coefficient snapshot per point on
the GPU. With `store=false`, `on_result` receives an owned snapshot but the path
does not retain it. Explicit CPU copies still incur a transfer.

Julia's garbage collector does not see device memory. If GPU memory grows in
a long-lived process, call `release_memory(CUDA.reclaim)` after dropping
solvers, results or designs. `release_memory_callback(CUDA.reclaim)`
is the same as an `on_result` callback. See `docs/performance.md`.

For grouped model selection, `ordered_group_folds` keeps whole days (or
other supplied groups) together, and `cross_validate` evaluates shared
`lambda/lambda_max` ratios with a fresh training-only `lambda_max` in each
fold. See [grouped cross-validation](docs/cross_validation.md). CV suggests path
ratios but does not automatically refit on all observations or establish
physical identifiability.

## Posterior uncertainty

A LASSO or block solution is a point estimate. `sample_posterior` draws coefficient
vectors from the distribution
$p(x\mid b)\propto\exp(-(\tfrac12\|Ax-b\|^2+\lambda\|x\|_1)/\sigma^2)$
(restricted to $x\ge0$ for nonnegative problems), whose most probable point
is the LASSO solution at the same $\lambda$:

```julia
problem = LassoProblem(A, b; constraint=:nonnegative)   # whitened A and b
path = solve_path(problem, FISTA())
samples = sample_posterior(problem, path[12])            # one chosen λ
posterior_mean(samples); posterior_std(samples)
credible_interval(samples; level=0.9)                    # (lower, upper)
```

The intervals are conditional on the chosen $\lambda$ and on
`noise_variance` (default 1, correct for whitened data). Draws are never
exactly zero. Check `samples.rhat` and `samples.ess` before trusting the
numbers. For a `BlockLassoRidgeProblem` the ridge block adds a normal prior
with variance `noise_variance / ridge`, and every summary is returned as
`(x=..., z=...)`. See [posterior sampling](docs/posterior_sampling.md).

## Choosing a method

Start with FISTA for a large or GPU-resident penalized LASSO problem. ADMM
is a CPU alternative that caches a factorization; for a wide design it
factors the smaller $AA^\top+\rho I$ system. Compare both on your actual
conditioning and memory budget. Use the other problem types only when their
penalties match the scientific model. GPU acceleration is important here,
but CUDA is optional: the caller explicitly places $A$ and $b$ on device.

The initial FISTA step is selected once when the solver is initialized.
`step=:auto` uses an exact spectral norm for small dense CPU matrices and
a power estimate otherwise. The power estimate is fast, **not a certified
upper bound**. For a guaranteed conservative step use `:frobenius`, or
pass a justified positive step. See [performance](docs/performance.md).

## Documentation

- [Overview and reading guide](docs/index.md)
- [Mathematical models and algorithms](docs/mathematics.md)
- [Optimality and stopping](docs/optimality.md)
- [Grouped cross-validation](docs/cross_validation.md)
- [Posterior sampling at one λ](docs/posterior_sampling.md)
- [Performance: defaults, costs, and trade-offs](docs/performance.md)
- [Architecture and migration status](docs/architecture.md)

The pages are plain Markdown ready to be used by Documenter.jl later;
a published documentation site has not been configured.

## Status and tests

Prism has tests for analytical solutions, KKT and primal-dual stopping,
correlated columns, warm-start ownership, paths, the SRT ADMM
false-convergence example, and the posterior samplers against exact
low-dimensional posteriors. The suite also runs Aqua.jl (package hygiene)
and JET.jl (static analysis). Optional tests, not part of the default run,
cover CUDA (`test/optional_cuda.jl`, checked on an NVIDIA RTX PRO 6000
Blackwell) and a comparison against Gurobi (`test/optional_gurobi.jl`).
Run the core tests from the repository:

```bash
julia --project=. -e 'using Pkg; Pkg.test()'
```

Soft-min robust LASSO (the Huber loss is the available robust option), SRT's remaining hyperparameter and resampling workflows,
and integrated disk checkpoints have not been migrated. The Gurobi extension
covers basic penalized LASSO only. No publication license has been chosen.
