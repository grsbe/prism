# Changelog

## 0.2.2

### Added

- Batched solves: `BatchedProblem(problem; b, penalty_weights, row_weights)`
  describes many variants of one `LassoProblem` or `BlockLassoRidgeProblem`
  that share its design, and `init`/`solve`/`solve!`/`solve_path` with
  `FISTA` solve them in one run with an `n × B` coefficient matrix.
  Per member: observations, L1 weights, row weights, `lambda` and ridge.
  Each member stops by its own `DualGapStop` or `KKTStop` test and the
  `BatchSolveResult` reports `converged`, `iterations`, `stop_reason`,
  `kkt_ratio` and `objective` per member; `result[k]` is an ordinary
  `SolveResult`. CPU and GPU, dense and CSR, both losses.
- `cross_validate(...; batched=true)` fits all folds at once for
  `LassoProblem` and `BlockLassoRidgeProblem`.
- `benchmark/gpu_batched_fista.jl`: batched against looped refits.

Results of the existing solvers are unchanged bit for bit.

## 0.2.1

### Added

- `WeightedL1(weights)`: individually weighted L1 penalty
  `λ∑ⱼwⱼ|xⱼ|` for `LassoProblem` and the sparse block of
  `BlockLassoRidgeProblem`. Supported by FISTA (CPU and GPU), ADMM,
  `lambda_grid`, paths, `cross_validate` and `sample_posterior`.
  Results with `L1()` are unchanged bit for bit.

## 0.2.0

A code-quality release. Numerical results are unchanged: 2,772 recorded
solves (every solver family, both float types, all stopping rules) match
version 0.1.0 bit for bit.

### Breaking

- The SRT-style compatibility entry points are removed: `lasso_fista`,
  `nonnegative_lasso_fista`, `lasso_admm`, `nonnegative_lasso_admm`,
  `LassoFISTASolver`, `LassoADMMSolver`. Use
  `solve(LassoProblem(A, b; constraint), FISTA(), lambda)` or
  `init` + `solve!`.
- `BlockResult`, `LaplacianResult`, `ConstrainedResult` and `TVResult` are
  gone. Every solver returns a `SolveResult`; `result.z`, `result.ridge`,
  `result.kkt_ratio` and the other family-specific values are read exactly
  as before. Code that names the old types, or that calls
  `fieldnames(typeof(result))`, must change (`propertynames(result)`).
- Solver structs are immutable; their arrays are still updated in place.
- A sparse or device block design with `step=:exact` now throws a clear
  `ArgumentError` up front (it needs a dense CPU design).

### Deprecated

- `initialize(problem, method, ...)` is now `init(problem, method, ...)`.
  The old name still works and prints a deprecation warning.

### Added

- `init`, `solve` and `solve!` are the CommonSolve.jl functions.
- `lambda_grid`, the automatic `solve_path!(solver)` /
  `solve_path(problem, method; ridge)`, `cross_validate(problem, method,
  ridge; ...)` and `sample_posterior` for `BlockLassoRidgeProblem`.
- `cross_validate` for `GroupLassoProblem`.
- `solve_path!` for the experimental Laplacian and TV solvers; `PDHG`
  accepts `step=:power`.
- Aqua.jl and JET.jl checks in the test suite.

### Changed

- `ConstrainedLassoProblem`, `LaplacianLassoProblem` and `TVProblem` are
  marked experimental and live in `src/experimental/`.
- All exports are listed in `src/Prism.jl`.
- One step-size helper, one ADMM loop and one result builder replace the
  per-solver copies. Path vectors are concretely typed when their points
  agree. `ADMM` and `ADMMSolver` have concrete field types.
- `BlockDesign` supports element access, so generic matrix code works on it.
- Benchmark `.jld2` outputs, the stale `refactored_src` copy and `.orig`
  files are no longer tracked.
