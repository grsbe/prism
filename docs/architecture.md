# Architecture and migration boundary

The package separates the mathematical problem, numerical method, and public
interface. `src/api.jl` is the entry point, and `src/Prism.jl` is the only
file with `export` statements, so it is the list of the public API. The
SRT-style function signatures (`lasso_fista`, `LassoFISTASolver`, ...) were
removed in version 0.2; the unchanged SRT repository is the snapshot of them.

Shared pieces, each written once:

- `solvers/fista_core.jl`: the FISTA iteration and its three stopping rules.
  A solver takes part by defining a few small hook functions.
- `solvers/admm.jl`: the ADMM iteration, shared in the same way by the
  penalized and the L1-ball solver.
- `step_size.jl`: the `:auto`, `:exact`, `:power`, `:frobenius` rules for
  the squared spectral norm, used by every solver.
- `result.jl`: one `SolveResult` for every family. Family-specific values
  live in its `details` NamedTuple and are read like fields.
- `api.jl`: `solve` and `solve_path` for every `AbstractProblem`, on top of
  one `init` method per family. `init`, `solve` and `solve!` are the
  CommonSolve.jl functions.

```text
src/
  Prism.jl                includes and exports
  loss.jl                  data losses (least squares, Huber)
  penalty.jl               coefficient penalties (L1, Huber) for LASSO/block
  problem.jl               validated mathematical problems
  result.jl                stopping policies and the one owned SolveResult
  optimality.jl            independent diagnostics at returned solutions
  step_size.jl             squared-norm rules behind every step size
  methods.jl               method configurations (FISTA, ADMM, GurobiBackend)
  solvers/fista_core.jl     the shared FISTA loop and stopping checks
  solvers/fista.jl          reusable FISTA, CPU/device-compatible arrays
  solvers/group_fista.jl    disjoint group-LASSO FISTA, CPU and GPU
  solvers/block_fista.jl    sparse-plus-ridge block FISTA, CPU and GPU
  solvers/admm.jl           the shared ADMM loop and the reusable CPU ADMM
  solvers/batch_fista.jl    many variants of one design in one FISTA run
  api.jl                   problem → method → result interface
  experimental/constrained.jl     CPU L1-ball FISTA/ADMM
  experimental/laplacian_fista.jl CPU L1 + squared-Laplacian FISTA
  experimental/tv_pdhg.jl         CPU L1 + TV PDHG, primal-dual checks
  workflows/paths.jl       lambda grids, paths and per-point callback
  workflows/cross_validation.jl ordered-group CV for LASSO, group and block
  sampling/gibbs_posterior.jl Gibbs posterior sampler for LASSO and block models
```

`src/experimental/` holds the families that are CPU dense and least squares
only. They are exported and tested, but are not held to the same standard
as the rest (their optimality checks allocate, and they have no path grid,
cross-validation or sampler), and their interface may change or be removed
in a minor release.

## Where the remaining SRT methods will go

Each additional objective gets a **problem type** and a compatible method;
there will not be a universal constructor with dozens of optional keywords.
All methods will share the outer result contract, but their optimality
diagnostics may differ.

| Problem | Implementation location | Status |
| --- | --- | --- |
| L1-ball-constrained least squares | `experimental/constrained.jl` | Experimental: CPU FISTA and ADMM; SRT parity was checked at 0.1 |
| Sparse block + smooth ridge block | `solvers/block_fista.jl` | CPU/GPU FISTA, λ grid and path, cross-validation, posterior sampling; GPU dense/CSR parity checked |
| L1 + isotropic/anisotropic total variation | `experimental/tv_pdhg.jl` | Experimental: CPU PDHG with primal-dual checks; SRT parity was checked at 0.1 |
| L1 + squared graph-Laplacian smoothing | `experimental/laplacian_fista.jl` | Experimental: CPU FISTA; SRT parity was checked at 0.1 |
| Soft-min robust objective | `solvers/softmin_fista.jl` | Not yet ported |
| Basic LASSO QP via Gurobi | `ext/PrismGurobiExt.jl` | Optional extension implemented |
| Other Gurobi formulations | `ext/PrismGurobiExt.jl` | Not yet ported |

Ordered-group cross-validation for LASSO, group LASSO and the block model
(at a fixed ridge) is implemented in `workflows/`;
resampling and other hyperparameter workflows are not. These
workflows do not belong inside the solvers. Posterior sampling at one fixed
λ lives in `sampling/`; it reuses the problem and result types but none of
the solver loops. GPU FISTA is a first-class
implementation of the same
penalized-LASSO problem; CUDA remains optional. Real-device Float32/Float64
parity passed on Blackwell. An optional fixed-iteration benchmark exists, but
larger ill-conditioned workloads, sparse device matrices, and systematic
performance characterization still need validation.

## Migration rules

1. Freeze SRT reference behavior with representative test problems before
   moving each solver. Do not alter the old SRT repository during migration.
2. Port one problem family at a time; compare objective, constraints, and
   solutions. Where a legacy convergence flag was permissive, document the
   deliberate change rather than pretending numerical identity.
3. Add an independent KKT/primal-dual test at the **returned** variable before
   adding each method to the public API.
4. Do not add compatibility wrappers for old SRT names; they were removed
   in 0.2 because a similar name does not promise identical defaults,
   stopping, or package identity.
5. Add atomic path checkpointing and device CI before claiming full SRT
   replacement.

This is a development package. The package name, UUID, and public interface
should not be advertised as stable until the remaining methods and migration
tests are complete.
