# Performance: defaults, costs, and trade-offs

Prism should do the usual **safe, reusable** optimizations automatically.
Performance still depends on matrix shape, conditioning, sparsity, device,
and the chosen numerical accuracy. This page separates existing defaults
from choices that carry a real cost.

## What is already done by default

| Behavior | Benefit | Qualification |
| --- | --- | --- |
| Reusable FISTA workspaces and in-place gradient and prox buffers | Avoid most per-iteration allocations | Construct `init(problem, method)` once for repeated solves |
| Warm starts on an automatic or supplied $\lambda$ path | Often saves iterations | Best used for a descending path; a poor previous solution can also hurt |
| FISTA update gate, then returned-point dual gap | Skips expensive certificate checks while updates are large | A check needs extra products; older gradient mapping remains opt-in |
| FISTA `step=:auto` | Avoids a full SVD for large matrices | Power estimate with a 1.2 safety factor is **not certified** |
| Cached ADMM factorization; smaller $AA^\top$ system when wide | Avoids repeated factorizations and huge $n\times n$ factors | Factorization still uses memory; changing $\rho$ needs a new solver |
| Owned result snapshots and optional path streaming | Safe warm starts; bounded retained path memory with `store=false` | Owning each emitted result still copies its coefficients |

For small dense CPU matrices (at most 250,000 elements),
`step=:auto` uses the exact spectral norm. For larger or device
matrices it uses 50 power iterations and a 1.2 safety factor. Use
`:frobenius` when a provably conservative step is more important
than speed; it may be much smaller than necessary. A known safe
positive numeric step can be passed directly.

## Why a returned-point KKT check needs more products

One FISTA iteration forms

$$
g(y_k)=A^\top(Ay_k-b),\qquad
x_{k+1}=\operatorname{prox}(y_k-tg(y_k)).
$$

Thus the gradient at **$y_k$** is already available. SRT's older
optimality test uses it via the proximal-gradient mapping

$$
G_t(y_k)=\frac{y_k-x_{k+1}}{t}.
$$

`GradientMappingStop` reuses the just-computed gradient and prox.
It requires no extra $A$ or $A^\top$ product at a check.

Opt-in `KKTStop` and the default dual-gap check verify coefficients being
returned, **$x_{k+1}$**, during iteration. Their gradient is

$$
g(x_{k+1})=g(y_k)+A^\top A(x_{k+1}-y_k).
$$

Unless $x_{k+1}=y_k$, this is not the gradient already in hand.
Computing $A^\top A(x_{k+1}-y_k)$ still needs a forward and adjoint
product; storing $A^\top A$ instead can cost $O(n^2)$ memory. Prism does not build that Gram matrix. KKT checks therefore cost
roughly one additional forward/adjoint pair each time they run.
Every-ten-iteration checking amortizes this cost with `KKTStop`, but a strict KKT
criterion can also require **more iterations**, often the larger
effect in highly correlated inversions.

The default `DualGapStop` first tests the cheap coefficient update.
Only when it is small does it compute a returned-point feasible dual gap,
usually requiring another forward/adjoint product. The older mapping rule
remains opt-in and is cheaper, but mapping-stop convergence and
dual-gap convergence are not numerically equivalent. See
[optimality](optimality.md).

## CPU parallelism

Julia threads and BLAS threads are different. Dense matrix-vector
work is often BLAS-bound; setting both to a large count can oversubscribe
the machine. Prism does **not** silently set BLAS to 32 threads:
that would be an unwanted resource decision on a shared server.

Benchmark your actual matrix, including initialization and path
solves, with a few thread counts; for example:

```julia
using LinearAlgebra
BLAS.set_num_threads(8)  # try 1, 8, 16, 32 on an approved machine
```

On this workstation 32 BLAS threads can be appropriate, but do not
assume a 32x speedup. For small matrices, launch and scheduling
overhead can dominate. For large solves, check both wall time and
memory bandwidth. Set thread counts before solver initialization
when measuring end-to-end time.

## GPU use

CUDA is an optional dependency. Put both $A$ and $b$ on the device
before creating `LassoProblem`; FISTA uses generic matrix-vector
and broadcast operations. Keeping a long $\lambda$ path on the GPU
avoids repeated host/device transfers. Moving each result back to
the CPU or checking diagnostics too frequently can synchronize
the device and erode the speedup. The final KKT check also contains
reductions and may synchronize.

The stopping checks run in the solver workspace and allocate no device
arrays, so device memory stays flat over long warm-started sweeps. Each check
still blocks on its reductions, and once the iterate-change gate passes, a
`DualGapStop` check costs about as much as one iteration (two matrix-vector
products). On a GPU, `DualGapStop(check_every=10)` roughly halves the time per
iteration compared with the default `check_every=1`, at the cost of at most
nine extra iterations per solve.

`solve_path!` keeps the same GPU-resident solver, matrix, observations, and
workspaces throughout the path; it does not transfer $A$ at each lambda.
With `store=true`, every path point retains its own GPU coefficient snapshot,
so GPU memory grows with path length. With `store=false`, the callback still
receives one owned result snapshot per point, but Prism does not retain it
after the callback. Transfer or persist only the points you need.

Block LASSO–ridge FISTA also supports GPU dense and CSR inputs, with the
L1 and ridge blocks independently signed or nonnegative. Both matrices and
all workspaces stay on the device, including across a warm-started path.
How the combined design $[A\ B]$ is applied depends on the storage:

- **CPU dense designs** are materialized: each solver builds its own copy of
  $[A\ B]$ and uses one matrix-vector product per multiplication.
- **All other designs (CPU sparse, GPU dense, GPU CSR)** use a matrix-free
  block operator. It stores no copy of the design, at the cost of two
  matrix-vector products and a few extra device kernels per iteration. For a
  dense GPU design this costs about 5–7 % per iteration at 8100 × 2600 and
  under 1 % at 30000 × 9000 (RTX 6000 Ada, Float64), and in exchange a
  solver holds no second design on the device.

Benchmark for the actual matrix dimensions.

### Freeing device memory in long sweeps

Julia's garbage collector sees only the small host-side handle of a device
array. A dropped solver, result or design can therefore hold device memory for a
long time without prompting a collection. Prism's solvers keep this small:
the iterations and stopping checks allocate no device arrays, and a GPU block
solver holds only vector workspaces. What remains is what the caller drops,
such as stored path results or designs for earlier datasets.

`release_memory` collects and then returns pooled device memory. In a
long-lived process, call it after dropping a solver, its results or a design,
passing the device library's pool release:

```julia
for ridge in ridges
    solver = init(problem, FISTA(), ridge)
    path = solve_path!(solver, lambdas)
    # ... save what you need from `path` ...
    solver = path = nothing
    release_memory(CUDA.reclaim)
end
```

`release_memory_callback(CUDA.reclaim; every=10)` is the same thing as an
`on_result` callback for `solve_path!`. It frees snapshots of earlier path
points during a path, but it cannot free what the live solver holds. Both are
optional: use them when
device memory (`nvidia-smi`, `CUDA.pool_status()`) or the time per iteration
grows over a sweep. A collection takes time, so do not run one after every
quick path point without measuring.

Group-LASSO CUDA FISTA supports dense and CSR designs and noncontiguous
partitions without scalar indexing. Its current group proximal step loops
over groups and performs a reduction per group, so **many tiny groups may be
slow on GPU** despite a fast matrix multiply. Benchmark with your actual
group count before choosing CPU versus GPU; a segmented GPU kernel would be
a future optimization.

The current optional CUDA tests include the NVIDIA RTX PRO 6000
Blackwell. GPU speedup is workload-dependent; the included
`benchmark/gpu_fista.jl` compares fixed-iteration CPU/GPU runs and
reports the achieved KKT ratio. It is a benchmark, not a claim that
either fixed-iteration solution has converged. The real-data
[`srt_testdata_prism.jl`](../benchmark/srt_testdata_prism.jl)
benchmark includes GPU CSR and GPU dense FISTA, CPU FISTA, and CPU ADMM.
See its [results](../benchmark/results/srt_testdata_20261020/README.md).
GPU ADMM is not implemented.

## Batched refits

`BatchedProblem` solves many variants of one design in one FISTA run (see
the README). The gain comes from replacing `B` matrix–vector products per
iteration by one matrix–matrix product, and it depends strongly on the
element type, because consumer and workstation GPUs are far slower in
`Float64`. [`gpu_batched_fista.jl`](../benchmark/gpu_batched_fista.jl)
measures randomized-LASSO refits (own L1 weights and own random half of the
rows per member) of a dense block problem with $m=8100$, $n_x=2200$,
$n_z=350$ at the default `DualGapStop`, against a loop of single solves.
On an RTX PRO 6000 Blackwell, best of three runs:

| Element type | Members | Loop [s] | Batched [s] | Gain |
| --- | ---: | ---: | ---: | ---: |
| `Float64` | 1 | 0.76 | 0.62 | 1.2× |
| `Float64` | 10 | 9.36 | 10.87 | 0.9× |
| `Float64` | 100 | 109.2 | 38.0 | 2.9× |
| `Float32` | 1 | 0.39 | 0.26 | 1.5× |
| `Float32` | 10 | 4.74 | 0.88 | 5.4× |
| `Float32` | 100 | 61.2 | 2.49 | 24.6× |

All members converged in every run. What this shows:

- **Use `Float32` for large batches.** 100 refits take 2.5 s instead of
  109 s for the `Float64` loop. On this problem the `Float32` solutions were
  as close to a tightly solved `Float64` reference as the `Float64` solutions
  at the same tolerance, so the tolerance, not the precision, limits the
  accuracy. Check this once on your own problem; a very small `tol` cannot
  be reached in `Float32`.
- **`Float64` is limited by the device.** The batched products already run
  at the card's double-precision rate, so the gain stays near 3×.
- **Small `Float64` batches gain nothing.** For 2 to 16 columns the
  transposed matrix–matrix product of cuBLAS is slower than the same number
  of matrix–vector products on this card.

Members stop at different iterations (here between about 2800 and 8600).
Stopped members are moved out of the products, so the cost follows the
number of members still running, not the slowest member.

Compile before timing with a batch of several members: the device kernels
that reorder stopped members are compiled only when members stop at
different iterations.

## Measure the right thing

Benchmark at least these separately: initialization, one cold
$\lambda$ solve, and a warm-started path. Warm Julia compilation
before timing repeated calls. Hold the matrix, step, tolerance,
thread/device settings, and $\lambda$ sequence fixed when comparing
solvers. Report both wall time and numerical quality
(`converged`, iterations, KKT/λ, prediction and objective).
A faster solve that stopped at a different accuracy is not a
like-for-like comparison.

Memory can dominate: a dense $m\times n$ `Float64` matrix alone
uses about $8mn$ bytes; copying it or materializing a large
dictionary can cost more than solver workspace. Use
`solve_path!(...; store=false, on_result=...)` when only selected
path points or checkpoint files are needed.

Future work includes reducing the extra final-result diagnostic pass,
systematic Blackwell/CPU benchmarks on representative ill-conditioned
designs, and optional on-disk path resume. These are **not** claimed as
existing defaults.
