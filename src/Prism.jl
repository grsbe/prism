module Prism

using LinearAlgebra
using Random
using SpecialFunctions: logerfc
using SparseArrays
using Statistics

import CommonSolve: init, solve, solve!

include("loss.jl")
include("penalty.jl")
include("problem.jl")
include("result.jl")
include("optimality.jl")
include("step_size.jl")
include("methods.jl")
include("solvers/fista_core.jl")
include("solvers/fista.jl")
include("solvers/group_fista.jl")
include("solvers/block_fista.jl")
include("solvers/admm.jl")
include("api.jl")
include("experimental/constrained.jl")
include("experimental/laplacian_fista.jl")
include("experimental/tv_pdhg.jl")
include("workflows/paths.jl")
include("solvers/batch_fista.jl")
include("workflows/cross_validation.jl")
include("sampling/gibbs_posterior.jl")

# The whole public API is exported here and nowhere else.

# Losses and penalties
export DataLoss, LeastSquares, Huber, L1, WeightedL1

# Problems
export LassoProblem, GroupLassoProblem, BlockLassoRidgeProblem, BatchedProblem

# Methods and their reusable solvers
export FISTA, ADMM, GurobiBackend
export FISTASolver, GroupFISTASolver, BlockFISTASolver, ADMMSolver
export BatchFISTASolver

# Stopping rules and the result
export DualGapStop, KKTStop, GradientMappingStop, SolveResult
export BatchSolveResult

# Solving (init, solve and solve! are the CommonSolve.jl functions)
export init, solve, solve!, solve_path, solve_path!, lambda_grid
export release_memory, release_memory_callback

# Optimality measures at a given point
export objective_value
export lasso_kkt_residual, lasso_dual_gap
export group_lasso_kkt_residual, group_lasso_dual_gap
export block_kkt_residual, block_dual_gap

# Cross-validation
export ordered_group_folds, cross_validate

# Posterior sampling
export Gibbs, PosteriorSamples, BlockPosteriorSamples, sample_posterior
export posterior_mean, posterior_std, posterior_quantile, credible_interval

# Experimental problem families: CPU dense, least squares only. Their
# interface may change or be removed in a minor release.
export ConstrainedLassoProblem, ConstrainedFISTASolver, ConstrainedADMMSolver
export constrained_optimality_residual, constrained_dual_gap
export LaplacianLassoProblem, LaplacianFISTASolver
export laplacian2d, laplacian_kkt_residual, laplacian_dual_gap
export TVProblem, PDHG, TVPDHGSolver, total_variation2d

end
