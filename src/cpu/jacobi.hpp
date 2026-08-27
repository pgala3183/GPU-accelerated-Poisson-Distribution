#pragma once

#include "grid.hpp"
#include "solver.hpp"

namespace poisson::cpu {

// Jacobi iteration for the discrete Poisson problem -laplacian(u) = f with
// Dirichlet boundary conditions.
//
//   u         initial guess on entry (with correct boundary values), solution
//             on return; only interior points are modified.
//   f         right-hand-side grid (same dimensions as u).
//   tol       stop once the residual L2 norm drops to or below this value.
//   max_iters safety cap on the number of iterations.
SolverResult jacobi(Grid& u, const Grid& f, double tol, int max_iters = 500000);

// Run exactly `iters` Jacobi sweeps with no residual checks (for timing).
void jacobi_fixed_iters(Grid& u, const Grid& f, int iters);

}  // namespace poisson::cpu
