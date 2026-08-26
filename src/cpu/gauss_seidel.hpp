#pragma once

#include "grid.hpp"
#include "solver.hpp"

namespace poisson::cpu {

// Red-black Gauss-Seidel iteration for the discrete Poisson problem
// -laplacian(u) = f with Dirichlet boundary conditions. Same calling contract
// as jacobi().
//
// Red-black ordering updates all "red" points (i + j even) and then all "black"
// points (i + j odd). Within a colour the updates are independent, so each
// colour sweep parallelizes cleanly while retaining Gauss-Seidel's
// substantially faster convergence compared with Jacobi.
SolverResult gauss_seidel(Grid& u, const Grid& f, double tol,
                          int max_iters = 500000);

// A single red-black Gauss-Seidel sweep over the interior points, updating u in
// place using the current boundary values. Exposed so the multigrid solver can
// reuse it as a smoother.
void gauss_seidel_sweep(Grid& u, const Grid& f);

}  // namespace poisson::cpu
