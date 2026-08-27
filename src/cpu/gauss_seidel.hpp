#pragma once

#include "grid.hpp"
#include "solver.hpp"

namespace poisson::cpu {

// Red-black Gauss-Seidel for the discrete Poisson problem -laplacian(u) = f
// with Dirichlet boundary conditions.
//
// Each iteration is two parallel colour sweeps:
//   1. update all "red"   points where (i + j) is even
//   2. update all "black" points where (i + j) is odd
//
// Within a colour the 5-point stencil has no data dependencies, so the passes
// parallelize with OpenMP today and map onto CUDA kernels in the next phase.
// Lexicographic GS cannot do that because each update depends on the previous.
SolverResult gauss_seidel(Grid& u, const Grid& f, double tol,
                          int max_iters = 500000);

// One full red-black sweep (red pass then black pass). Exposed so the
// multigrid solver can reuse it as a smoother.
void gauss_seidel_sweep(Grid& u, const Grid& f);

}  // namespace poisson::cpu
