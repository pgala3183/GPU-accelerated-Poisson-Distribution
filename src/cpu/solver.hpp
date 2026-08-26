#pragma once

#include "grid.hpp"

namespace poisson::cpu {

// Outcome of an iterative solve.
struct SolverResult {
    int iterations = 0;      // iterations actually performed
    double residual = 0.0;   // final residual L2 norm (see residual_l2_norm)
    bool converged = false;  // true if residual <= tol before hitting max_iters
};

// L2 (root-mean-square) norm of the residual for the discrete Poisson problem
// -laplacian(u) = f, using the 5-point Laplacian A:
//
//     ||A u - f|| / sqrt(N),   N = number of interior points.
//
// Only interior points contribute; boundary values are treated as fixed.
double residual_l2_norm(const Grid& u, const Grid& f);

// Fill r with the residual (f - A u) at every interior point and zero on the
// boundary. r must have the same dimensions as u and f. Used by multigrid to
// build the coarse-grid right-hand side.
void compute_residual(const Grid& u, const Grid& f, Grid& r);

}  // namespace poisson::cpu
