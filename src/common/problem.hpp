#pragma once

// Manufactured Poisson problem used for verification.
//
// Exact solution on the unit square:
//     u(x, y) = sin(pi x) * sin(pi y)
// which satisfies the Poisson equation  -laplacian(u) = f  with
//     f(x, y) = 2 * pi^2 * sin(pi x) * sin(pi y)
// and homogeneous Dirichlet boundary conditions (u = 0 on the boundary).

#include "grid.hpp"

namespace poisson {

// Pointwise exact solution and source term.
double exact_solution(double x, double y);
double source_term(double x, double y);

// Right-hand-side grid f sampled on an nx-by-ny unit-square grid.
Grid make_source_grid(int nx, int ny);

// Exact-solution grid; also supplies the (zero) Dirichlet boundary values.
Grid make_exact_grid(int nx, int ny);

}  // namespace poisson
