#include "jacobi.hpp"

#include <algorithm>
#include <cstddef>

namespace poisson::cpu {
namespace {

// Residual is checked every this many sweeps. Checking less often keeps the
// hot update sweeps free of a reduction (so they vectorize) while adding only
// a few percent of extra work.
constexpr int kCheckInterval = 25;

// One Jacobi update sweep: writes the interior of `next` from `u`, then swaps
// so `u` holds the new iterate. Boundary values are carried in both buffers.
void jacobi_sweep(Grid& u, Grid& next, const Grid& f, double idx2, double idy2,
                  double inv_diag) {
    const int nx = u.nx;
    const int ny = u.ny;
    const double* U = u.data.data();
    const double* F = f.data.data();
    double* NP = next.data.data();

#pragma omp parallel for schedule(static)
    for (int j = 1; j < ny - 1; ++j) {
        const double* row = U + static_cast<std::size_t>(j) * nx;
        const double* rowm = row - nx;
        const double* rowp = row + nx;
        const double* frow = F + static_cast<std::size_t>(j) * nx;
        double* nrow = NP + static_cast<std::size_t>(j) * nx;
        for (int i = 1; i < nx - 1; ++i) {
            nrow[i] = (idx2 * (row[i - 1] + row[i + 1]) +
                       idy2 * (rowm[i] + rowp[i]) + frow[i]) * inv_diag;
        }
    }
    u.data.swap(next.data);
}

}  // namespace

SolverResult jacobi(Grid& u, const Grid& f, double tol, int max_iters) {
    const double idx2 = 1.0 / (u.dx * u.dx);
    const double idy2 = 1.0 / (u.dy * u.dy);
    const double diag = 2.0 * (idx2 + idy2);
    const double inv_diag = 1.0 / diag;

    Grid next = u;  // copy keeps the fixed boundary values in the scratch buffer

    int iter = 0;
    double res = residual_l2_norm(u, f);

    while (res > tol && iter < max_iters) {
        const int steps = std::min(kCheckInterval, max_iters - iter);
        for (int s = 0; s < steps; ++s) {
            jacobi_sweep(u, next, f, idx2, idy2, inv_diag);
        }
        iter += steps;
        res = residual_l2_norm(u, f);
    }

    return {iter, res, res <= tol};
}

void jacobi_fixed_iters(Grid& u, const Grid& f, int iters) {
    const double idx2 = 1.0 / (u.dx * u.dx);
    const double idy2 = 1.0 / (u.dy * u.dy);
    const double inv_diag = 1.0 / (2.0 * (idx2 + idy2));

    Grid next = u;
    for (int s = 0; s < iters; ++s) {
        jacobi_sweep(u, next, f, idx2, idy2, inv_diag);
    }
}

}  // namespace poisson::cpu
