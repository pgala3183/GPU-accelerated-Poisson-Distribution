#include "gauss_seidel.hpp"

#include <algorithm>
#include <cstddef>

namespace poisson::cpu {
namespace {

constexpr int kCheckInterval = 25;

// One colour of the red-black checkerboard. Points of the same colour are
// mutually independent for the 5-point stencil, so this loop parallelizes
// cleanly (and maps directly onto a CUDA kernel in the next phase).
//
// color == 0 -> red   (i + j even)
// color == 1 -> black (i + j odd)
void update_colour(Grid& u, const Grid& f, int color) {
    const int nx = u.nx;
    const int ny = u.ny;
    const double idx2 = 1.0 / (u.dx * u.dx);
    const double idy2 = 1.0 / (u.dy * u.dy);
    const double inv_diag = 1.0 / (2.0 * (idx2 + idy2));

    double* U = u.data.data();
    const double* F = f.data.data();

#pragma omp parallel for schedule(static)
    for (int j = 1; j < ny - 1; ++j) {
        double* row = U + static_cast<std::size_t>(j) * nx;
        const double* rowm = row - nx;
        const double* rowp = row + nx;
        const double* frow = F + static_cast<std::size_t>(j) * nx;
        // First interior i (>= 1) whose parity matches this colour.
        const int istart = 2 - ((j + color) & 1);
        for (int i = istart; i < nx - 1; i += 2) {
            row[i] = (idx2 * (row[i - 1] + row[i + 1]) +
                      idy2 * (rowm[i] + rowp[i]) + frow[i]) * inv_diag;
        }
    }
}

}  // namespace

void gauss_seidel_sweep(Grid& u, const Grid& f) {
    // Red pass, then black pass. Unlike lexicographic GS, there are no
    // within-colour data dependencies — required groundwork for CUDA.
    update_colour(u, f, /*red=*/0);
    update_colour(u, f, /*black=*/1);
}

SolverResult gauss_seidel(Grid& u, const Grid& f, double tol, int max_iters) {
    int iter = 0;
    double res = residual_l2_norm(u, f);

    while (res > tol && iter < max_iters) {
        const int steps = std::min(kCheckInterval, max_iters - iter);
        for (int s = 0; s < steps; ++s) {
            gauss_seidel_sweep(u, f);
        }
        iter += steps;
        res = residual_l2_norm(u, f);
    }

    return {iter, res, res <= tol};
}

}  // namespace poisson::cpu
