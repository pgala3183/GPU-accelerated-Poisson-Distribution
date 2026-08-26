#include "solver.hpp"

#include <algorithm>
#include <cstddef>
#include <cmath>

namespace poisson::cpu {

double residual_l2_norm(const Grid& u, const Grid& f) {
    const int nx = u.nx;
    const int ny = u.ny;
    const double idx2 = 1.0 / (u.dx * u.dx);
    const double idy2 = 1.0 / (u.dy * u.dy);
    const double diag = 2.0 * (idx2 + idy2);

    const double* U = u.data.data();
    const double* F = f.data.data();

    double sum = 0.0;
    // MSVC only implements OpenMP 2.0 (no `collapse`), so parallelize the
    // outer loop only; that already exposes plenty of rows to the threads.
#pragma omp parallel for reduction(+ : sum) schedule(static)
    for (int j = 1; j < ny - 1; ++j) {
        const double* row = U + static_cast<std::size_t>(j) * nx;
        const double* rowm = row - nx;
        const double* rowp = row + nx;
        const double* frow = F + static_cast<std::size_t>(j) * nx;
        for (int i = 1; i < nx - 1; ++i) {
            const double au = diag * row[i] - idx2 * (row[i - 1] + row[i + 1]) -
                              idy2 * (rowm[i] + rowp[i]);
            const double r = au - frow[i];
            sum += r * r;
        }
    }

    const int n = (nx - 2) * (ny - 2);
    return std::sqrt(sum / n);
}

void compute_residual(const Grid& u, const Grid& f, Grid& r) {
    const int nx = u.nx;
    const int ny = u.ny;
    const double idx2 = 1.0 / (u.dx * u.dx);
    const double idy2 = 1.0 / (u.dy * u.dy);
    const double diag = 2.0 * (idx2 + idy2);

    std::fill(r.data.begin(), r.data.end(), 0.0);

    const double* U = u.data.data();
    const double* F = f.data.data();
    double* R = r.data.data();

#pragma omp parallel for schedule(static)
    for (int j = 1; j < ny - 1; ++j) {
        const double* row = U + static_cast<std::size_t>(j) * nx;
        const double* rowm = row - nx;
        const double* rowp = row + nx;
        const double* frow = F + static_cast<std::size_t>(j) * nx;
        double* rrow = R + static_cast<std::size_t>(j) * nx;
        for (int i = 1; i < nx - 1; ++i) {
            const double au = diag * row[i] - idx2 * (row[i - 1] + row[i + 1]) -
                              idy2 * (rowm[i] + rowp[i]);
            rrow[i] = frow[i] - au;
        }
    }
}

}  // namespace poisson::cpu
