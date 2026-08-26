#include "multigrid.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>

#include "gauss_seidel.hpp"
#include "solver.hpp"

namespace poisson::cpu {
namespace {

// Coarsen while the grid still has interior points to remove and the interval
// count stays even. Stops at 3 points per dimension (a single interior point).
constexpr int kCoarsestSize = 3;

// Gauss-Seidel sweeps used on the coarsest grid to (essentially) solve it.
constexpr double kCoarseTol = 1e-12;
constexpr int kCoarseMaxIters = 2000;

bool can_coarsen(int nx, int ny) {
    if (nx <= kCoarsestSize || ny <= kCoarsestSize) return false;
    return ((nx - 1) % 2 == 0) && ((ny - 1) % 2 == 0);
}

}  // namespace

Multigrid::Multigrid(int nx, int ny, int nu_pre, int nu_post)
    : nu_pre_(nu_pre), nu_post_(nu_post) {
    int cx = nx;
    int cy = ny;
    while (true) {
        Level level;
        level.u = make_unit_square_grid(cx, cy);
        level.f = make_unit_square_grid(cx, cy);
        level.r = make_unit_square_grid(cx, cy);
        levels_.push_back(std::move(level));

        if (!can_coarsen(cx, cy)) break;
        cx = (cx - 1) / 2 + 1;
        cy = (cy - 1) / 2 + 1;
    }
}

std::vector<int> Multigrid::level_sizes() const {
    std::vector<int> sizes;
    sizes.reserve(levels_.size());
    for (const Level& level : levels_) {
        sizes.push_back(level.u.nx);
    }
    return sizes;
}

void Multigrid::v_cycle(int level) {
    Level& fine = levels_[level];
    const int coarsest = static_cast<int>(levels_.size()) - 1;

    if (level == coarsest) {
        // Coarsest grid: run Gauss-Seidel to (near) convergence.
        gauss_seidel(fine.u, fine.f, kCoarseTol, kCoarseMaxIters);
        return;
    }

    // Pre-smoothing.
    for (int s = 0; s < nu_pre_; ++s) {
        gauss_seidel_sweep(fine.u, fine.f);
    }

    // Residual, then restrict it to the coarse right-hand side.
    compute_residual(fine.u, fine.f, fine.r);
    Level& coarse = levels_[level + 1];
    restrict_full_weighting(fine.r, coarse.f);

    // Fresh zero correction on the coarse grid, then recurse.
    std::fill(coarse.u.data.begin(), coarse.u.data.end(), 0.0);
    v_cycle(level + 1);

    // Prolongate the coarse correction back and add it to the fine solution.
    prolongate_add(coarse.u, fine.u);

    // Post-smoothing.
    for (int s = 0; s < nu_post_; ++s) {
        gauss_seidel_sweep(fine.u, fine.f);
    }
}

MultigridResult Multigrid::solve(Grid& u, const Grid& f, double tol,
                                 int max_cycles) {
    levels_[0].u = u;  // copies the initial guess and boundary values
    levels_[0].f = f;

    MultigridResult out;
    out.initial_residual = residual_l2_norm(levels_[0].u, levels_[0].f);

    double res = out.initial_residual;
    int cycle = 0;
    while (res > tol && cycle < max_cycles) {
        v_cycle(0);
        ++cycle;
        res = residual_l2_norm(levels_[0].u, levels_[0].f);
    }

    u = levels_[0].u;  // hand the solution back

    out.cycles = cycle;
    out.residual = res;
    out.converged = res <= tol;
    if (cycle > 0 && out.initial_residual > 0.0) {
        out.convergence_factor =
            std::pow(res / out.initial_residual, 1.0 / cycle);
    }
    return out;
}

// ---------------------------------------------------------------------------

void restrict_full_weighting(const Grid& fine, Grid& coarse) {
    std::fill(coarse.data.begin(), coarse.data.end(), 0.0);

    const int ncx = coarse.nx;
    const int ncy = coarse.ny;

#pragma omp parallel for schedule(static)
    for (int J = 1; J < ncy - 1; ++J) {
        const int j = 2 * J;  // matching fine-grid index
        for (int I = 1; I < ncx - 1; ++I) {
            const int i = 2 * I;
            // Full-weighting stencil (1/16):
            //   4 center + 2 edges + 1 corners.
            coarse(I, J) =
                0.0625 *
                (4.0 * fine(i, j) +
                 2.0 * (fine(i - 1, j) + fine(i + 1, j) + fine(i, j - 1) +
                        fine(i, j + 1)) +
                 (fine(i - 1, j - 1) + fine(i + 1, j - 1) + fine(i - 1, j + 1) +
                  fine(i + 1, j + 1)));
        }
    }
}

void prolongate_add(const Grid& coarse, Grid& fine) {
    const int nfx = fine.nx;
    const int nfy = fine.ny;

#pragma omp parallel for schedule(static)
    for (int j = 1; j < nfy - 1; ++j) {
        const bool j_even = (j & 1) == 0;
        for (int i = 1; i < nfx - 1; ++i) {
            const bool i_even = (i & 1) == 0;
            double value;
            if (i_even && j_even) {
                // Coincides with a coarse point.
                value = coarse(i / 2, j / 2);
            } else if (!i_even && j_even) {
                // Between two coarse points horizontally.
                value = 0.5 * (coarse((i - 1) / 2, j / 2) +
                               coarse((i + 1) / 2, j / 2));
            } else if (i_even && !j_even) {
                // Between two coarse points vertically.
                value = 0.5 * (coarse(i / 2, (j - 1) / 2) +
                               coarse(i / 2, (j + 1) / 2));
            } else {
                // Between four coarse points diagonally.
                value = 0.25 * (coarse((i - 1) / 2, (j - 1) / 2) +
                                coarse((i + 1) / 2, (j - 1) / 2) +
                                coarse((i - 1) / 2, (j + 1) / 2) +
                                coarse((i + 1) / 2, (j + 1) / 2));
            }
            fine(i, j) += value;
        }
    }
}

}  // namespace poisson::cpu
