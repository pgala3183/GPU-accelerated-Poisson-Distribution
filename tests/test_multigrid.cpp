#include <cmath>
#include <cstdio>

#include <gtest/gtest.h>

#include "gauss_seidel.hpp"
#include "grid.hpp"
#include "multigrid.hpp"
#include "problem.hpp"
#include "solver.hpp"

namespace {
using poisson::Grid;
}  // namespace

// Compare plain Gauss-Seidel against a multigrid V-cycle solver on the
// manufactured problem. n = 2^8 + 1 = 257 so the grid hierarchy nests cleanly
// (256 intervals -> 128 -> 64 -> ... -> 2).
TEST(Multigrid, VCycleVsGaussSeidel) {
    const int n = 257;
    const double tol = 1e-8;

    const Grid f = poisson::make_source_grid(n, n);
    const Grid exact = poisson::make_exact_grid(n, n);

    // Plain Gauss-Seidel.
    Grid u_gs = poisson::make_unit_square_grid(n, n);
    const auto gs = poisson::cpu::gauss_seidel(u_gs, f, tol, 2'000'000);

    // Multigrid V-cycles (2 pre- and 2 post-smoothing sweeps per level).
    Grid u_mg = poisson::make_unit_square_grid(n, n);
    poisson::cpu::Multigrid mg(n, n, /*nu_pre=*/2, /*nu_post=*/2);
    const auto res = mg.solve(u_mg, f, tol, /*max_cycles=*/100);

    std::printf("\n=== Multigrid vs Gauss-Seidel (n=%d, tol=%.0e) ===\n", n, tol);
    std::printf("  hierarchy (points/dim):");
    for (int s : mg.level_sizes()) {
        std::printf(" %d", s);
    }
    std::printf("   (%d levels)\n", mg.num_levels());
    std::printf("  Gauss-Seidel : %7d iterations (residual=%.2e)\n",
                gs.iterations, gs.residual);
    std::printf("  Multigrid    : %7d V-cycles   (residual=%.2e)\n", res.cycles,
                res.residual);
    std::printf(
        "  convergence factor (residual reduction per V-cycle): %.3f\n",
        res.convergence_factor);
    if (res.cycles > 0) {
        std::printf("  ratio: %.0fx fewer outer iterations for multigrid\n",
                    static_cast<double>(gs.iterations) / res.cycles);
    }

    const double err_gs = poisson::interior_rms_diff(u_gs, exact);
    const double err_mg = poisson::interior_rms_diff(u_mg, exact);
    std::printf("  L2 error vs exact : GS=%.3e  MG=%.3e\n", err_gs, err_mg);

    // Both methods converge to the requested tolerance.
    EXPECT_TRUE(gs.converged);
    EXPECT_TRUE(res.converged);

    // Multigrid needs only a handful of V-cycles; Gauss-Seidel needs many
    // iterations, and multigrid must need far fewer.
    EXPECT_LT(res.cycles, 30) << "expected roughly 10-20 V-cycles";
    EXPECT_GT(gs.iterations, 1000) << "Gauss-Seidel should need many iterations";
    EXPECT_LT(res.cycles * 20, gs.iterations)
        << "multigrid should need far fewer outer iterations than Gauss-Seidel";

    // Both reach the same discrete solution.
    EXPECT_LT(poisson::interior_rms_diff(u_gs, u_mg), 1e-6);

    // A healthy V-cycle contracts the residual well below 1 each cycle.
    EXPECT_GT(res.convergence_factor, 0.0);
    EXPECT_LT(res.convergence_factor, 0.5);
}
