#include <cmath>
#include <cstdio>
#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "gauss_seidel.hpp"
#include "grid.hpp"
#include "jacobi.hpp"
#include "problem.hpp"
#include "solver.hpp"

namespace {

using poisson::Grid;
using poisson::cpu::SolverResult;

using SolverFn = std::function<SolverResult(Grid&, const Grid&, double, int)>;

const SolverFn kJacobi = [](Grid& u, const Grid& f, double tol, int max_iters) {
    return poisson::cpu::jacobi(u, f, tol, max_iters);
};

const SolverFn kGaussSeidel =
    [](Grid& u, const Grid& f, double tol, int max_iters) {
        return poisson::cpu::gauss_seidel(u, f, tol, max_iters);
    };

// Convergence tolerance shared by all cached solves. Tight enough that the
// iteration error is negligible next to the O(h^2) discretization error, so the
// measured error reflects the discretization alone.
constexpr double kTol = 1e-6;

struct SolveInfo {
    SolverResult result;
    double error;  // interior RMS error vs the exact solution
};

// Solve the manufactured problem once for a given (solver, n) and cache it so
// the accuracy study and the benchmark don't pay for the same solve twice.
const SolveInfo& CachedSolve(const std::string& name, const SolverFn& solver,
                             int n) {
    static std::map<std::pair<std::string, int>, SolveInfo> cache;
    const auto key = std::make_pair(name, n);
    auto it = cache.find(key);
    if (it != cache.end()) {
        return it->second;
    }

    const Grid f = poisson::make_source_grid(n, n);
    const Grid exact = poisson::make_exact_grid(n, n);
    Grid u = poisson::make_unit_square_grid(n, n);
    const SolverResult r = solver(u, f, kTol, 2'000'000);
    const SolveInfo info{r, poisson::interior_rms_diff(u, exact)};
    return cache.emplace(key, info).first->second;
}

// Refine 64 -> 128 -> 256 and assert the discretization error drops by roughly
// 4x each time the spacing halves, confirming second-order (O(h^2)) accuracy.
void ExpectSecondOrderAccuracy(const std::string& name, const SolverFn& solver) {
    const std::vector<int> sizes = {64, 128, 256};

    std::vector<double> errors;
    for (int n : sizes) {
        const SolveInfo& s = CachedSolve(name, solver, n);
        errors.push_back(s.error);
        std::printf("[%-12s] n=%3d  iters=%7d  residual=%.2e  L2 error=%.3e\n",
                    name.c_str(), n, s.result.iterations, s.result.residual,
                    s.error);
        ASSERT_TRUE(s.result.converged)
            << name << " failed to converge at n=" << n;
    }

    for (std::size_t k = 1; k < errors.size(); ++k) {
        const double ratio = errors[k - 1] / errors[k];
        const double order = std::log2(ratio);
        std::printf(
            "[%-12s] refine %d->%d : error ratio=%.2f  observed order=%.2f\n",
            name.c_str(), sizes[k - 1], sizes[k], ratio, order);
        EXPECT_GT(ratio, 3.5)
            << name << ": error not dropping ~4x (ratio=" << ratio << ")";
        EXPECT_LT(ratio, 4.6)
            << name << ": error dropping unexpectedly fast (ratio=" << ratio
            << ")";
    }
}

}  // namespace

TEST(CpuSolvers, JacobiSecondOrderAccuracy) {
    ExpectSecondOrderAccuracy("Jacobi", kJacobi);
}

TEST(CpuSolvers, GaussSeidelSecondOrderAccuracy) {
    ExpectSecondOrderAccuracy("Gauss-Seidel", kGaussSeidel);
}

// Both methods solve the same linear system, so they must converge to the same
// discrete solution (a correctness cross-check for Gauss-Seidel).
TEST(CpuSolvers, JacobiAndGaussSeidelAgree) {
    const int n = 65;
    const double tol = 1e-8;
    const Grid f = poisson::make_source_grid(n, n);

    Grid uj = poisson::make_unit_square_grid(n, n);
    Grid ug = poisson::make_unit_square_grid(n, n);
    poisson::cpu::jacobi(uj, f, tol, 2'000'000);
    poisson::cpu::gauss_seidel(ug, f, tol, 2'000'000);

    EXPECT_LT(poisson::interior_rms_diff(uj, ug), 1e-6);
}

// Benchmark-style comparison: show that red-black Gauss-Seidel still needs
// fewer iterations than Jacobi (RB-GS converges differently from lexicographic
// GS, but must not degrade toward Jacobi).
TEST(CpuSolvers, IterationCountJacobiVsGaussSeidel) {
    const int n = 256;
    const SolveInfo& jac = CachedSolve("Jacobi", kJacobi, n);
    const SolveInfo& gs = CachedSolve("Gauss-Seidel", kGaussSeidel, n);

    std::printf("\n=== Iterations to converge (n=%d, tol=%.0e) ===\n", n, kTol);
    std::printf("  Jacobi       : %7d iterations (residual=%.2e)\n",
                jac.result.iterations, jac.result.residual);
    std::printf("  Gauss-Seidel : %7d iterations (residual=%.2e)\n",
                gs.result.iterations, gs.result.residual);
    if (gs.result.iterations > 0) {
        std::printf("  Gauss-Seidel uses %.2fx fewer iterations than Jacobi\n",
                    static_cast<double>(jac.result.iterations) /
                        gs.result.iterations);
    }

    RecordProperty("jacobi_iterations", jac.result.iterations);
    RecordProperty("gauss_seidel_iterations", gs.result.iterations);

    // Red-black GS should still be substantially faster than Jacobi (~2x).
    ASSERT_GT(gs.result.iterations, 0);
    EXPECT_LT(gs.result.iterations * 3 / 2, jac.result.iterations)
        << "red-black Gauss-Seidel iteration count degraded toward Jacobi";
}
