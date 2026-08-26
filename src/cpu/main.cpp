#include <cstdio>

#include "gauss_seidel.hpp"
#include "grid.hpp"
#include "jacobi.hpp"
#include "multigrid.hpp"
#include "problem.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

// CPU solver demo: solve the manufactured Poisson problem with each method and
// report iterations/V-cycles, final residual, and error vs the exact solution.
int main() {
    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
#endif

    const int n = 129;  // 2^7 + 1 so the multigrid hierarchy nests cleanly
    const double tol = 1e-6;

    const poisson::Grid f = poisson::make_source_grid(n, n);
    const poisson::Grid exact = poisson::make_exact_grid(n, n);

    std::printf("cpu_solver (%s), OpenMP threads: %d, grid: %dx%d, tol: %.0e\n",
                poisson::version(), threads, n, n, tol);

    {
        poisson::Grid u = poisson::make_unit_square_grid(n, n);
        const auto r = poisson::cpu::jacobi(u, f, tol);
        std::printf("  Jacobi       : iters=%7d  residual=%.3e  L2 error=%.3e\n",
                    r.iterations, r.residual,
                    poisson::interior_rms_diff(u, exact));
    }
    {
        poisson::Grid u = poisson::make_unit_square_grid(n, n);
        const auto r = poisson::cpu::gauss_seidel(u, f, tol);
        std::printf("  Gauss-Seidel : iters=%7d  residual=%.3e  L2 error=%.3e\n",
                    r.iterations, r.residual,
                    poisson::interior_rms_diff(u, exact));
    }
    {
        poisson::Grid u = poisson::make_unit_square_grid(n, n);
        poisson::cpu::Multigrid mg(n, n);
        const auto r = mg.solve(u, f, tol);
        std::printf("  Multigrid    : cycles=%4d  residual=%.3e  L2 error=%.3e"
                    "  (conv. factor=%.3f)\n",
                    r.cycles, r.residual, poisson::interior_rms_diff(u, exact),
                    r.convergence_factor);
    }

    return 0;
}
