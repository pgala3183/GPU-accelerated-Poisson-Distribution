#include <cstdio>

#include "gauss_seidel.hpp"
#include "grid.hpp"
#include "jacobi.hpp"
#include "problem.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

// CPU solver demo: solve the manufactured Poisson problem with both iterative
// methods and report iterations, final residual, and error vs the exact
// solution.
int main() {
    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
#endif

    const int n = 128;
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

    return 0;
}
