#include <cstdio>

#include "grid.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

// CPU solver entry point (skeleton — no solver logic yet).
int main() {
    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
#endif
    std::printf("cpu_solver skeleton (%s), OpenMP threads: %d\n",
                poisson::version(), threads);
    return 0;
}
