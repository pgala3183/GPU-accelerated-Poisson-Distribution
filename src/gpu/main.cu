#include <chrono>
#include <cstdio>

#include <cuda_runtime.h>

#include "grid.hpp"
#include "jacobi.hpp"      // poisson::cpu::jacobi
#include "jacobi_gpu.hpp"  // poisson::gpu::jacobi
#include "problem.hpp"
#include "solver.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_seconds(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double>(t1 - t0).count();
}

}  // namespace

int main() {
    int device_count = 0;
    cudaError_t err = cudaGetDeviceCount(&device_count);
    if (err != cudaSuccess || device_count < 1) {
        std::printf("gpu_solver: no CUDA device (%s)\n",
                    cudaGetErrorString(err));
        return 1;
    }

    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    std::printf("gpu_solver (%s) — device: %s (sm_%d%d)\n", poisson::version(),
                prop.name, prop.major, prop.minor);

    // --- Correctness smoke at modest size ---------------------------------
    {
        const int n = 65;
        const double tol = 1e-8;
        const poisson::Grid f = poisson::make_source_grid(n, n);

        poisson::Grid u_cpu = poisson::make_unit_square_grid(n, n);
        const auto cpu = poisson::cpu::jacobi(u_cpu, f, tol);

        poisson::Grid u_gpu = poisson::make_unit_square_grid(n, n);
        const auto gpu = poisson::gpu::jacobi(u_gpu, f, tol);

        const double diff = poisson::interior_rms_diff(u_cpu, u_gpu);
        std::printf("\nCorrectness (n=%d, tol=%.0e):\n", n, tol);
        std::printf("  CPU Jacobi : iters=%d  residual=%.3e\n", cpu.iterations,
                    cpu.residual);
        std::printf("  GPU Jacobi : iters=%d  residual=%.3e\n", gpu.iterations,
                    gpu.residual);
        std::printf("  ||u_cpu - u_gpu||_rms = %.3e\n", diff);
    }

    // --- Throughput timing at n=1024 (fixed iteration count) --------------
    // Full convergence at 1024 needs O(n^2) ~ millions of Jacobi iterations,
    // which is a multi-minute run even on the GPU. For a first sanity-check
    // speedup we time the same number of sweeps on both backends.
    {
        const int n = 1024;
        const int iters = 2000;
        const poisson::Grid f = poisson::make_source_grid(n, n);

        poisson::Grid u_cpu = poisson::make_unit_square_grid(n, n);
        poisson::cpu::jacobi_fixed_iters(u_cpu, f, 10);  // warm-up
        u_cpu = poisson::make_unit_square_grid(n, n);
        const auto t0 = Clock::now();
        poisson::cpu::jacobi_fixed_iters(u_cpu, f, iters);
        const auto t1 = Clock::now();
        const double cpu_s = elapsed_seconds(t0, t1);

        poisson::Grid u_gpu = poisson::make_unit_square_grid(n, n);
        poisson::gpu::jacobi_fixed_iters(u_gpu, f, 10);  // warm-up kernels
        u_gpu = poisson::make_unit_square_grid(n, n);
        const auto t2 = Clock::now();
        poisson::gpu::jacobi_fixed_iters(u_gpu, f, iters);
        const auto t3 = Clock::now();
        const double gpu_s = elapsed_seconds(t2, t3);

        std::printf("\nTiming (n=%d, %d Jacobi sweeps, no residual checks):\n",
                    n, iters);
#ifdef _OPENMP
        std::printf("  CPU OpenMP threads: %d\n", omp_get_max_threads());
#endif
        std::printf("  CPU Jacobi : %8.3f s\n", cpu_s);
        std::printf("  GPU Jacobi : %8.3f s\n", gpu_s);
        if (gpu_s > 0.0) {
            std::printf("  speedup    : %8.2fx (CPU / GPU)\n", cpu_s / gpu_s);
        }
    }

    return 0;
}
