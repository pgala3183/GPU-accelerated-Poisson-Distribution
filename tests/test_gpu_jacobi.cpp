#include <cstdio>

#include <gtest/gtest.h>

#include "grid.hpp"
#include "jacobi.hpp"
#include "jacobi_gpu.hpp"
#include "problem.hpp"

// GPU naive Jacobi must match the CPU Jacobi solution on the manufactured
// problem within 1e-6 (interior RMS).
TEST(GpuJacobi, MatchesCpuJacobi) {
    const int n = 65;
    const double tol = 1e-8;
    const poisson::Grid f = poisson::make_source_grid(n, n);

    poisson::Grid u_cpu = poisson::make_unit_square_grid(n, n);
    const auto cpu = poisson::cpu::jacobi(u_cpu, f, tol);

    poisson::Grid u_gpu = poisson::make_unit_square_grid(n, n);
    const auto gpu = poisson::gpu::jacobi(u_gpu, f, tol);

    std::printf("CPU iters=%d residual=%.3e | GPU iters=%d residual=%.3e\n",
                cpu.iterations, cpu.residual, gpu.iterations, gpu.residual);

    ASSERT_TRUE(cpu.converged);
    ASSERT_TRUE(gpu.converged);

    const double diff = poisson::interior_rms_diff(u_cpu, u_gpu);
    EXPECT_LT(diff, 1e-6) << "GPU Jacobi solution differs from CPU";
}
