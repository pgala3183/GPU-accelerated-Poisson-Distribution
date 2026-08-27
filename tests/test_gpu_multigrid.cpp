#include <cmath>
#include <cstdio>

#include <gtest/gtest.h>

#include "grid.hpp"
#include "multigrid.hpp"
#include "multigrid_gpu.hpp"
#include "problem.hpp"

// GPU multigrid must match CPU multigrid on the manufactured problem at a
// ~1024^2 grid. Vertex-centered nesting needs nx = 2^k + 1, so we use 1025
// (= 2^10 + 1), i.e. 1024 intervals — the natural "n=1024" MG size.
TEST(GpuMultigrid, MatchesCpuMultigrid) {
    const int n = 1025;
    const double tol = 1e-8;

    const poisson::Grid f = poisson::make_source_grid(n, n);

    poisson::Grid u_cpu = poisson::make_unit_square_grid(n, n);
    poisson::cpu::Multigrid mg_cpu(n, n, /*nu_pre=*/2, /*nu_post=*/2);
    const auto cpu = mg_cpu.solve(u_cpu, f, tol, /*max_cycles=*/100);

    poisson::Grid u_gpu = poisson::make_unit_square_grid(n, n);
    poisson::gpu::MultigridGpu mg_gpu(n, n, /*nu_pre=*/2, /*nu_post=*/2);
    const auto gpu = mg_gpu.solve(u_gpu, f, tol, /*max_cycles=*/100);

    std::printf("\n=== GPU vs CPU multigrid (n=%d, tol=%.0e) ===\n", n, tol);
    std::printf("  hierarchy:");
    for (int s : mg_gpu.level_sizes()) {
        std::printf(" %d", s);
    }
    std::printf("  (%d levels)\n", mg_gpu.num_levels());
    std::printf("  CPU MG : %3d V-cycles  residual=%.3e  conv.fac=%.3f\n",
                cpu.cycles, cpu.residual, cpu.convergence_factor);
    std::printf("  GPU MG : %3d V-cycles  residual=%.3e  conv.fac=%.3f\n",
                gpu.cycles, gpu.residual, gpu.convergence_factor);
    std::printf("  ||u_cpu - u_gpu||_rms = %.3e\n",
                poisson::interior_rms_diff(u_cpu, u_gpu));

    ASSERT_TRUE(cpu.converged);
    ASSERT_TRUE(gpu.converged);

    // Same (or nearly the same) number of V-cycles as the CPU reference.
    EXPECT_LE(std::abs(gpu.cycles - cpu.cycles), 2)
        << "GPU V-cycle count should be close to CPU";
    EXPECT_LT(gpu.cycles, 30);

    // Final discrete solutions agree.
    EXPECT_LT(poisson::interior_rms_diff(u_cpu, u_gpu), 1e-6);
}
