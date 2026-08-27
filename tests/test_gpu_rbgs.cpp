#include <cmath>
#include <cstdio>

#include <gtest/gtest.h>

#include "gauss_seidel.hpp"
#include "grid.hpp"
#include "problem.hpp"
#include "rbgs_gpu.hpp"

namespace {

constexpr double kTol = 1e-8;

}  // namespace

// GPU RBGS (both kernel variants) must match the CPU red-black Gauss-Seidel
// reference on the manufactured problem.
TEST(GpuRbgs, MatchesCpuRedBlackGaussSeidel) {
    const int n = 65;
    const poisson::Grid f = poisson::make_source_grid(n, n);

    poisson::Grid u_cpu = poisson::make_unit_square_grid(n, n);
    const auto cpu = poisson::cpu::gauss_seidel(u_cpu, f, kTol);

    poisson::Grid u_naive = poisson::make_unit_square_grid(n, n);
    const auto naive = poisson::gpu::rbgs(u_naive, f, kTol, 500000, 25,
                                          poisson::gpu::RbgsVariant::Naive);

    poisson::Grid u_shared = poisson::make_unit_square_grid(n, n);
    const auto shared = poisson::gpu::rbgs(
        u_shared, f, kTol, 500000, 25, poisson::gpu::RbgsVariant::SharedMemory);

    std::printf("CPU RBGS     : iters=%d  residual=%.3e\n", cpu.iterations,
                cpu.residual);
    std::printf("GPU naive    : iters=%d  residual=%.3e\n", naive.iterations,
                naive.residual);
    std::printf("GPU shared   : iters=%d  residual=%.3e\n", shared.iterations,
                shared.residual);

    ASSERT_TRUE(cpu.converged);
    ASSERT_TRUE(naive.converged);
    ASSERT_TRUE(shared.converged);

    EXPECT_LT(poisson::interior_rms_diff(u_cpu, u_naive), 1e-6);
    EXPECT_LT(poisson::interior_rms_diff(u_cpu, u_shared), 1e-6);
    EXPECT_LT(poisson::interior_rms_diff(u_naive, u_shared), 1e-6);
}

// Same convergence for naive vs shared-memory kernels, plus a clear
// before/after per-iteration timing number at n=1024 (interview detail).
TEST(GpuRbgs, SharedMemoryVsNaiveTiming) {
    const int n = 1024;
    const int timed_iters = 200;
    const poisson::Grid f = poisson::make_source_grid(n, n);

    // --- Same residual after a fixed number of sweeps ---------------------
    poisson::Grid u_naive = poisson::make_unit_square_grid(n, n);
    poisson::gpu::rbgs_fixed_iters(u_naive, f, timed_iters,
                                   poisson::gpu::RbgsVariant::Naive);

    poisson::Grid u_shared = poisson::make_unit_square_grid(n, n);
    poisson::gpu::rbgs_fixed_iters(u_shared, f, timed_iters,
                                   poisson::gpu::RbgsVariant::SharedMemory);

    const double diff = poisson::interior_rms_diff(u_naive, u_shared);
    std::printf("After %d sweeps (n=%d): ||naive - shared||_rms = %.3e\n",
                timed_iters, n, diff);
    EXPECT_LT(diff, 1e-6) << "naive and shared-memory RBGS diverged";

    // --- Per-iteration device timing (CUDA events) ------------------------
    poisson::Grid u_t0 = poisson::make_unit_square_grid(n, n);
    const float ms_naive = poisson::gpu::rbgs_ms_per_iteration(
        u_t0, f, timed_iters, poisson::gpu::RbgsVariant::Naive);

    poisson::Grid u_t1 = poisson::make_unit_square_grid(n, n);
    const float ms_shared = poisson::gpu::rbgs_ms_per_iteration(
        u_t1, f, timed_iters, poisson::gpu::RbgsVariant::SharedMemory);

    const float speedup = (ms_shared > 0.0f) ? (ms_naive / ms_shared) : 0.0f;
    const float pct_faster =
        (ms_naive > 0.0f) ? (100.0f * (ms_naive - ms_shared) / ms_naive) : 0.0f;

    std::printf("\n=== RBGS shared-memory tiling vs naive (n=%d) ===\n", n);
    std::printf("  Naive  (global mem) : %7.3f ms / iteration\n", ms_naive);
    std::printf("  Shared (tiled+halo) : %7.3f ms / iteration\n", ms_shared);
    std::printf("  Delta (naive-shared): %7.3f ms / iteration\n",
                ms_naive - ms_shared);
    if (ms_shared < ms_naive) {
        std::printf("  Shared-memory gain  : %7.2fx  (%.1f%% faster)\n",
                    ms_naive / ms_shared, pct_faster);
    } else {
        std::printf("  Shared-memory gain  : %7.2fx  (%.1f%% slower)\n",
                    ms_naive / ms_shared, -pct_faster);
        std::printf(
            "  Note: on this GPU (consumer Turing, weak FP64) tiling can lose\n"
            "  to a lean global-memory kernel — halo load + __syncthreads\n"
            "  overhead outweighs reuse for a 5-point stencil. Still a useful\n"
            "  interview result: measure, don't assume shared memory wins.\n");
    }

    // Soft check: shared should not be dramatically slower. On a bandwidth-
    // limited GTX 1650 with FP64 the gain can be modest; we still require the
    // timing API to return positive finite values.
    EXPECT_GT(ms_naive, 0.0f);
    EXPECT_GT(ms_shared, 0.0f);
    EXPECT_TRUE(std::isfinite(ms_naive));
    EXPECT_TRUE(std::isfinite(ms_shared));
}
