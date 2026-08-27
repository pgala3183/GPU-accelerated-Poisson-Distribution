#pragma once

#include "grid.hpp"
#include "jacobi_gpu.hpp"  // SolverResult

namespace poisson::gpu {

// Which GPU red-black Gauss-Seidel kernel to use.
enum class RbgsVariant {
    Naive,         // global memory only, strided colour indexing
    SharedMemory,  // tiled loads into shared memory + 1-cell halo
};

// In-place red-black Gauss-Seidel on the GPU (same problem as CPU RBGS).
// Each iteration = red kernel launch, then black kernel launch.
//
// Residual is checked on the host every `check_interval` iterations (same
// tradeoff as the Jacobi driver: avoids a per-iteration device reduction).
SolverResult rbgs(Grid& u, const Grid& f, double tol, int max_iters = 500000,
                  int check_interval = 25,
                  RbgsVariant variant = RbgsVariant::Naive,
                  GpuTransferTiming* timing = nullptr);

// Run exactly `iters` red-black sweeps (no residual checks). For timing.
void rbgs_fixed_iters(Grid& u, const Grid& f, int iters, RbgsVariant variant);

// Time `iters` RBGS sweeps on device with CUDA events. Returns average
// milliseconds per full red+black iteration (device time only, after warm-up).
float rbgs_ms_per_iteration(Grid& u, const Grid& f, int iters,
                            RbgsVariant variant);

}  // namespace poisson::gpu
