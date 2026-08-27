#pragma once

#include "grid.hpp"

namespace poisson::gpu {

// Outcome of a GPU iterative solve (mirrors the CPU SolverResult fields).
struct SolverResult {
    int iterations = 0;
    double residual = 0.0;
    bool converged = false;
};

// Optional breakdown of PCIe vs compute time (milliseconds).
// h2d/d2h cover the initial upload and final download only; residual-check
// copies inside the iteration loop are counted under compute_ms.
struct GpuTransferTiming {
    double h2d_ms = 0.0;
    double d2h_ms = 0.0;
    double compute_ms = 0.0;
};

// Naive Jacobi on the GPU: one CUDA thread per grid point, global memory only
// (no shared-memory tiling — correctness baseline for later optimized kernels).
//
// Residual is evaluated on the host every `check_interval` iterations (default
// 25). If `timing` is non-null, it is filled with H2D / compute / D2H ms.
SolverResult jacobi(Grid& u, const Grid& f, double tol, int max_iters = 500000,
                    int check_interval = 25, GpuTransferTiming* timing = nullptr);

// Launch `iters` Jacobi sweeps with no residual checks. Used for throughput
// timing comparisons against the CPU.
void jacobi_fixed_iters(Grid& u, const Grid& f, int iters);

}  // namespace poisson::gpu
