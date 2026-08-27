#pragma once

// Device-side RBGS entry points for in-device solvers (e.g. multigrid).
// These launch kernels only — no host<->device copies and no synchronization.

#include "rbgs_gpu.hpp"

namespace poisson::gpu {

// One red-black sweep on device buffers (red kernel then black kernel).
// Does NOT call cudaDeviceSynchronize — callers that need the result on the
// host must sync themselves.
void device_rbgs_sweep(double* u, const double* f, int nx, int ny, double dx,
                       double dy, RbgsVariant variant = RbgsVariant::Naive);

// Run `iters` red-black sweeps on device buffers (no sync, no residual check).
void device_rbgs_iters(double* u, const double* f, int nx, int ny, double dx,
                       double dy, int iters,
                       RbgsVariant variant = RbgsVariant::Naive);

}  // namespace poisson::gpu
