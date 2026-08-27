#pragma once

#include <vector>

#include "cuda_grid.hpp"
#include "grid.hpp"
#include "rbgs_gpu.hpp"

namespace poisson::gpu {

// Outcome of a GPU multigrid solve (same fields as the CPU MultigridResult).
struct MultigridResult {
    int cycles = 0;
    double residual = 0.0;
    double initial_residual = 0.0;
    bool converged = false;
    double convergence_factor = 0.0;
};

// Geometric multigrid V-cycle solver that keeps the entire hierarchy on the
// GPU. Restriction, prolongation, residual, and RBGS smoothers are CUDA
// kernels — no PCIe traffic between levels.
//
// Vertex-centered nesting requires (nx-1) and (ny-1) to be powers of two
// (nx = 2^k + 1), same as the CPU Multigrid.
class MultigridGpu {
public:
    MultigridGpu(int nx, int ny, int nu_pre = 2, int nu_post = 2,
                 RbgsVariant smoother = RbgsVariant::Naive);

    MultigridResult solve(Grid& u, const Grid& f, double tol,
                          int max_cycles = 100,
                          GpuTransferTiming* timing = nullptr);

    int num_levels() const { return static_cast<int>(levels_.size()); }
    std::vector<int> level_sizes() const;

private:
    // Host-side recursion that only *launches* kernels — no device sync inside.
    void v_cycle(int level);

    struct Level {
        CudaGrid u;
        CudaGrid f;
        CudaGrid r;

        Level(int nx, int ny, double dx, double dy)
            : u(nx, ny, dx, dy), f(nx, ny, dx, dy), r(nx, ny, dx, dy) {
            u.zero();
            f.zero();
            r.zero();
        }
    };

    std::vector<Level> levels_;
    int nu_pre_;
    int nu_post_;
    RbgsVariant smoother_;
    int coarse_rbgs_iters_;
};

}  // namespace poisson::gpu
