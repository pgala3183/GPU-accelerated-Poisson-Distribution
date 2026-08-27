#include "multigrid_gpu.hpp"

#include <chrono>
#include <cmath>
#include <stdexcept>
#include <string>

#include <cuda_runtime.h>

#include "rbgs_device.hpp"

namespace poisson::gpu {
namespace {

void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " +
                                 cudaGetErrorString(err));
    }
}

constexpr int kCoarsestSize = 3;

// Coarsest level: fixed number of on-device RBGS sweeps.
//
// Why not copy to host and solve there?
//   The coarsest grid is 3x3 (one interior unknown). A PCIe round-trip costs
//   tens of microseconds; dozens of RBGS kernel launches on one point are
//   cheaper and keep a single code path with zero host logic in the V-cycle.
//   Matching the CPU's "iterate to 1e-12" is unnecessary — ~50 sweeps more
//   than saturates a 1-DOF problem.
constexpr int kDefaultCoarseRbgsIters = 50;

bool can_coarsen(int nx, int ny) {
    if (nx <= kCoarsestSize || ny <= kCoarsestSize) return false;
    return ((nx - 1) % 2 == 0) && ((ny - 1) % 2 == 0);
}

double residual_l2_norm_host(const Grid& u, const Grid& f) {
    const int nx = u.nx;
    const int ny = u.ny;
    const double idx2 = 1.0 / (u.dx * u.dx);
    const double idy2 = 1.0 / (u.dy * u.dy);
    const double diag = 2.0 * (idx2 + idy2);

    double sum = 0.0;
    for (int j = 1; j < ny - 1; ++j) {
        for (int i = 1; i < nx - 1; ++i) {
            const double au = diag * u(i, j) - idx2 * (u(i - 1, j) + u(i + 1, j)) -
                              idy2 * (u(i, j - 1) + u(i, j + 1));
            const double r = au - f(i, j);
            sum += r * r;
        }
    }
    const int n = (nx - 2) * (ny - 2);
    return std::sqrt(sum / n);
}

// ---------------------------------------------------------------------------
// Transfer / residual kernels (stay on device — no host round-trips)
// ---------------------------------------------------------------------------

__global__ void residual_kernel(const double* __restrict__ u,
                                const double* __restrict__ f,
                                double* __restrict__ r, int nx, int ny,
                                double idx2, double idy2) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= nx || j >= ny) return;

    const int idx = j * nx + i;
    if (i >= 1 && i < nx - 1 && j >= 1 && j < ny - 1) {
        const double diag = 2.0 * (idx2 + idy2);
        const double au = diag * u[idx] - idx2 * (u[idx - 1] + u[idx + 1]) -
                          idy2 * (u[idx - nx] + u[idx + nx]);
        r[idx] = f[idx] - au;
    } else {
        r[idx] = 0.0;
    }
}

__global__ void restrict_full_weighting_kernel(const double* __restrict__ fine,
                                               double* __restrict__ coarse,
                                               int ncx, int ncy, int nfx) {
    const int I = blockIdx.x * blockDim.x + threadIdx.x;
    const int J = blockIdx.y * blockDim.y + threadIdx.y;
    if (I >= ncx || J >= ncy) return;

    const int cidx = J * ncx + I;
    if (I >= 1 && I < ncx - 1 && J >= 1 && J < ncy - 1) {
        const int i = 2 * I;
        const int j = 2 * J;
        const int f = j * nfx + i;
        // Full-weighting 1/16 stencil (same as CPU).
        coarse[cidx] =
            0.0625 *
            (4.0 * fine[f] +
             2.0 * (fine[f - 1] + fine[f + 1] + fine[f - nfx] + fine[f + nfx]) +
             (fine[f - nfx - 1] + fine[f - nfx + 1] + fine[f + nfx - 1] +
              fine[f + nfx + 1]));
    } else {
        coarse[cidx] = 0.0;
    }
}

__global__ void prolongate_add_kernel(const double* __restrict__ coarse,
                                      double* __restrict__ fine, int nfx,
                                      int nfy, int ncx) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i < 1 || i >= nfx - 1 || j < 1 || j >= nfy - 1) return;

    const bool i_even = (i & 1) == 0;
    const bool j_even = (j & 1) == 0;
    double value;
    if (i_even && j_even) {
        value = coarse[(j / 2) * ncx + (i / 2)];
    } else if (!i_even && j_even) {
        value = 0.5 * (coarse[(j / 2) * ncx + ((i - 1) / 2)] +
                       coarse[(j / 2) * ncx + ((i + 1) / 2)]);
    } else if (i_even && !j_even) {
        value = 0.5 * (coarse[((j - 1) / 2) * ncx + (i / 2)] +
                       coarse[((j + 1) / 2) * ncx + (i / 2)]);
    } else {
        value = 0.25 * (coarse[((j - 1) / 2) * ncx + ((i - 1) / 2)] +
                        coarse[((j - 1) / 2) * ncx + ((i + 1) / 2)] +
                        coarse[((j + 1) / 2) * ncx + ((i - 1) / 2)] +
                        coarse[((j + 1) / 2) * ncx + ((i + 1) / 2)]);
    }
    fine[j * nfx + i] += value;
}

void launch_residual(const double* u, const double* f, double* r, int nx,
                     int ny, double dx, double dy) {
    const double idx2 = 1.0 / (dx * dx);
    const double idy2 = 1.0 / (dy * dy);
    dim3 block(16, 16);
    dim3 grid((nx + block.x - 1) / block.x, (ny + block.y - 1) / block.y);
    residual_kernel<<<grid, block>>>(u, f, r, nx, ny, idx2, idy2);
    check_cuda(cudaGetLastError(), "residual_kernel launch");
}

void launch_restrict(const double* fine, double* coarse, int ncx, int ncy,
                     int nfx) {
    dim3 block(16, 16);
    dim3 grid((ncx + block.x - 1) / block.x, (ncy + block.y - 1) / block.y);
    restrict_full_weighting_kernel<<<grid, block>>>(fine, coarse, ncx, ncy,
                                                    nfx);
    check_cuda(cudaGetLastError(), "restrict_full_weighting_kernel launch");
}

void launch_prolongate_add(const double* coarse, double* fine, int nfx, int nfy,
                           int ncx) {
    dim3 block(16, 16);
    dim3 grid((nfx + block.x - 1) / block.x, (nfy + block.y - 1) / block.y);
    prolongate_add_kernel<<<grid, block>>>(coarse, fine, nfx, nfy, ncx);
    check_cuda(cudaGetLastError(), "prolongate_add_kernel launch");
}

}  // namespace

MultigridGpu::MultigridGpu(int nx, int ny, int nu_pre, int nu_post,
                           RbgsVariant smoother)
    : nu_pre_(nu_pre),
      nu_post_(nu_post),
      smoother_(smoother),
      coarse_rbgs_iters_(kDefaultCoarseRbgsIters) {
    if (((nx - 1) & (nx - 2)) != 0 || ((ny - 1) & (ny - 2)) != 0) {
        // (n-1) must be a power of two for vertex-centered nesting.
        throw std::runtime_error(
            "MultigridGpu: nx-1 and ny-1 must be powers of two "
            "(use nx = 2^k + 1)");
    }

    int cx = nx;
    int cy = ny;
    while (true) {
        const double dx = 1.0 / (cx - 1);
        const double dy = 1.0 / (cy - 1);
        levels_.emplace_back(cx, cy, dx, dy);
        if (!can_coarsen(cx, cy)) break;
        cx = (cx - 1) / 2 + 1;
        cy = (cy - 1) / 2 + 1;
    }
}

std::vector<int> MultigridGpu::level_sizes() const {
    std::vector<int> sizes;
    sizes.reserve(levels_.size());
    for (const Level& level : levels_) {
        sizes.push_back(level.u.nx());
    }
    return sizes;
}

void MultigridGpu::v_cycle(int level) {
    Level& fine = levels_[level];
    const int coarsest = static_cast<int>(levels_.size()) - 1;

    // NOTE: no cudaDeviceSynchronize in this function. Kernels on the default
    // stream are ordered FIFO by the driver; each launch depends on prior
    // writes without an explicit host-side wait. Syncing here would stall the
    // CPU between every smoother/transfer for no correctness benefit.

    if (level == coarsest) {
        // On-device coarse solve: fixed RBGS sweeps (see kDefaultCoarseRbgsIters).
        device_rbgs_iters(fine.u.data(), fine.f.data(), fine.u.nx(),
                          fine.u.ny(), fine.u.dx(), fine.u.dy(),
                          coarse_rbgs_iters_, smoother_);
        return;
    }

    for (int s = 0; s < nu_pre_; ++s) {
        device_rbgs_sweep(fine.u.data(), fine.f.data(), fine.u.nx(),
                          fine.u.ny(), fine.u.dx(), fine.u.dy(), smoother_);
    }

    launch_residual(fine.u.data(), fine.f.data(), fine.r.data(), fine.u.nx(),
                    fine.u.ny(), fine.u.dx(), fine.u.dy());

    Level& coarse = levels_[level + 1];
    launch_restrict(fine.r.data(), coarse.f.data(), coarse.f.nx(),
                    coarse.f.ny(), fine.r.nx());

    // Zero the coarse correction. cudaMemset is asynchronous on the current
    // stream — subsequent kernels that read coarse.u see the zeros without a
    // host sync.
    check_cuda(cudaMemsetAsync(coarse.u.data(), 0, coarse.u.bytes()),
               "cudaMemsetAsync(coarse.u)");

    v_cycle(level + 1);

    launch_prolongate_add(coarse.u.data(), fine.u.data(), fine.u.nx(),
                          fine.u.ny(), coarse.u.nx());

    for (int s = 0; s < nu_post_; ++s) {
        device_rbgs_sweep(fine.u.data(), fine.f.data(), fine.u.nx(),
                          fine.u.ny(), fine.u.dx(), fine.u.dy(), smoother_);
    }
}

MultigridResult MultigridGpu::solve(Grid& u, const Grid& f, double tol,
                                    int max_cycles, GpuTransferTiming* timing) {
    if (u.nx != levels_[0].u.nx() || u.ny != levels_[0].u.ny() ||
        f.nx != u.nx || f.ny != u.ny) {
        throw std::runtime_error("MultigridGpu::solve: size mismatch");
    }

    using Clock = std::chrono::steady_clock;
    const auto ms = [](Clock::time_point a, Clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };

    // H2D uploads. cudaMemcpy default (sync) variant — HOST SYNC #1 and #2.
    // Why: the host Grid is the source of truth for the initial guess / RHS;
    // we must finish the copy before launching kernels that read these buffers.
    const auto t_h0 = Clock::now();
    levels_[0].u.copy_from_host(u);  // HOST SYNC (blocking H2D)
    levels_[0].f.copy_from_host(f);  // HOST SYNC (blocking H2D)
    const auto t_h1 = Clock::now();

    MultigridResult out;
    out.initial_residual = residual_l2_norm_host(u, f);

    double res = out.initial_residual;
    int cycle = 0;
    Grid host_u = u;  // scratch for residual checks

    const auto t_c0 = Clock::now();
    while (res > tol && cycle < max_cycles) {
        v_cycle(0);
        ++cycle;

        // HOST SYNC #3 (per V-cycle): cudaDeviceSynchronize + D2H.
        // Why: convergence is defined by a host-side residual L2 norm. We must
        // wait for the V-cycle's kernels to finish and bring u back before
        // reading it on the CPU. Syncing *only* here (not between kernels
        // inside v_cycle) is the intentional interview tradeoff — one sync per
        // outer iteration instead of dozens per V-cycle.
        // Residual-check D2H is counted under compute_ms (algorithm overhead).
        check_cuda(cudaDeviceSynchronize(),
                   "MultigridGpu::solve sync before residual check");
        levels_[0].u.copy_to_host(host_u);  // blocking D2H (also a sync point)
        res = residual_l2_norm_host(host_u, f);
    }
    check_cuda(cudaDeviceSynchronize(), "MultigridGpu::solve compute sync");
    const auto t_c1 = Clock::now();

    // HOST SYNC #4: final D2H of the solution for the caller.
    // Why: solve()'s contract returns the answer in the host Grid `u`.
    const auto t_d0 = Clock::now();
    levels_[0].u.copy_to_host(u);
    const auto t_d1 = Clock::now();

    if (timing != nullptr) {
        timing->h2d_ms = ms(t_h0, t_h1);
        timing->compute_ms = ms(t_c0, t_c1);
        timing->d2h_ms = ms(t_d0, t_d1);
    }

    out.cycles = cycle;
    out.residual = res;
    out.converged = res <= tol;
    if (cycle > 0 && out.initial_residual > 0.0) {
        out.convergence_factor =
            std::pow(res / out.initial_residual, 1.0 / cycle);
    }
    return out;
}

}  // namespace poisson::gpu
