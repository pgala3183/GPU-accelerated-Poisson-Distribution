#include "rbgs_gpu.hpp"
#include "rbgs_device.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>

#include <cuda_runtime.h>

#include "cuda_grid.hpp"

namespace poisson::gpu {
namespace {

void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " +
                                 cudaGetErrorString(err));
    }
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
// Naive RBGS — global memory, strided colour indexing
//
// Alternative (not used): one thread per grid point + early-exit on wrong
// colour. That wastes ~50% of threads (idle lanes in every warp). Instead we
// index threads only over the active colour:
//
//   j       = 1 + (blockIdx.y * blockDim.y + threadIdx.y)   // interior row
//   i_half  = blockIdx.x * blockDim.x + threadIdx.x         // packed column
//   istart  = 2 - ((j + color) & 1)   // first interior i of this colour in row j
//   i       = istart + 2 * i_half
//
// So each thread maps to a unique (i,j) with (i+j)%2 == color, and almost no
// thread is launched for the inactive colour.
// ---------------------------------------------------------------------------

__global__ void rbgs_naive_colour_kernel(double* __restrict__ u,
                                         const double* __restrict__ f, int nx,
                                         int ny, double idx2, double idy2,
                                         double inv_diag, int color) {
    const int j = 1 + static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    const int i_half = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int istart = 2 - ((j + color) & 1);
    const int i = istart + 2 * i_half;

    if (j < ny - 1 && i >= 1 && i < nx - 1) {
        const int idx = j * nx + i;
        u[idx] = (idx2 * (u[idx - 1] + u[idx + 1]) +
                  idy2 * (u[idx - nx] + u[idx + nx]) + f[idx]) *
                 inv_diag;
    }
}

void launch_rbgs_naive_colour(double* u, const double* f, int nx, int ny,
                              double idx2, double idy2, double inv_diag,
                              int color) {
    // Packed columns: at most ceil((nx-2)/2) active i's per row, plus a little
    // slack so both parities are covered → (nx - 1) / 2 is a safe upper bound.
    const int n_half = (nx - 1) / 2;
    const int n_int_y = ny - 2;
    if (n_half <= 0 || n_int_y <= 0) return;

    dim3 block(16, 16);
    dim3 grid((n_half + block.x - 1) / block.x,
              (n_int_y + block.y - 1) / block.y);
    rbgs_naive_colour_kernel<<<grid, block>>>(u, f, nx, ny, idx2, idy2,
                                              inv_diag, color);
    check_cuda(cudaGetLastError(), "rbgs_naive_colour_kernel launch");
}

void launch_rbgs_naive_sweep(double* u, const double* f, int nx, int ny,
                             double idx2, double idy2, double inv_diag) {
    launch_rbgs_naive_colour(u, f, nx, ny, idx2, idy2, inv_diag, /*red=*/0);
    launch_rbgs_naive_colour(u, f, nx, ny, idx2, idy2, inv_diag, /*black=*/1);
}

// ---------------------------------------------------------------------------
// Shared-memory tiled RBGS
//
// Each colour is its own kernel launch so every halo load sees the latest
// global values (a fused red-then-black kernel would read *stale* reds from
// neighbouring blocks' halos — not true RBGS). The shared-memory win is that
// within a block, the 5-point stencil hits shared instead of global.
//
// Why early-exit for colour here (not strided)? Cooperative halo fills want a
// dense rectangular thread block matching the tile. After the load + sync,
// only threads whose (i+j) matches `color` perform the update.
// ---------------------------------------------------------------------------

constexpr int kTile = 16;
// Shared tile is (kTile+2) x (kTile+2): owned cells plus a 1-wide halo.
// +1 column padding reduces shared-memory bank conflicts on 32-bank GPUs.
constexpr int kSharedStride = kTile + 2 + 1;

__global__ void rbgs_shared_colour_kernel(double* __restrict__ u,
                                          const double* __restrict__ f, int nx,
                                          int ny, double idx2, double idy2,
                                          double inv_diag, int color) {
    // ---- Global coordinates of the cell this thread *owns* ----------------
    // Block (bx, by) owns the rectangle of interior points starting at:
    //   i0 = 1 + bx * TILE
    //   j0 = 1 + by * TILE
    // Thread (tx, ty) owns (i0 + tx, j0 + ty), if that point is still interior.
    const int tx = static_cast<int>(threadIdx.x);
    const int ty = static_cast<int>(threadIdx.y);
    const int i0 = 1 + static_cast<int>(blockIdx.x) * kTile;
    const int j0 = 1 + static_cast<int>(blockIdx.y) * kTile;
    const int i = i0 + tx;
    const int j = j0 + ty;

    // ---- Shared-memory layout ---------------------------------------------
    //
    //   shared[sy][sx], with sx,sy in [0, TILE+1]
    //
    //   owned cell (tx,ty)  lives at  shared[ty+1][tx+1]
    //   left  neighbour of owned cell: shared[ty+1][tx  ]
    //   right neighbour:               shared[ty+1][tx+2]
    //   below neighbour:               shared[ty  ][tx+1]
    //   above neighbour:               shared[ty+2][tx+1]
    //
    // Halo cells hold values from global memory *outside* this block's owned
    // rectangle — including Dirichlet boundary values when the block sits
    // next to the domain edge. Corners are not loaded (5-point stencil).
    __shared__ double sh[kTile + 2][kSharedStride];

    const bool interior = (i >= 1 && i < nx - 1 && j >= 1 && j < ny - 1);

    // ---- Phase 1: cooperative load of owned cells -------------------------
    if (interior) {
        sh[ty + 1][tx + 1] = u[j * nx + i];
    }

    // ---- Phase 2: halo loads ----------------------------------------------
    // Edge threads pull the 1-cell halo. Using (tx+2)/(ty+2) — not a hard-coded
    // TILE+1 slot — means *partial* blocks at the domain boundary still place
    // the halo next to the last valid owned cell.
    //
    //   left  of owned (tx,ty): shared[ty+1][tx    ]
    //   right of owned (tx,ty): shared[ty+1][tx + 2]
    //   below of owned (tx,ty): shared[ty    ][tx+1]
    //   above of owned (tx,ty): shared[ty + 2][tx+1]
    //
    // i0/j0 start at 1, so i-1/j-1 stay in-bounds. Right/top halo may land on
    // the Dirichlet boundary (i+1==nx-1 etc.) — intentional.
    if (interior) {
        if (tx == 0) {
            sh[ty + 1][0] = u[j * nx + (i - 1)];
        }
        if (tx == kTile - 1 || i == nx - 2) {
            sh[ty + 1][tx + 2] = u[j * nx + (i + 1)];
        }
        if (ty == 0) {
            sh[0][tx + 1] = u[(j - 1) * nx + i];
        }
        if (ty == kTile - 1 || j == ny - 2) {
            sh[ty + 2][tx + 1] = u[(j + 1) * nx + i];
        }
    }

    __syncthreads();

    // ---- Phase 3: colour update from shared neighbours -------------------
    if (interior && ((i + j) & 1) == color) {
        const double left = sh[ty + 1][tx];
        const double right = sh[ty + 1][tx + 2];
        const double down = sh[ty][tx + 1];
        const double up = sh[ty + 2][tx + 1];
        const int idx = j * nx + i;
        u[idx] = (idx2 * (left + right) + idy2 * (down + up) + f[idx]) *
                 inv_diag;
    }
}

void launch_rbgs_shared_colour(double* u, const double* f, int nx, int ny,
                               double idx2, double idy2, double inv_diag,
                               int color) {
    const int n_int_x = nx - 2;
    const int n_int_y = ny - 2;
    if (n_int_x <= 0 || n_int_y <= 0) return;

    dim3 block(kTile, kTile);
    dim3 grid((n_int_x + kTile - 1) / kTile, (n_int_y + kTile - 1) / kTile);
    rbgs_shared_colour_kernel<<<grid, block>>>(u, f, nx, ny, idx2, idy2,
                                               inv_diag, color);
    check_cuda(cudaGetLastError(), "rbgs_shared_colour_kernel launch");
}

void launch_rbgs_shared_sweep(double* u, const double* f, int nx, int ny,
                              double idx2, double idy2, double inv_diag) {
    launch_rbgs_shared_colour(u, f, nx, ny, idx2, idy2, inv_diag, /*red=*/0);
    launch_rbgs_shared_colour(u, f, nx, ny, idx2, idy2, inv_diag, /*black=*/1);
}

void launch_rbgs_sweep(double* u, const double* f, int nx, int ny, double idx2,
                       double idy2, double inv_diag, RbgsVariant variant) {
    if (variant == RbgsVariant::SharedMemory) {
        launch_rbgs_shared_sweep(u, f, nx, ny, idx2, idy2, inv_diag);
    } else {
        launch_rbgs_naive_sweep(u, f, nx, ny, idx2, idy2, inv_diag);
    }
}

}  // namespace

void device_rbgs_sweep(double* u, const double* f, int nx, int ny, double dx,
                       double dy, RbgsVariant variant) {
    const double idx2 = 1.0 / (dx * dx);
    const double idy2 = 1.0 / (dy * dy);
    const double inv_diag = 1.0 / (2.0 * (idx2 + idy2));
    launch_rbgs_sweep(u, f, nx, ny, idx2, idy2, inv_diag, variant);
}

void device_rbgs_iters(double* u, const double* f, int nx, int ny, double dx,
                       double dy, int iters, RbgsVariant variant) {
    for (int s = 0; s < iters; ++s) {
        device_rbgs_sweep(u, f, nx, ny, dx, dy, variant);
    }
}

SolverResult rbgs(Grid& u, const Grid& f, double tol, int max_iters,
                  int check_interval, RbgsVariant variant,
                  GpuTransferTiming* timing) {
    if (u.nx != f.nx || u.ny != f.ny) {
        throw std::runtime_error("gpu::rbgs: u/f size mismatch");
    }
    if (check_interval < 1) check_interval = 1;

    const int nx = u.nx;
    const int ny = u.ny;
    const double idx2 = 1.0 / (u.dx * u.dx);
    const double idy2 = 1.0 / (u.dy * u.dy);
    const double inv_diag = 1.0 / (2.0 * (idx2 + idy2));

    using Clock = std::chrono::steady_clock;
    const auto ms = [](Clock::time_point a, Clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };

    CudaGrid d_u(nx, ny, u.dx, u.dy);
    CudaGrid d_f(nx, ny, f.dx, f.dy);

    const auto t_h0 = Clock::now();
    d_u.copy_from_host(u);
    d_f.copy_from_host(f);
    const auto t_h1 = Clock::now();

    int iter = 0;
    double res = residual_l2_norm_host(u, f);
    Grid host_u = u;

    const auto t_c0 = Clock::now();
    while (res > tol && iter < max_iters) {
        const int steps = std::min(check_interval, max_iters - iter);
        for (int s = 0; s < steps; ++s) {
            launch_rbgs_sweep(d_u.data(), d_f.data(), nx, ny, idx2, idy2,
                              inv_diag, variant);
        }
        check_cuda(cudaDeviceSynchronize(), "rbgs sync");
        iter += steps;
        d_u.copy_to_host(host_u);
        res = residual_l2_norm_host(host_u, f);
    }
    check_cuda(cudaDeviceSynchronize(), "rbgs compute sync");
    const auto t_c1 = Clock::now();

    const auto t_d0 = Clock::now();
    d_u.copy_to_host(u);
    const auto t_d1 = Clock::now();

    if (timing != nullptr) {
        timing->h2d_ms = ms(t_h0, t_h1);
        timing->compute_ms = ms(t_c0, t_c1);
        timing->d2h_ms = ms(t_d0, t_d1);
    }
    return {iter, res, res <= tol};
}

void rbgs_fixed_iters(Grid& u, const Grid& f, int iters, RbgsVariant variant) {
    if (u.nx != f.nx || u.ny != f.ny) {
        throw std::runtime_error("gpu::rbgs_fixed_iters: u/f size mismatch");
    }

    const int nx = u.nx;
    const int ny = u.ny;
    const double idx2 = 1.0 / (u.dx * u.dx);
    const double idy2 = 1.0 / (u.dy * u.dy);
    const double inv_diag = 1.0 / (2.0 * (idx2 + idy2));

    CudaGrid d_u(u);
    CudaGrid d_f(f);

    for (int s = 0; s < iters; ++s) {
        launch_rbgs_sweep(d_u.data(), d_f.data(), nx, ny, idx2, idy2, inv_diag,
                          variant);
    }
    check_cuda(cudaDeviceSynchronize(), "rbgs_fixed_iters sync");
    d_u.copy_to_host(u);
}

float rbgs_ms_per_iteration(Grid& u, const Grid& f, int iters,
                            RbgsVariant variant) {
    if (iters <= 0) return 0.0f;
    if (u.nx != f.nx || u.ny != f.ny) {
        throw std::runtime_error("gpu::rbgs_ms_per_iteration: size mismatch");
    }

    const int nx = u.nx;
    const int ny = u.ny;
    const double idx2 = 1.0 / (u.dx * u.dx);
    const double idy2 = 1.0 / (u.dy * u.dy);
    const double inv_diag = 1.0 / (2.0 * (idx2 + idy2));

    CudaGrid d_u(u);
    CudaGrid d_f(f);

    // Warm-up so JIT / cache effects don't pollute the timed region.
    for (int s = 0; s < 10; ++s) {
        launch_rbgs_sweep(d_u.data(), d_f.data(), nx, ny, idx2, idy2, inv_diag,
                          variant);
    }
    check_cuda(cudaDeviceSynchronize(), "rbgs warm-up sync");

    cudaEvent_t start, stop;
    check_cuda(cudaEventCreate(&start), "cudaEventCreate(start)");
    check_cuda(cudaEventCreate(&stop), "cudaEventCreate(stop)");

    check_cuda(cudaEventRecord(start), "cudaEventRecord(start)");
    for (int s = 0; s < iters; ++s) {
        launch_rbgs_sweep(d_u.data(), d_f.data(), nx, ny, idx2, idy2, inv_diag,
                          variant);
    }
    check_cuda(cudaEventRecord(stop), "cudaEventRecord(stop)");
    check_cuda(cudaEventSynchronize(stop), "cudaEventSynchronize(stop)");

    float total_ms = 0.0f;
    check_cuda(cudaEventElapsedTime(&total_ms, start, stop),
               "cudaEventElapsedTime");
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    d_u.copy_to_host(u);
    return total_ms / static_cast<float>(iters);
}

}  // namespace poisson::gpu
