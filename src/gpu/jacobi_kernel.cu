#include "jacobi_gpu.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>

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

// Host-side residual L2 norm over interior points (same definition as the CPU
// solver). Used for the infrequent convergence checks so we avoid a device
// reduction every iteration.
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

// Naive Jacobi: each thread owns one (i, j) point and reads neighbours from
// global memory only.
__global__ void jacobi_kernel(const double* __restrict__ u,
                              double* __restrict__ unew,
                              const double* __restrict__ f, int nx, int ny,
                              double idx2, double idy2, double inv_diag) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= 1 && i < nx - 1 && j >= 1 && j < ny - 1) {
        const int idx = j * nx + i;
        unew[idx] = (idx2 * (u[idx - 1] + u[idx + 1]) +
                     idy2 * (u[idx - nx] + u[idx + nx]) + f[idx]) *
                    inv_diag;
    }
}

void launch_jacobi(const double* u, double* unew, const double* f, int nx,
                   int ny, double idx2, double idy2, double inv_diag) {
    // Cover the full grid (including boundaries); the kernel no-ops on edges.
    dim3 block(16, 16);
    dim3 grid((nx + block.x - 1) / block.x, (ny + block.y - 1) / block.y);
    jacobi_kernel<<<grid, block>>>(u, unew, f, nx, ny, idx2, idy2, inv_diag);
    check_cuda(cudaGetLastError(), "jacobi_kernel launch");
}

}  // namespace

SolverResult jacobi(Grid& u, const Grid& f, double tol, int max_iters,
                    int check_interval, GpuTransferTiming* timing) {
    if (u.nx != f.nx || u.ny != f.ny) {
        throw std::runtime_error("gpu::jacobi: u/f size mismatch");
    }
    if (check_interval < 1) {
        check_interval = 1;
    }

    const int nx = u.nx;
    const int ny = u.ny;
    const double idx2 = 1.0 / (u.dx * u.dx);
    const double idy2 = 1.0 / (u.dy * u.dy);
    const double inv_diag = 1.0 / (2.0 * (idx2 + idy2));

    using Clock = std::chrono::steady_clock;
    const auto ms = [](Clock::time_point a, Clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };

    // Allocate first, then time the H2D copies separately.
    CudaGrid d_u(nx, ny, u.dx, u.dy);
    CudaGrid d_next(nx, ny, u.dx, u.dy);
    CudaGrid d_f(nx, ny, f.dx, f.dy);

    const auto t_h0 = Clock::now();
    d_u.copy_from_host(u);
    d_next.copy_from_host(u);
    d_f.copy_from_host(f);
    const auto t_h1 = Clock::now();

    int iter = 0;
    double res = residual_l2_norm_host(u, f);
    Grid host_u = u;

    const auto t_c0 = Clock::now();
    while (res > tol && iter < max_iters) {
        const int steps = std::min(check_interval, max_iters - iter);
        for (int s = 0; s < steps; ++s) {
            launch_jacobi(d_u.data(), d_next.data(), d_f.data(), nx, ny, idx2,
                          idy2, inv_diag);
            std::swap(d_u, d_next);
        }
        check_cuda(cudaDeviceSynchronize(), "jacobi sync");
        iter += steps;
        d_u.copy_to_host(host_u);  // residual-check D2H counted as compute
        res = residual_l2_norm_host(host_u, f);
    }
    check_cuda(cudaDeviceSynchronize(), "jacobi compute sync");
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

void jacobi_fixed_iters(Grid& u, const Grid& f, int iters) {
    if (u.nx != f.nx || u.ny != f.ny) {
        throw std::runtime_error("gpu::jacobi_fixed_iters: u/f size mismatch");
    }

    const int nx = u.nx;
    const int ny = u.ny;
    const double idx2 = 1.0 / (u.dx * u.dx);
    const double idy2 = 1.0 / (u.dy * u.dy);
    const double inv_diag = 1.0 / (2.0 * (idx2 + idy2));

    CudaGrid d_u(u);
    CudaGrid d_next(u);
    CudaGrid d_f(f);

    for (int s = 0; s < iters; ++s) {
        launch_jacobi(d_u.data(), d_next.data(), d_f.data(), nx, ny, idx2, idy2,
                      inv_diag);
        std::swap(d_u, d_next);
    }
    check_cuda(cudaDeviceSynchronize(), "jacobi_fixed_iters sync");
    d_u.copy_to_host(u);
}

}  // namespace poisson::gpu
