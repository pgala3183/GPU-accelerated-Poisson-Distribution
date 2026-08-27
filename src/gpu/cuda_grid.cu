#include "cuda_grid.hpp"

#include <stdexcept>
#include <string>
#include <utility>

#include <cuda_runtime.h>

namespace poisson::gpu {
namespace {

void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " +
                                 cudaGetErrorString(err));
    }
}

}  // namespace

void CudaGrid::allocate() {
    if (size() == 0) {
        d_data_ = nullptr;
        return;
    }
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_data_), bytes()),
               "cudaMalloc(CudaGrid)");
}

void CudaGrid::free_device() {
    if (d_data_ != nullptr) {
        cudaFree(d_data_);
        d_data_ = nullptr;
    }
}

CudaGrid::CudaGrid(int nx, int ny, double dx, double dy)
    : nx_(nx), ny_(ny), dx_(dx), dy_(dy), d_data_(nullptr) {
    allocate();
}

CudaGrid::CudaGrid(const Grid& host)
    : nx_(host.nx),
      ny_(host.ny),
      dx_(host.dx),
      dy_(host.dy),
      d_data_(nullptr) {
    allocate();
    copy_from_host(host);
}

CudaGrid::~CudaGrid() { free_device(); }

CudaGrid::CudaGrid(CudaGrid&& other) noexcept
    : nx_(other.nx_),
      ny_(other.ny_),
      dx_(other.dx_),
      dy_(other.dy_),
      d_data_(other.d_data_) {
    other.d_data_ = nullptr;
    other.nx_ = other.ny_ = 0;
}

CudaGrid& CudaGrid::operator=(CudaGrid&& other) noexcept {
    if (this != &other) {
        free_device();
        nx_ = other.nx_;
        ny_ = other.ny_;
        dx_ = other.dx_;
        dy_ = other.dy_;
        d_data_ = other.d_data_;
        other.d_data_ = nullptr;
        other.nx_ = other.ny_ = 0;
    }
    return *this;
}

void CudaGrid::copy_from_host(const Grid& host) {
    if (host.nx != nx_ || host.ny != ny_) {
        throw std::runtime_error("CudaGrid::copy_from_host: size mismatch");
    }
    check_cuda(cudaMemcpy(d_data_, host.data.data(), bytes(),
                          cudaMemcpyHostToDevice),
               "cudaMemcpy H2D");
}

void CudaGrid::copy_to_host(Grid& host) const {
    if (host.nx != nx_ || host.ny != ny_) {
        host = Grid(nx_, ny_, dx_, dy_);
    }
    check_cuda(cudaMemcpy(host.data.data(), d_data_, bytes(),
                          cudaMemcpyDeviceToHost),
               "cudaMemcpy D2H");
}

void CudaGrid::zero() {
    check_cuda(cudaMemset(d_data_, 0, bytes()), "cudaMemset(CudaGrid)");
}

}  // namespace poisson::gpu
