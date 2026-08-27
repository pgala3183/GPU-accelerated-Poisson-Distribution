#pragma once

// RAII wrapper for a Grid-equivalent field living in CUDA device memory.

#include <cstddef>

#include "grid.hpp"

namespace poisson::gpu {

class CudaGrid {
public:
    // Allocate device storage matching host geometry; contents are uninitialized
    // until copy_from_host() or zero().
    explicit CudaGrid(int nx, int ny, double dx, double dy);

    // Allocate and upload a host Grid.
    explicit CudaGrid(const Grid& host);

    ~CudaGrid();

    CudaGrid(const CudaGrid&) = delete;
    CudaGrid& operator=(const CudaGrid&) = delete;

    CudaGrid(CudaGrid&& other) noexcept;
    CudaGrid& operator=(CudaGrid&& other) noexcept;

    int nx() const { return nx_; }
    int ny() const { return ny_; }
    double dx() const { return dx_; }
    double dy() const { return dy_; }
    std::size_t size() const {
        return static_cast<std::size_t>(nx_) * static_cast<std::size_t>(ny_);
    }
    std::size_t bytes() const { return size() * sizeof(double); }

    double* data() { return d_data_; }
    const double* data() const { return d_data_; }

    void copy_from_host(const Grid& host);
    void copy_to_host(Grid& host) const;
    void zero();

private:
    int nx_ = 0;
    int ny_ = 0;
    double dx_ = 0.0;
    double dy_ = 0.0;
    double* d_data_ = nullptr;

    void allocate();
    void free_device();
};

}  // namespace poisson::gpu
