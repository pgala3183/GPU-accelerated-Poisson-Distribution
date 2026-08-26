#include <cstdio>

#include <cuda_runtime.h>

#include "grid.hpp"

// GPU solver entry point (skeleton — no solver logic yet).
int main() {
    int device_count = 0;
    cudaError_t err = cudaGetDeviceCount(&device_count);
    if (err != cudaSuccess) {
        std::printf("gpu_solver skeleton (%s), cudaGetDeviceCount failed: %s\n",
                    poisson::version(), cudaGetErrorString(err));
        return 0;
    }
    std::printf("gpu_solver skeleton (%s), CUDA devices: %d\n",
                poisson::version(), device_count);
    return 0;
}
