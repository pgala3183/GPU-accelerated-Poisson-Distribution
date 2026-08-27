# CUDA solver library (device Grid + Jacobi + RBGS + multigrid) and demo.
add_library(gpu_solvers STATIC
    cuda_grid.cu
    jacobi_kernel.cu
    rbgs_kernel.cu
    multigrid_gpu.cu)

target_include_directories(gpu_solvers PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(gpu_solvers PUBLIC common)

set_target_properties(gpu_solvers PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    POSITION_INDEPENDENT_CODE ON)

# Demo / first-look timing executable.
add_executable(gpu_solver
    main.cu)

target_link_libraries(gpu_solver PRIVATE gpu_solvers cpu_solvers)

set_target_properties(gpu_solver PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON)
