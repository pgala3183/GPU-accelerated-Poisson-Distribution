# Standalone benchmarking harness comparing all CPU/GPU solvers.
add_executable(benchmark
    main.cpp)

target_link_libraries(benchmark PRIVATE cpu_solvers gpu_solvers)

if(OpenMP_CXX_FOUND)
    target_link_libraries(benchmark PRIVATE OpenMP::OpenMP_CXX)
endif()

set_target_properties(benchmark PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON)
