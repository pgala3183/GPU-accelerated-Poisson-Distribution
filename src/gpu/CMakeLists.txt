# CUDA solver executable.
add_executable(gpu_solver
    main.cu)

target_link_libraries(gpu_solver PRIVATE common)

set_target_properties(gpu_solver PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON)
