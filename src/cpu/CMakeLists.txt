# CPU solver library (Jacobi + Gauss-Seidel) and demo executable.
add_library(cpu_solvers STATIC
    solver.cpp
    jacobi.cpp
    gauss_seidel.cpp
    multigrid.cpp)

target_include_directories(cpu_solvers PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(cpu_solvers PUBLIC common)

# Relaxed floating-point + wide SIMD let the compiler vectorize the stencil
# sweeps and residual reductions.
if(MSVC)
    target_compile_options(cpu_solvers PRIVATE /fp:fast /arch:AVX2)
else()
    target_compile_options(cpu_solvers PRIVATE -ffast-math -march=native)
endif()

if(OpenMP_CXX_FOUND)
    target_link_libraries(cpu_solvers PUBLIC OpenMP::OpenMP_CXX)
else()
    message(WARNING "OpenMP not found; CPU solvers will build without OpenMP.")
endif()

# Demo executable.
add_executable(cpu_solver
    main.cpp)

target_link_libraries(cpu_solver PRIVATE cpu_solvers)
