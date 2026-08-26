# Standalone benchmarking harness.
add_executable(benchmark
    main.cpp)

target_link_libraries(benchmark PRIVATE common)

if(OpenMP_CXX_FOUND)
    target_link_libraries(benchmark PRIVATE OpenMP::OpenMP_CXX)
endif()
