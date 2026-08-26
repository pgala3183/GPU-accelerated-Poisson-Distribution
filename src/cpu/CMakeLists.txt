# CPU solver executable (OpenMP-accelerated once implemented).
add_executable(cpu_solver
    main.cpp)

target_link_libraries(cpu_solver PRIVATE common)

if(OpenMP_CXX_FOUND)
    target_link_libraries(cpu_solver PRIVATE OpenMP::OpenMP_CXX)
else()
    message(WARNING "OpenMP not found; cpu_solver will build without OpenMP.")
endif()
