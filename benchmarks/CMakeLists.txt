enable_language(CUDA)
find_package(CUDAToolkit REQUIRED)

add_subdirectory(async)
add_subdirectory(malloc)
add_subdirectory(osdi-artifact)
