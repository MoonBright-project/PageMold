find_package(CUDAToolkit REQUIRED)

# --- LD_PRELOAD interceptor shared library ---
add_library(cuda_malloc_intercept SHARED
  intercept/cuda_malloc_intercept.cpp
)
target_include_directories(cuda_malloc_intercept PRIVATE
  ${CUDAToolkit_INCLUDE_DIRS}
)
target_link_libraries(cuda_malloc_intercept PRIVATE
  dl
  CUDA::cudart
  CUDA::cuda_driver
)
set_target_properties(cuda_malloc_intercept PROPERTIES
  PREFIX "lib"
  OUTPUT_NAME "cuda_malloc_intercept"
)

# --- Replay benchmark ---
add_executable(malloc_replay replay/malloc_replay.cu)
target_include_directories(malloc_replay PRIVATE
  ${PROJECT_SOURCE_DIR}/pagemold/include
  ${PROJECT_SOURCE_DIR}/pagemold/src
  ${PROJECT_SOURCE_DIR}/pagemold/src/core
  ${CUDAToolkit_INCLUDE_DIRS}
)
target_link_libraries(malloc_replay PRIVATE
  pagemold_core umd CUDA::cudart CUDA::cuda_driver
)
