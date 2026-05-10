find_package(CUDAToolkit REQUIRED)

set(_ASYNC_TARGETS
  async_dual_stream
  async_thread_stress
  async_fragmentation_stress
  async_small_pool_latency
)

foreach(tgt IN LISTS _ASYNC_TARGETS)
  add_executable(${tgt} ${tgt}.cu)
  target_include_directories(${tgt} PRIVATE
    ${PROJECT_SOURCE_DIR}/pagemold/include
    ${PROJECT_SOURCE_DIR}/pagemold/src
    ${PROJECT_SOURCE_DIR}/pagemold/src/core
    ${CUDAToolkit_INCLUDE_DIRS}
  )
  target_link_libraries(${tgt} PRIVATE pagemold_core CUDA::cudart CUDA::cuda_driver)
endforeach()

target_link_libraries(async_fragmentation_stress PRIVATE pagemold_custom)
