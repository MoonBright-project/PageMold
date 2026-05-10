find_package(CUDAToolkit REQUIRED)

set(_MICRO_TARGETS
  reserve_latency
  create_latency
  map_latency
  unmap_latency
  map_multi_gpu
  map_multi_gpu_sweep
  malloc_latency
  tlb_flush_latency
)

foreach(tgt IN LISTS _MICRO_TARGETS)
  add_executable(${tgt} ${tgt}.cu)
  target_include_directories(${tgt} PRIVATE
    ${PROJECT_SOURCE_DIR}/pagemold/include
    ${PROJECT_SOURCE_DIR}/pagemold/src
    ${PROJECT_SOURCE_DIR}/pagemold/src/core
    ${CUDAToolkit_INCLUDE_DIRS}
  )
endforeach()

foreach(tgt IN ITEMS create_latency map_latency unmap_latency map_multi_gpu map_multi_gpu_sweep malloc_latency)
  target_link_libraries(${tgt} PRIVATE pagemold_core umd CUDA::cudart CUDA::cuda_driver)
endforeach()

target_link_libraries(reserve_latency PRIVATE umd CUDA::cudart CUDA::cuda_driver)
target_link_libraries(tlb_flush_latency PRIVATE pagemold_core hal CUDA::cuda_driver CUDA::cudart)
