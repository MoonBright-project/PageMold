find_package(CUDAToolkit REQUIRED)

set(_MALLOC_TARGETS
  malloc_breakdown
  malloc_small_pool_latency
  map_contig_breakdown
  map_flush_batch
)

foreach(tgt IN LISTS _MALLOC_TARGETS)
  add_executable(${tgt} ${tgt}.cu)
  target_include_directories(${tgt} PRIVATE
    ${PROJECT_SOURCE_DIR}/pagemold/include
    ${PROJECT_SOURCE_DIR}/pagemold/src
    ${PROJECT_SOURCE_DIR}/pagemold/src/core
    ${CUDAToolkit_INCLUDE_DIRS}
  )
  target_link_libraries(${tgt} PRIVATE pagemold_core CUDA::cudart CUDA::cuda_driver)
endforeach()
