add_library(pagemold_trace STATIC
  ${CMAKE_CURRENT_SOURCE_DIR}/allocator/trace.cc
)
target_include_directories(pagemold_trace PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
  $<INSTALL_INTERFACE:include>
)

add_library(pagemold_core STATIC
  ${CMAKE_CURRENT_SOURCE_DIR}/malloc.cc
  ${CMAKE_CURRENT_SOURCE_DIR}/malloc_async.cc
  ${CMAKE_CURRENT_SOURCE_DIR}/allocator/allocator_core.cc
  ${CMAKE_CURRENT_SOURCE_DIR}/allocator/block_pool.cc
  ${CMAKE_CURRENT_SOURCE_DIR}/allocator/large_block_pool.cc
  ${CMAKE_CURRENT_SOURCE_DIR}/stream_ops.cc
  ${CMAKE_CURRENT_SOURCE_DIR}/vmm.cc
)

target_include_directories(pagemold_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
  $<INSTALL_INTERFACE:include>
)
if(PAGEMOLD_BACKEND STREQUAL "CUDA")
  find_package(CUDAToolkit REQUIRED)
  target_include_directories(pagemold_core PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
  target_link_libraries(pagemold_core PRIVATE umd pagemold_logger pagemold_trace)
elseif(PAGEMOLD_BACKEND STREQUAL "HIP")
  find_package(hip REQUIRED)
  target_link_libraries(pagemold_core PRIVATE umd pagemold_logger pagemold_trace hip::host)
endif()
install(TARGETS pagemold_core pagemold_trace EXPORT PageMoldTargets DESTINATION lib)
