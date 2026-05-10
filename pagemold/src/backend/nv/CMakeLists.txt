include_directories(
  ${CMAKE_CURRENT_SOURCE_DIR}
)

find_package(CUDAToolkit REQUIRED)
set(PAGEMOLD_NVGPU_DIR
  ${PROJECT_SOURCE_DIR}/kmd/nvgpu/open-gpu-kernel-modules
)
set(NVGPU_UVM_DIR
  ${PAGEMOLD_NVGPU_DIR}/kernel-open/nvidia-uvm
)
set(NVGPU_COMMON_INC_DIR
  ${PAGEMOLD_NVGPU_DIR}/kernel-open/common/inc
)
set(NVGPU_SDK_INC_DIR
  ${PAGEMOLD_NVGPU_DIR}/src/common/sdk/nvidia/inc
)
set(NVGPU_NVESCAPE_INC_DIR
  ${PAGEMOLD_NVGPU_DIR}/src/nvidia/arch/nvalloc/unix/include
)
add_library(hal SHARED
  ${CMAKE_CURRENT_SOURCE_DIR}/hal.cc
)
target_include_directories(hal PRIVATE
  ${CUDAToolkit_INCLUDE_DIRS}
  ${NVGPU_UVM_DIR}
  ${NVGPU_COMMON_INC_DIR}
  ${NVGPU_SDK_INC_DIR}
  ${NVGPU_NVESCAPE_INC_DIR}
)
target_link_libraries(hal PRIVATE pagemold_logger)
install(TARGETS hal EXPORT PageMoldTargets DESTINATION lib)

add_library(umd SHARED
  ${CMAKE_CURRENT_SOURCE_DIR}/umd.cc
  ${CMAKE_CURRENT_SOURCE_DIR}/transfer.cc
)
target_include_directories(umd PRIVATE
  ${CUDAToolkit_INCLUDE_DIRS}
  ${NVGPU_UVM_DIR}
  ${NVGPU_COMMON_INC_DIR}
  ${NVGPU_SDK_INC_DIR}
  ${NVGPU_NVESCAPE_INC_DIR}
)
target_link_libraries(umd PRIVATE pagemold_logger pagemold_trace hal pagemold_custom CUDA::cuda_driver CUDA::cudart)
install(TARGETS umd EXPORT PageMoldTargets DESTINATION lib)

add_library(pagemold_wrapper_cu SHARED
  ${PROJECT_SOURCE_DIR}/pagemold/src/wrapper_cu.cc
)
target_include_directories(pagemold_wrapper_cu PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
target_link_libraries(pagemold_wrapper_cu PRIVATE pagemold_core umd CUDA::cuda_driver CUDA::cudart)
set_target_properties(pagemold_wrapper_cu PROPERTIES
  OUTPUT_NAME "pagemold_cuda"
  SOVERSION 1
)
install(TARGETS pagemold_wrapper_cu EXPORT PageMoldTargets DESTINATION lib)

# add_library(ipc SHARED
#   ${CMAKE_CURRENT_SOURCE_DIR}/ipc.cc
# )
