cmake_minimum_required(VERSION 3.20)

project(pagemold_torch_allocator LANGUAGES CXX)

add_library(pagemold_torch_allocator SHARED
  src/pagemold_torch_allocator.cc
)

target_compile_features(pagemold_torch_allocator PUBLIC cxx_std_17)

target_include_directories(pagemold_torch_allocator
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
  PRIVATE
    ${CMAKE_SOURCE_DIR}/pagemold/include
    ${CMAKE_SOURCE_DIR}/pagemold/src
)

if(PAGEMOLD_BACKEND STREQUAL "CUDA")
  find_package(CUDAToolkit REQUIRED)
  target_include_directories(pagemold_torch_allocator PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
endif()

if(TARGET umd)
  target_link_libraries(pagemold_torch_allocator PUBLIC pagemold_core umd)
elseif(TARGET pagemold_core)
  target_link_libraries(pagemold_torch_allocator PUBLIC pagemold_core)
endif()
