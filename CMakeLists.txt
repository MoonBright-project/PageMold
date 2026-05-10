cmake_minimum_required(VERSION 3.18 FATAL_ERROR)

# Project declaration
project(PageMold 
    VERSION 1.0.0
    LANGUAGES CXX
)

# Build Type
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Choose the type of build." FORCE)
endif()

# C++ Standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON) # Required for shared libraries

# Common Compiler Flags
set(CMAKE_CXX_FLAGS_DEBUG "-O0 -g -Wall")
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")

# Add Subdirectories
add_subdirectory(pagemold) 

# Optional: Only build tests/benchmarks if requested
option(BUILD_TESTS "Build test suite" ON)
if(BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests) 
endif()

option(BUILD_BENCHMARKS "Build benchmark suite" OFF)
if(BUILD_BENCHMARKS)
    add_subdirectory(benchmarks)
endif()

option(BUILD_PYTORCH_INTEGRATION "Build PageMold PyTorch integration bridge" OFF)
if(BUILD_PYTORCH_INTEGRATION)
    add_subdirectory(workspace_expand/pytorch)
endif()

message(STATUS "PageMold configuration complete.")
