message(STATUS "==========================================================")
message(STATUS "               PageMold Build Configuration               ")
message(STATUS "==========================================================")
message(STATUS "  Backend       : ${PAGEMOLD_BACKEND}")
message(STATUS "  Build Type    : ${CMAKE_BUILD_TYPE}")
message(STATUS "  GPU Arch      : ${PAGEMOLD_GPU_ARCH}")
message(STATUS "==========================================================")

# =============================================================================
# Global Configuration Options
# =============================================================================
# The user MUST choose a backend. We default to CUDA if not specified, 
# but it is better to be explicit: cmake -DPAGEMOLD_BACKEND=HIP ..
set(PAGEMOLD_BACKEND "CUDA" CACHE STRING "Target GPU Backend: CUDA or HIP")
set_property(CACHE PAGEMOLD_BACKEND PROPERTY STRINGS "CUDA" "HIP")

# Target Architecture.
# CUDA may use "native" when available, but HIP on this machine should avoid
# compiler-time auto-detection because CMake's HIP probe may inject
# `--offload-arch=native` before device detection is available.
# User can still override explicitly, e.g.:
#   -DPAGEMOLD_GPU_ARCH=86
#   -DPAGEMOLD_GPU_ARCH=gfx90a
set(PAGEMOLD_GPU_ARCH "native" CACHE STRING "Target GPU Architecture (e.g., '80' for A100, 'gfx90a' for MI250)")

# Strict API-mode checks reject mixed raw/runtime-compatible calls.
option(PAGEMOLD_STRICT_MODE_CHECK "Enable strict raw/runtime-compatible API mixed-mode checks" ON)
if(PAGEMOLD_STRICT_MODE_CHECK)
    add_compile_definitions(PAGEMOLD_STRICT_MODE_CHECK=1)
else()
    add_compile_definitions(PAGEMOLD_STRICT_MODE_CHECK=0)
endif()


# Include directories (Global)
include_directories(
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${CMAKE_CURRENT_SOURCE_DIR}/logger"
)

if(PAGEMOLD_BACKEND STREQUAL "CUDA")
    # --- NVIDIA CUDA Configuration ---
    enable_language(CUDA)
    
    # Check if NVCC is actually working
    if(NOT CMAKE_CUDA_COMPILER)
        message(FATAL_ERROR "Selected backend is CUDA, but 'nvcc' was not found.")
    endif()

    # Set Architecture
    if(PAGEMOLD_GPU_ARCH STREQUAL "native")
        # Let CMake auto-detect if running on a GPU node
        set(CMAKE_CUDA_ARCHITECTURES "native")
    else()
        set(CMAKE_CUDA_ARCHITECTURES ${PAGEMOLD_GPU_ARCH})
    endif()

    find_package(CUDAToolkit REQUIRED)
    
    # Define a macro for code to detect backend
    add_compile_definitions(PAGEMOLD_USE_CUDA)
    
    # Set source directory for backend implementations
    set(BACKEND_SOURCE_DIR "${PROJECT_SOURCE_DIR}/src/backend/nv")
    
message(STATUS "  [Config] CUDA Toolkit found at: ${CUDAToolkit_LIBRARY_ROOT}")
message(STATUS "  [Config] Strict mode check: ${PAGEMOLD_STRICT_MODE_CHECK}")

elseif(PAGEMOLD_BACKEND STREQUAL "HIP")
    # --- AMD ROCm/HIP Configuration ---
    list(APPEND CMAKE_PREFIX_PATH /opt/rocm)

    # Never let HIP default back to "native" here. CMake's compiler check can
    # emit `--offload-arch=native` before the ROCm toolchain can discover a GPU,
    # which breaks configuration on headless or restricted environments.
    if(PAGEMOLD_GPU_ARCH STREQUAL "native")
        set(PAGEMOLD_GPU_ARCH "gfx90a" CACHE STRING "Target GPU Architecture (e.g., '80' for A100, 'gfx90a' for MI250)" FORCE)
        message(STATUS "  [Config] PAGEMOLD_GPU_ARCH=native is unsupported for HIP here; forcing gfx90a")
    endif()

    # Define a macro for code to detect backend
    add_compile_definitions(PAGEMOLD_USE_HIP)

    set(CMAKE_HIP_ARCHITECTURES "${PAGEMOLD_GPU_ARCH}" CACHE STRING "HIP architectures" FORCE)
    set(GPU_TARGETS "${PAGEMOLD_GPU_ARCH}" CACHE STRING "ROCm GPU targets" FORCE)
    set(PAGEMOLD_AMDGPU_UAPI_DIR
        "${PROJECT_SOURCE_DIR}/../ROCm/PageMold-ROCm-Backend/include/uapi"
        CACHE PATH "Path to the PageMold AMD driver UAPI headers")

    if(NOT EXISTS "${PAGEMOLD_AMDGPU_UAPI_DIR}/drm/amdgpu_drm.h")
        message(FATAL_ERROR
            "Selected backend is HIP, but the AMD driver UAPI header was not found at "
            "${PAGEMOLD_AMDGPU_UAPI_DIR}/drm/amdgpu_drm.h. "
            "Set -DPAGEMOLD_AMDGPU_UAPI_DIR=<PageMold-ROCm-Backend>/include/uapi.")
    endif()

    find_package(hip REQUIRED)

    set(BACKEND_SOURCE_DIR "${PROJECT_SOURCE_DIR}/src/backend/amd")
    
    message(STATUS "  [Config] HIP found. Version: ${hip_VERSION}")
    message(STATUS "  [Config] HIP arch forced to: ${CMAKE_HIP_ARCHITECTURES}")
    message(STATUS "  [Config] AMDGPU UAPI dir: ${PAGEMOLD_AMDGPU_UAPI_DIR}")
    message(STATUS "  [Config] Strict mode check: ${PAGEMOLD_STRICT_MODE_CHECK}")

else()
    message(FATAL_ERROR "Invalid PAGEMOLD_BACKEND specified: ${PAGEMOLD_BACKEND}. Use CUDA or HIP.")
endif()

add_subdirectory(src)
add_subdirectory(logger)

# Install headers
install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/include/"
        DESTINATION include
        FILES_MATCHING PATTERN "*.h")
install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/include/"
        DESTINATION include
        FILES_MATCHING PATTERN "*.hpp")

# Export CMake package
include(CMakePackageConfigHelpers)

set(PAGEMOLD_INSTALL_CMAKEDIR lib/cmake/PageMold)

install(EXPORT PageMoldTargets
        FILE PageMoldTargets.cmake
        NAMESPACE PageMold::
        DESTINATION ${PAGEMOLD_INSTALL_CMAKEDIR})

configure_package_config_file(
  "${PROJECT_SOURCE_DIR}/cmake/PageMoldConfig.cmake.in"
  "${CMAKE_CURRENT_BINARY_DIR}/PageMoldConfig.cmake"
  INSTALL_DESTINATION ${PAGEMOLD_INSTALL_CMAKEDIR}
)

write_basic_package_version_file(
  "${CMAKE_CURRENT_BINARY_DIR}/PageMoldConfigVersion.cmake"
  VERSION 1.0.0
  COMPATIBILITY AnyNewerVersion
)

install(FILES
  "${CMAKE_CURRENT_BINARY_DIR}/PageMoldConfig.cmake"
  "${CMAKE_CURRENT_BINARY_DIR}/PageMoldConfigVersion.cmake"
  DESTINATION ${PAGEMOLD_INSTALL_CMAKEDIR}
)
