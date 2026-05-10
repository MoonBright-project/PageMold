find_package(hip REQUIRED)
enable_language(HIP)

add_library(umd SHARED
  ${CMAKE_CURRENT_SOURCE_DIR}/umd.cc
  ${CMAKE_CURRENT_SOURCE_DIR}/hal.cc
  ${CMAKE_CURRENT_SOURCE_DIR}/uvm.cc
)

target_include_directories(umd PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/../../src   # MoonBright ROCm headers (moon_common.h etc.)
)
target_compile_definitions(umd PRIVATE PAGEMOLD_USE_HIP)
# Use hip::host for compilation (these are pure .cc files, no device code).
# But since we link pagemold_custom_hip (a HIP static library with device code),
# we must use hipcc as the linker — otherwise --hip-link / --offload-arch flags
# propagated by the HIP static lib will be rejected by the plain c++ linker.
set_target_properties(umd PROPERTIES LINKER_LANGUAGE HIP)
target_link_libraries(umd PRIVATE
  pagemold_logger
  pagemold_custom_hip
  hip::host
  drm
  drm_amdgpu
)
install(TARGETS umd EXPORT PageMoldTargets DESTINATION lib)

add_library(pagemold_wrapper_hip SHARED
  ${PROJECT_SOURCE_DIR}/pagemold/src/wrapper_hip.cc
)
target_compile_definitions(pagemold_wrapper_hip PRIVATE PAGEMOLD_USE_HIP)
# wrapper also transitively links umd → pagemold_custom_hip, so needs HIP linker.
set_target_properties(pagemold_wrapper_hip PROPERTIES LINKER_LANGUAGE HIP)
target_link_libraries(pagemold_wrapper_hip PRIVATE
  umd
  pagemold_logger
  pagemold_core
  hip::host
)
set_target_properties(pagemold_wrapper_hip PROPERTIES
  OUTPUT_NAME "pagemold_hip"
  SOVERSION 1
)
install(TARGETS pagemold_wrapper_hip EXPORT PageMoldTargets DESTINATION lib)
