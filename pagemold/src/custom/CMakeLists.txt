if(PAGEMOLD_BACKEND STREQUAL "CUDA")
  # Existing CUDA kernel build
  enable_language(CUDA)
  add_library(pagemold_custom STATIC
    ${CMAKE_CURRENT_SOURCE_DIR}/primitives_kernels.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/transpose.cu
  )
  # Use BUILD_INTERFACE so the source path is only used at build time,
  # not propagated into the install export (which would be non-portable).
  target_include_directories(pagemold_custom PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
    $<INSTALL_INTERFACE:include>
  )
  target_link_libraries(pagemold_custom PRIVATE CUDA::cudart)
  install(TARGETS pagemold_custom EXPORT PageMoldTargets DESTINATION lib)

elseif(PAGEMOLD_BACKEND STREQUAL "HIP")
  find_package(hip REQUIRED)

  # Ensure HIP language is enabled for .hip compilation
  enable_language(HIP)

  # HIP kernels compiled with hipcc
  add_library(pagemold_custom_hip STATIC
    ${CMAKE_CURRENT_SOURCE_DIR}/primitives_kernels.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/transpose.hip
  )
  # Use BUILD_INTERFACE so the source path is only used at build time.
  target_include_directories(pagemold_custom_hip PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
    $<INSTALL_INTERFACE:include>
  )
  target_compile_definitions(pagemold_custom_hip PRIVATE PAGEMOLD_USE_HIP)
  target_link_libraries(pagemold_custom_hip PRIVATE hip::device)

  # Tell CMake to compile .hip files with hipcc
  set_source_files_properties(
    ${CMAKE_CURRENT_SOURCE_DIR}/primitives_kernels.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/transpose.hip
    PROPERTIES LANGUAGE HIP
  )

  install(TARGETS pagemold_custom_hip EXPORT PageMoldTargets DESTINATION lib)
endif()
