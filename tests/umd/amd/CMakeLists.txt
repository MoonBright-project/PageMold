enable_language(HIP)
find_package(hip REQUIRED)
find_library(DRM_LIB drm REQUIRED)

if(NOT CMAKE_HIP_ARCHITECTURES)
  set(CMAKE_HIP_ARCHITECTURES "gfx90a")
endif()

# Include directories for all AMD tests
set(AMD_TEST_INCLUDE_DIRS
  ${PROJECT_SOURCE_DIR}/pagemold/include
  ${PROJECT_SOURCE_DIR}/pagemold/src
  /usr/include/libdrm
)

# Common link libraries for AMD tests
set(AMD_TEST_LINK_LIBS umd hip::host)

# Helper function to add AMD UMD tests
function(add_amd_umd_test target_name source_file)
  add_executable(${target_name} ${source_file})
  target_include_directories(${target_name} PRIVATE ${AMD_TEST_INCLUDE_DIRS})
  target_compile_definitions(${target_name} PRIVATE PAGEMOLD_USE_HIP)
  target_link_libraries(${target_name} PRIVATE ${AMD_TEST_LINK_LIBS})
  add_test(NAME ${target_name} COMMAND ${target_name})
  set_tests_properties(${target_name} PROPERTIES LABELS "amd;osdi;core" SKIP_RETURN_CODE 77)
endfunction()

# Helper function for tests that need custom HIP kernels
function(add_amd_umd_kernel_test target_name source_file)
  add_executable(${target_name} ${source_file})
  set_source_files_properties(${source_file} PROPERTIES LANGUAGE HIP)
  set_target_properties(${target_name} PROPERTIES HIP_ARCHITECTURES "${CMAKE_HIP_ARCHITECTURES}")
  target_include_directories(${target_name} PRIVATE ${AMD_TEST_INCLUDE_DIRS})
  target_compile_definitions(${target_name} PRIVATE PAGEMOLD_USE_HIP)
  target_link_libraries(${target_name} PRIVATE ${AMD_TEST_LINK_LIBS} hip::device pagemold_custom_hip ${DRM_LIB})
  add_test(NAME ${target_name} COMMAND ${target_name})
  set_tests_properties(${target_name} PROPERTIES LABELS "amd;osdi;core" SKIP_RETURN_CODE 77)
endfunction()

# Basic UMD tests
add_amd_umd_test(test_amd_umd_address_reserve test_amd_umd_address_reserve.cpp)
add_amd_umd_test(test_amd_umd_mem_create_pfn test_amd_umd_mem_create_pfn.cpp)
add_amd_umd_test(test_amd_umd_export_user_pgt test_amd_umd_export_user_pgt.cpp)
add_amd_umd_kernel_test(test_amd_umd_map_2mb_fast test_amd_umd_map_2mb_fast.cpp)
add_amd_umd_kernel_test(test_amd_umd_map_multi_2mb test_amd_umd_map_multi_2mb.cpp)
add_amd_umd_kernel_test(test_amd_umd_memcopy_raw test_amd_umd_memcopy_raw.cpp)
add_amd_umd_kernel_test(test_amd_umd_map_async test_amd_umd_map_async.cpp)
add_amd_umd_test(test_amd_umd_mem_create_contig test_amd_umd_mem_create_contig.cpp)
add_amd_umd_kernel_test(test_amd_umd_map_contig_raw test_amd_umd_map_contig_raw.cpp)
add_amd_umd_test(test_amd_umd_page_geometry test_amd_umd_page_geometry.cpp)
add_amd_umd_test(test_amd_umd_error_handling test_amd_umd_error_handling.cpp)
add_amd_umd_kernel_test(test_amd_umd_tlb_flush test_amd_umd_tlb_flush.cpp)
add_amd_umd_kernel_test(test_amd_umd_flat_gpgt test_amd_umd_flat_gpgt.hip)

add_executable(diag_amd_canonical_leaf_compare diag_amd_canonical_leaf_compare.cpp)
set_source_files_properties(diag_amd_canonical_leaf_compare.cpp PROPERTIES LANGUAGE HIP)
set_target_properties(diag_amd_canonical_leaf_compare PROPERTIES HIP_ARCHITECTURES "${CMAKE_HIP_ARCHITECTURES}")
target_include_directories(diag_amd_canonical_leaf_compare PRIVATE ${AMD_TEST_INCLUDE_DIRS})
target_compile_definitions(diag_amd_canonical_leaf_compare PRIVATE PAGEMOLD_USE_HIP)
target_link_libraries(diag_amd_canonical_leaf_compare PRIVATE ${AMD_TEST_LINK_LIBS} hip::device pagemold_custom_hip ${DRM_LIB})

add_executable(diag_amd_leaf_level3_layout diag_amd_leaf_level3_layout.cpp)
set_source_files_properties(diag_amd_leaf_level3_layout.cpp PROPERTIES LANGUAGE HIP)
set_target_properties(diag_amd_leaf_level3_layout PROPERTIES HIP_ARCHITECTURES "${CMAKE_HIP_ARCHITECTURES}")
target_include_directories(diag_amd_leaf_level3_layout PRIVATE ${AMD_TEST_INCLUDE_DIRS})
target_compile_definitions(diag_amd_leaf_level3_layout PRIVATE PAGEMOLD_USE_HIP)
target_link_libraries(diag_amd_leaf_level3_layout PRIVATE ${AMD_TEST_LINK_LIBS} hip::device pagemold_custom_hip ${DRM_LIB})
