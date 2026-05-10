enable_language(CUDA)
find_package(CUDAToolkit REQUIRED)

function(add_nv_osdi_wrapper_test target_name source_file)
  add_executable(${target_name} ${source_file})
  target_include_directories(${target_name} PRIVATE ${PROJECT_SOURCE_DIR}/pagemold/include)
  target_include_directories(${target_name} PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
  target_link_libraries(${target_name} PRIVATE umd pagemold_custom CUDA::cudart CUDA::cuda_driver)
  add_test(NAME ${target_name} COMMAND ${target_name})
  set_tests_properties(${target_name} PROPERTIES LABELS "nv;osdi;wrapper")
endfunction()

add_nv_osdi_wrapper_test(test_nv_osdi_wrapper_cumem_map_setaccess test_osdi_wrapper_cumem_map_setaccess.cu)
add_nv_osdi_wrapper_test(test_nv_osdi_wrapper_cumem_map_setaccess_multi test_osdi_wrapper_cumem_map_setaccess_multi.cu)
add_nv_osdi_wrapper_test(test_nv_osdi_wrapper_cumem_unmap_not_mapped test_osdi_wrapper_cumem_unmap_not_mapped.cu)
add_nv_osdi_wrapper_test(test_nv_osdi_wrapper_cumem_create_subset test_osdi_wrapper_cumem_create_subset.cu)

set_tests_properties(
  test_nv_osdi_wrapper_cumem_map_setaccess
  test_nv_osdi_wrapper_cumem_map_setaccess_multi
  test_nv_osdi_wrapper_cumem_unmap_not_mapped
  test_nv_osdi_wrapper_cumem_create_subset
  PROPERTIES
    ENVIRONMENT "LD_PRELOAD=$<TARGET_FILE:pagemold_wrapper_cu>"
)
