enable_language(CUDA)
find_package(CUDAToolkit REQUIRED)

add_executable(test_nv_osdi_core_malloc
  test_core_malloc.cu
)
target_include_directories(test_nv_osdi_core_malloc PRIVATE ${PROJECT_SOURCE_DIR}/pagemold/include)
target_include_directories(test_nv_osdi_core_malloc PRIVATE ${PROJECT_SOURCE_DIR}/pagemold/src/core)
target_include_directories(test_nv_osdi_core_malloc PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
target_link_libraries(test_nv_osdi_core_malloc PRIVATE pagemold_core CUDA::cudart CUDA::cuda_driver)
add_test(NAME test_nv_osdi_core_malloc COMMAND test_nv_osdi_core_malloc)
set_tests_properties(test_nv_osdi_core_malloc PROPERTIES LABELS "nv;osdi;core;smoke" SKIP_RETURN_CODE 77)

add_executable(test_nv_osdi_core_malloc_small_pool
  test_core_malloc_small_pool.cu
)
target_include_directories(test_nv_osdi_core_malloc_small_pool PRIVATE ${PROJECT_SOURCE_DIR}/pagemold/include)
target_include_directories(test_nv_osdi_core_malloc_small_pool PRIVATE ${PROJECT_SOURCE_DIR}/pagemold/src/core)
target_include_directories(test_nv_osdi_core_malloc_small_pool PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
target_link_libraries(test_nv_osdi_core_malloc_small_pool PRIVATE pagemold_core CUDA::cudart CUDA::cuda_driver)
add_test(NAME test_nv_osdi_core_malloc_small_pool COMMAND test_nv_osdi_core_malloc_small_pool)
set_tests_properties(test_nv_osdi_core_malloc_small_pool PROPERTIES LABELS "nv;osdi;core;smallpool;smoke" SKIP_RETURN_CODE 77)

add_executable(test_nv_osdi_core_memcreate_contig
  test_core_memcreate_contig.cu
)
target_include_directories(test_nv_osdi_core_memcreate_contig PRIVATE ${PROJECT_SOURCE_DIR}/pagemold/include)
target_include_directories(test_nv_osdi_core_memcreate_contig PRIVATE ${PROJECT_SOURCE_DIR}/pagemold/src/core)
target_include_directories(test_nv_osdi_core_memcreate_contig PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
target_link_libraries(test_nv_osdi_core_memcreate_contig PRIVATE pagemold_core CUDA::cudart CUDA::cuda_driver)
add_test(NAME test_nv_osdi_core_memcreate_contig COMMAND test_nv_osdi_core_memcreate_contig)
set_tests_properties(test_nv_osdi_core_memcreate_contig PROPERTIES LABELS "nv;osdi;core;contig;smoke" SKIP_RETURN_CODE 77)

add_executable(test_nv_osdi_page_geometry
  test_osdi_page_geometry.cu
)
target_include_directories(test_nv_osdi_page_geometry PRIVATE ${PROJECT_SOURCE_DIR}/pagemold/src)
target_link_libraries(test_nv_osdi_page_geometry PRIVATE CUDA::cudart)
add_test(NAME test_nv_osdi_page_geometry COMMAND test_nv_osdi_page_geometry)
set_tests_properties(test_nv_osdi_page_geometry PROPERTIES LABELS "nv;osdi;core;smoke")

function(add_nv_osdi_core_test target_name source_file)
  add_executable(${target_name} ${source_file})
  target_include_directories(${target_name} PRIVATE ${PROJECT_SOURCE_DIR}/pagemold/include)
  target_include_directories(${target_name} PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
  target_link_libraries(${target_name} PRIVATE umd pagemold_custom CUDA::cudart CUDA::cuda_driver)
  add_test(NAME ${target_name} COMMAND ${target_name})
  set_tests_properties(${target_name} PROPERTIES LABELS "nv;osdi;core" SKIP_RETURN_CODE 77)
endfunction()

add_nv_osdi_core_test(test_nv_osdi_umd_map_2mb_fast test_osdi_umd_map_2mb_fast.cu)
add_nv_osdi_core_test(test_nv_osdi_umd_memcopy_raw test_osdi_umd_memcopy_raw.cu)
add_nv_osdi_core_test(test_nv_osdi_umd_map_contig_raw test_osdi_umd_map_contig_raw.cu)
add_nv_osdi_core_test(test_nv_osdi_umd_cross_sem_bridge test_osdi_umd_cross_sem_bridge.cu)
add_nv_osdi_core_test(test_nv_osdi_umd_map_multi_2mb test_osdi_umd_map_multi_2mb.cu)
add_nv_osdi_core_test(test_nv_osdi_umd_export_user_pgt test_osdi_umd_export_user_pgt.cu)
add_nv_osdi_core_test(test_nv_osdi_umd_export_user_pgt_alignment test_osdi_umd_export_user_pgt_alignment.cu)

set_tests_properties(test_nv_osdi_umd_map_multi_2mb PROPERTIES SKIP_RETURN_CODE 77)
