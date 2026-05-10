include(FetchContent)

FetchContent_Declare(
    spdlog
    GIT_REPOSITORY https://github.com/gabime/spdlog.git
    GIT_TAG        v1.12.0
)

FetchContent_MakeAvailable(spdlog)
find_package(Threads REQUIRED)

add_library(pagemold_logger logger.cc)
target_include_directories(pagemold_logger PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
  $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/pagemold>
  $<INSTALL_INTERFACE:include>
)
target_link_libraries(pagemold_logger PRIVATE spdlog::spdlog Threads::Threads)
install(TARGETS pagemold_logger EXPORT PageMoldTargets DESTINATION lib)

if(TARGET spdlog)
  install(TARGETS spdlog EXPORT PageMoldTargets DESTINATION lib)
endif()
if(TARGET spdlog_header_only)
  install(TARGETS spdlog_header_only EXPORT PageMoldTargets DESTINATION lib)
endif()
