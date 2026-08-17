cmake_minimum_required(VERSION 3.16)
project(simd_image_optimization LANGUAGES CXX)

if(MSVC)
    message(FATAL_ERROR "The submitted sources use GCC/Clang x86 intrinsic headers and flags.")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(variance_sse src/variance-sse/variance_sse.cpp)
target_compile_options(variance_sse PRIVATE -msse3)

find_package(OpenCV QUIET)
find_path(IPP_INCLUDE_DIR ipp.h)
find_library(IPP_CORE_LIBRARY ippcore)

if(OpenCV_FOUND)
    add_executable(edge_pipeline_sse src/edge-pipeline-sse/edge_pipeline_sse.cpp)
    target_compile_options(edge_pipeline_sse PRIVATE -msse3)
    target_link_libraries(edge_pipeline_sse PRIVATE ${OpenCV_LIBS})
    target_include_directories(edge_pipeline_sse PRIVATE ${OpenCV_INCLUDE_DIRS})
else()
    message(STATUS "OpenCV not found: image-processing targets will be limited.")
endif()

if(IPP_INCLUDE_DIR AND IPP_CORE_LIBRARY)
    add_library(project_timer src/common/Timer.cpp)
    target_include_directories(project_timer PUBLIC src/common ${IPP_INCLUDE_DIR})
    target_link_libraries(project_timer PUBLIC ${IPP_CORE_LIBRARY})

    add_executable(variance_avx src/variance-avx/variance_avx.cpp)
    target_compile_options(variance_avx PRIVATE -mavx)
    target_link_libraries(variance_avx PRIVATE project_timer)

    add_executable(neural_network_avx src/neural-network-avx/neural_network_avx.cpp)
    target_compile_options(neural_network_avx PRIVATE -mavx -mavx2 -mfma)
    target_link_libraries(neural_network_avx PRIVATE project_timer)

    if(OpenCV_FOUND)
        add_executable(watermark_avx src/watermark/watermark.cpp)
        target_compile_options(watermark_avx PRIVATE -mavx -mavx2)
        target_link_libraries(watermark_avx PRIVATE project_timer ${OpenCV_LIBS})
        target_include_directories(watermark_avx PRIVATE ${OpenCV_INCLUDE_DIRS})

        add_executable(edge_pipeline_avx src/edge-pipeline-avx/edge_pipeline_avx.cpp)
        target_compile_options(edge_pipeline_avx PRIVATE -mavx -mavx2 -mfma)
        target_link_libraries(edge_pipeline_avx PRIVATE project_timer ${OpenCV_LIBS})
        target_include_directories(edge_pipeline_avx PRIVATE ${OpenCV_INCLUDE_DIRS})
    endif()
else()
    message(STATUS "Intel IPP not found: Timer-based AVX targets will not be generated.")
endif()

