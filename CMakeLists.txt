cmake_minimum_required(VERSION 3.16)
project(ascend_diffrast_c LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type" FORCE)
endif()

set(RUN_MODE "npu" CACHE STRING "Execution mode (npu)")
set(SOC_VERSION "Ascend910_9362" CACHE STRING "Ascend SoC version")
set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_HOME_PATH}" CACHE STRING "CANN root path")
option(BUILD_PYTHON_EXT "Build pybind11 + torch_npu Python extension" OFF)

include(${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/tikcpp/ascendc_kernel_cmake/ascendc.cmake)

ascendc_library(rasterize_kernels STATIC
    rasterize_kernel.cpp
    rasterize_simd_kernel.cpp
    rasterize_simd_binned_kernel.cpp
    rasterize_backward_kernel.cpp
    interpolate_simd_kernel.cpp
    antialias_simd_kernel.cpp
    antialias_sparse_kernel.cpp
    binning_lockfree_kernel.cpp
    texture_simd_kernel.cpp
    texture_texel_binned_kernel.cpp
    mipmap_area_kernel.cpp
    mipmap_area_backward_kernel.cpp
    trilinear_forward_kernel.cpp
    trilinear_backward_kernel.cpp
    trilinear_v04_postman_kernel.cpp
    trilinear_v04_forward_kernel.cpp
    trilinear_v04_backward_kernel.cpp
    trilinear_v05_kernel.cpp
    trilinear_v05_backward_kernel.cpp
    interpolate_v05_kernel.cpp
)
set_target_properties(rasterize_kernels PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_executable(diffrast_bench
    main.cpp
)

target_link_libraries(diffrast_bench PRIVATE
    rasterize_kernels
)

add_executable(bench_v02
    bench_v02.cpp
)

target_link_libraries(bench_v02 PRIVATE
    rasterize_kernels
)

# V03-NATIVE-01: an NPU benchmark that is prepared but must not be run without
# an owner-approved NPU allocation.
add_executable(bench_mipmap
    bench_mipmap.cpp
)

target_link_libraries(bench_mipmap PRIVATE
    rasterize_kernels
)

# Host-only deterministic planner tests. This target does not link CANN and
# does not launch a kernel.
add_executable(test_mipmap_plan
    tests/test_mipmap_plan.cpp
)

add_executable(test_trilinear_plan
    tests/test_trilinear_plan.cpp
)

add_executable(test_trilinear_v04_plan
    tests/test_trilinear_v04_plan.cpp
)

add_executable(test_v05_step1_plan
    tests/test_v05_step1_plan.cpp
)

# Host-only arithmetic check for shared v05 fraction/base indexing; no CANN deps.
add_executable(test_v07062_fraction
    tests/test_v07062_fraction.cpp
)

add_executable(test_trilinear_v04_cache_state
    tests/test_trilinear_v04_cache_state.cpp
)

if(BUILD_PYTHON_EXT)
    find_package(Python3 COMPONENTS Interpreter Development REQUIRED)

    # Extract exact PyTorch + torch_npu C++ ABI and paths from the active Python environment
    execute_process(
        COMMAND ${Python3_EXECUTABLE} -c "import torch, torch_npu, pybind11, os; print(int(torch._C._GLIBCXX_USE_CXX11_ABI)); print(os.path.dirname(torch.__file__)); print(os.path.dirname(torch_npu.__file__)); print(pybind11.get_cmake_dir())"
        OUTPUT_VARIABLE TORCH_NPU_INFO
        OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE TORCH_NPU_RES
    )
    if(NOT TORCH_NPU_RES EQUAL 0)
        message(FATAL_ERROR "Failed to query torch, torch_npu, pybind11 from ${Python3_EXECUTABLE}")
    endif()
    string(REPLACE "\n" ";" TORCH_NPU_LIST "${TORCH_NPU_INFO}")
    list(GET TORCH_NPU_LIST 0 CXX11_ABI)
    list(GET TORCH_NPU_LIST 1 TORCH_DIR)
    list(GET TORCH_NPU_LIST 2 TORCH_NPU_DIR)
    list(GET TORCH_NPU_LIST 3 PYBIND11_CMAKE_DIR)

    message(STATUS "PyTorch CXX11_ABI: ${CXX11_ABI}")
    message(STATUS "TORCH_DIR: ${TORCH_DIR}")
    message(STATUS "TORCH_NPU_DIR: ${TORCH_NPU_DIR}")

    list(APPEND CMAKE_PREFIX_PATH "${PYBIND11_CMAKE_DIR}")
    find_package(pybind11 CONFIG REQUIRED)

    pybind11_add_module(_ascend_diffrast_c MODULE
        python/ascend_diffrast_ext.cpp
    )
    target_compile_definitions(_ascend_diffrast_c PRIVATE
        _GLIBCXX_USE_CXX11_ABI=${CXX11_ABI}
    )
    target_include_directories(_ascend_diffrast_c PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}"
        "${TORCH_DIR}/include"
        "${TORCH_DIR}/include/torch/csrc/api/include"
        "${TORCH_NPU_DIR}/include"
    )

    set(_TORCH_NPU_LIBS
        "${TORCH_DIR}/lib/libtorch.so"
        "${TORCH_DIR}/lib/libtorch_cpu.so"
        "${TORCH_DIR}/lib/libtorch_python.so"
        "${TORCH_DIR}/lib/libc10.so"
        "${TORCH_NPU_DIR}/lib/libtorch_npu.so"
    )
    if(EXISTS "${TORCH_NPU_DIR}/lib/libc10_npu.so")
        list(APPEND _TORCH_NPU_LIBS "${TORCH_NPU_DIR}/lib/libc10_npu.so")
    endif()

    target_link_libraries(_ascend_diffrast_c PRIVATE
        rasterize_kernels
        ${_TORCH_NPU_LIBS}
    )
    set_target_properties(_ascend_diffrast_c PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/python/ascend_diffrast"
        BUILD_WITH_INSTALL_RPATH TRUE
        INSTALL_RPATH "$ORIGIN/../torch/lib;$ORIGIN/../torch_npu/lib"
    )
endif()
