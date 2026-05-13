cmake_minimum_required(VERSION 3.20)
project(novatorch LANGUAGES CXX CUDA)

# -----------------------------------------------------------------------
# Standards
# -----------------------------------------------------------------------
set(CMAKE_CXX_STANDARD  17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# -----------------------------------------------------------------------
# CUDA architecture targets
# SM 7.0  = Volta  (V100)
# SM 7.5  = Turing (RTX 2080, T4)
# SM 8.0  = Ampere (A100)
# SM 8.6  = Ampere (RTX 3090)
# SM 8.9  = Ada    (RTX 4090)
# SM 9.0  = Hopper (H100)
# Change to match your GPU or use auto-detection below
# -----------------------------------------------------------------------
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    # Auto-detect: build for compute 75+ (Turing and newer)
    set(CMAKE_CUDA_ARCHITECTURES 75 80 86 89 90)
endif()

# -----------------------------------------------------------------------
# Find packages
# -----------------------------------------------------------------------
find_package(CUDAToolkit REQUIRED)
find_package(Python3     REQUIRED COMPONENTS Interpreter Development)

# pybind11 - try find_package first, fall back to fetch
find_package(pybind11 CONFIG QUIET)
if(NOT pybind11_FOUND)
    include(FetchContent)
    FetchContent_Declare(
        pybind11
        GIT_REPOSITORY https://github.com/pybind/pybind11.git
        GIT_TAG        v2.11.1
    )
    FetchContent_MakeAvailable(pybind11)
endif()

# Optional: NCCL for multi-GPU
find_library(NCCL_LIB nccl HINTS ${CUDAToolkit_LIBRARY_DIR} PATH_SUFFIXES lib64 lib)
if(NCCL_LIB)
    message(STATUS "NCCL found: ${NCCL_LIB}")
    add_compile_definitions(novatorch_NCCL)
endif()

# -----------------------------------------------------------------------
# Compiler flags
# -----------------------------------------------------------------------
set(CMAKE_CXX_FLAGS_RELEASE  "-O3 -march=native")
set(CMAKE_CUDA_FLAGS         "${CMAKE_CUDA_FLAGS} --expt-relaxed-constexpr --expt-extended-lambda -lineinfo")
set(CMAKE_CUDA_FLAGS_RELEASE "-O3")
set(CMAKE_CUDA_FLAGS_DEBUG   "-G -g")

if(MSVC)
    # CXX-only flags
    add_compile_options(
        $<$<COMPILE_LANGUAGE:CXX>:/O2>
        $<$<COMPILE_LANGUAGE:CXX>:/W3>
        $<$<COMPILE_LANGUAGE:CXX>:/wd4244>
        $<$<COMPILE_LANGUAGE:CXX>:/wd4267>
        $<$<COMPILE_LANGUAGE:CXX>:/Zc:preprocessor>
    )
    # Pass conforming preprocessor to CUDA host compiler too
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xcompiler=/Zc:preprocessor")
else()
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-Wall>
                        $<$<COMPILE_LANGUAGE:CXX>:-Wno-unused-function>)
endif()

# -----------------------------------------------------------------------
# Core CUDA library
# -----------------------------------------------------------------------
set(novatorch_cuda_SOURCES
    core/tensor.cu
    autograd/engine.cpp
)

add_library(novatorch_cuda STATIC ${novatorch_cuda_SOURCES})

target_include_directories(novatorch_cuda PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CUDAToolkit_INCLUDE_DIRS}
)

target_link_libraries(novatorch_cuda PUBLIC
    CUDA::cudart
    CUDA::curand
    CUDA::cublas
    CUDA::nvrtc
    cuda  # Driver API for JIT
)

set_target_properties(novatorch_cuda PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)

# -----------------------------------------------------------------------
# Python extension module (_novatorch_C)
# -----------------------------------------------------------------------
set_source_files_properties(bindings/python_bindings.cpp PROPERTIES LANGUAGE CUDA)

pybind11_add_module(_novatorch_C MODULE
    bindings/python_bindings.cpp
)

target_include_directories(_novatorch_C PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CUDAToolkit_INCLUDE_DIRS}
)

target_link_libraries(_novatorch_C PRIVATE
    novatorch_cuda
    CUDA::cudart
    CUDA::curand
    CUDA::cublas
    CUDA::nvrtc
    cuda
)

if(NCCL_LIB)
    target_link_libraries(_novatorch_C PRIVATE ${NCCL_LIB})
endif()

set_target_properties(_novatorch_C PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    LIBRARY_OUTPUT_DIRECTORY         ${CMAKE_CURRENT_SOURCE_DIR}/novatorch
    LIBRARY_OUTPUT_DIRECTORY_RELEASE ${CMAKE_CURRENT_SOURCE_DIR}/novatorch
    LIBRARY_OUTPUT_DIRECTORY_DEBUG   ${CMAKE_CURRENT_SOURCE_DIR}/novatorch
    RUNTIME_OUTPUT_DIRECTORY         ${CMAKE_CURRENT_SOURCE_DIR}/novatorch
    RUNTIME_OUTPUT_DIRECTORY_RELEASE ${CMAKE_CURRENT_SOURCE_DIR}/novatorch
    RUNTIME_OUTPUT_DIRECTORY_DEBUG   ${CMAKE_CURRENT_SOURCE_DIR}/novatorch
)

# -----------------------------------------------------------------------
# Tests executable
# -----------------------------------------------------------------------
add_executable(test_tensor
    tests/test_tensor_cpp.cpp
)

target_include_directories(test_tensor PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CUDAToolkit_INCLUDE_DIRS}
)

target_link_libraries(test_tensor PRIVATE
    novatorch_cuda
    CUDA::cudart
    CUDA::curand
    cuda
)

set_target_properties(test_tensor PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
)

# -----------------------------------------------------------------------
# Install rules
# -----------------------------------------------------------------------
install(TARGETS _novatorch_C
    LIBRARY DESTINATION novatorch
    RUNTIME DESTINATION novatorch
)

install(DIRECTORY novatorch/
    DESTINATION novatorch
    FILES_MATCHING PATTERN "*.py"
)

# -----------------------------------------------------------------------
# Print configuration summary
# -----------------------------------------------------------------------
message(STATUS "")
message(STATUS "==============================================================")
message(STATUS "  novatorch Configuration")
message(STATUS "==============================================================")
message(STATUS "  CUDA version:        ${CUDAToolkit_VERSION}")
message(STATUS "  CUDA architectures:  ${CMAKE_CUDA_ARCHITECTURES}")
message(STATUS "  Python:              ${Python3_VERSION} at ${Python3_EXECUTABLE}")
message(STATUS "  Build type:          ${CMAKE_BUILD_TYPE}")
message(STATUS "  NCCL:                ${NCCL_LIB}")
message(STATUS "==============================================================")
message(STATUS "")
