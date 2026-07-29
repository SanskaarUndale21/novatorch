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
    # "native" builds only for the GPU in this machine, which keeps compile
    # times down. Pass -DCMAKE_CUDA_ARCHITECTURES="75;80;86;89;90" for a
    # portable build.
    set(CMAKE_CUDA_ARCHITECTURES native)
endif()

# -----------------------------------------------------------------------
# Find packages
# -----------------------------------------------------------------------
find_package(CUDAToolkit REQUIRED)
find_package(Python3     REQUIRED COMPONENTS Interpreter Development)

# pybind11: prefer the copy installed in the active interpreter, then any
# system package, and only fetch it as a last resort.
if(NOT DEFINED pybind11_DIR)
    execute_process(
        COMMAND "${Python3_EXECUTABLE}" -m pybind11 --cmakedir
        OUTPUT_VARIABLE _pybind11_dir
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
        RESULT_VARIABLE _pybind11_result)
    if(_pybind11_result EQUAL 0 AND EXISTS "${_pybind11_dir}")
        set(pybind11_DIR "${_pybind11_dir}")
        message(STATUS "Using pybind11 from ${pybind11_DIR}")
    endif()
endif()

find_package(pybind11 CONFIG QUIET)
if(NOT pybind11_FOUND)
    message(STATUS "pybind11 not found, fetching it")
    include(FetchContent)
    FetchContent_Declare(
        pybind11
        GIT_REPOSITORY https://github.com/pybind/pybind11.git
        GIT_TAG        v2.13.6   # earlier tags do not configure under CMake 4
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
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --expt-relaxed-constexpr --expt-extended-lambda -lineinfo")

if(NOT MSVC)
    set(CMAKE_CXX_FLAGS_RELEASE  "-O3 -march=native")
    set(CMAKE_CUDA_FLAGS_RELEASE "-O3")
    set(CMAKE_CUDA_FLAGS_DEBUG   "-G -g")
endif()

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
    core/ops.cu
    core/functional.cu
    nn/optimizers/optimizer.cu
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
