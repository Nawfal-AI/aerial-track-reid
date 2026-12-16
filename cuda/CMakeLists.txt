cmake_minimum_required(VERSION 3.18)
project(edge_preprocess LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)

# CPU reference, always built. Tests load it through ctypes.
add_library(lb_cpu SHARED preprocess_cpu.cpp)
set_target_properties(lb_cpu PROPERTIES POSITION_INDEPENDENT_CODE ON)

# GPU parts, built only when a CUDA toolkit is found.
include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
  enable_language(CUDA)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)  # on Jetson Orin this resolves to 87
  endif()
  add_executable(bench_preprocess bench_preprocess.cu preprocess.cu)
else()
  message(STATUS "No CUDA compiler found: building only the CPU reference")
endif()
