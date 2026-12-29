cmake_minimum_required(VERSION 3.24)
project(hpc_kernels_csrc LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(HPC_KERNELS_ENABLE_CUDA "Enable CUDA C++20 kernel targets when nvcc is available" OFF)

if(HPC_KERNELS_ENABLE_CUDA)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    message(STATUS "CUDA enabled for HPC-Kernels-Lab native extensions.")
else()
    message(STATUS "Building in CPU-only/skeleton mode (set -DHPC_KERNELS_ENABLE_CUDA=ON on GPU hosts).")
endif()
