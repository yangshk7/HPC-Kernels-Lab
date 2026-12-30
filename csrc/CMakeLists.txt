cmake_minimum_required(VERSION 3.24)
project(hpc_kernels_csrc LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(HPC_KERNELS_ENABLE_CUDA "Enable CUDA C++20 kernel targets when nvcc is available" OFF)

if(HPC_KERNELS_ENABLE_CUDA)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)

    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        # Ampere (A100: 80), Ada (RTX 4090: 89), Hopper (H100: 90)
        set(CMAKE_CUDA_ARCHITECTURES "80;89;90")
    endif()

    set(HPC_KERNELS_COMMON_CUDA_SOURCES
        common/tiled_gemm.cu
        common/fused_softmax.cu
        common/fused_rope_swiglu.cu
        common/int8_gemm.cu
        common/paged_attention.cu
        common/fp8_gemm.cu
        common/flash_decoding.cu
    )

    set(HPC_KERNELS_DIFF_SAR_CUDA_SOURCES
        diff_sar/fused_keys_cubic.cu
        diff_sar/fused_bp.cu
        diff_sar/weighted_laplacian.cu
    )

    add_library(hpc_kernels_common_cuda STATIC ${HPC_KERNELS_COMMON_CUDA_SOURCES})
    set_target_properties(hpc_kernels_common_cuda PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
        POSITION_INDEPENDENT_CODE ON
    )
    target_compile_options(hpc_kernels_common_cuda PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr -lineinfo>
    )

    add_library(hpc_kernels_diff_sar_cuda STATIC ${HPC_KERNELS_DIFF_SAR_CUDA_SOURCES})
    set_target_properties(hpc_kernels_diff_sar_cuda PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
        POSITION_INDEPENDENT_CODE ON
    )
    target_compile_options(hpc_kernels_diff_sar_cuda PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr -lineinfo>
    )

    add_library(hpc_kernels_cuda INTERFACE)
    target_link_libraries(hpc_kernels_cuda INTERFACE
        hpc_kernels_common_cuda
        hpc_kernels_diff_sar_cuda
    )

    message(STATUS "CUDA enabled for HPC-Kernels-Lab targets: hpc_kernels_common_cuda, hpc_kernels_diff_sar_cuda.")
else()
    message(STATUS "Building in CPU-only/skeleton mode (set -DHPC_KERNELS_ENABLE_CUDA=ON on GPU hosts).")
endif()
