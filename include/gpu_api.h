#ifndef GPU_API_H
#define GPU_API_H

#if HAVE_HIP

#define CHECK_GPU_ERROR(call) { \
    gpuError_t err = call; \
    if (err != gpuSuccess) { \
        fprintf(stderr, "GPU error in %s at line %d: %s\n", __FILE__, __LINE__, gpuGetErrorString(err)); \
        exit(EXIT_FAILURE); \
    } \
}

#define HAVE_GPU 1

#if defined(__HIP__)
    #include <hip/hip_runtime.h>
#else
    #include <hip/hip_runtime_api.h>
#endif

#if CCOB_LEGACY_ROCTX
    #include <roctracer/roctx.h>
#else
    #include <rocprofiler-sdk-roctx/roctx.h>
#endif

#define gpuError_t                 hipError_t
#define gpuSuccess                 hipSuccess
#define gpuErrorNotReady           hipErrorNotReady
#define gpuGetErrorString          hipGetErrorString
#define gpuPeekAtLastError         hipPeekAtLastError
#define gpuStream_t                hipStream_t
#define gpuStreamCreate            hipStreamCreate
#define gpuStreamDestroy           hipStreamDestroy
#define gpuEvent_t                 hipEvent_t
#define gpuEventCreate             hipEventCreate
#define gpuEventRecord             hipEventRecord
#define gpuEventQuery              hipEventQuery
#define gpuEventSynchronize        hipEventSynchronize
#define gpuEventElapsedTime        hipEventElapsedTime
#define gpuEventDestroy            hipEventDestroy
#define gpuDeviceProp              hipDeviceProp_t
#define gpuGetDeviceProperties     hipGetDeviceProperties
#define gpuGetDeviceCount          hipGetDeviceCount
#define gpuSetDevice               hipSetDevice
#define gpuDeviceSynchronize       hipDeviceSynchronize
#define gpuMemGetInfo              hipMemGetInfo
#define gpuMalloc                  hipMalloc
#define gpuFree                    hipFree
#define gpuMallocHost(ptr,size)    hipHostMalloc((ptr),(size),0)
#define gpuFreeHost                hipHostFree
#define gpuMemcpy                  hipMemcpy
#define gpuMemcpyHostToDevice      hipMemcpyHostToDevice
#define gpuMemset                  hipMemset
#define gpuRangePush               roctxRangePushA
#define gpuRangePop                roctxRangePop
#define gpuStreamSynchronize(stream) hipStreamSynchronize(stream)

#elif HAVE_CUDA

#define HAVE_GPU 1

#include <cuda_runtime.h>
#include <nvtx3/nvToolsExt.h>

#define gpuError_t                 cudaError_t
#define gpuSuccess                 cudaSuccess
#define gpuErrorNotReady           cudaErrorNotReady
#define gpuGetErrorString          cudaGetErrorString
#define gpuPeekAtLastError         cudaPeekAtLastError
#define gpuStream_t                cudaStream_t
#define gpuStreamCreate            cudaStreamCreate
#define gpuStreamDestroy           cudaStreamDestroy
#define gpuEvent_t                 cudaEvent_t
#define gpuEventCreate             cudaEventCreate
#define gpuEventRecord             cudaEventRecord
#define gpuEventQuery              cudaEventQuery
#define gpuEventSynchronize        cudaEventSynchronize
#define gpuEventElapsedTime        cudaEventElapsedTime
#define gpuEventDestroy            cudaEventDestroy
#define gpuDeviceProp              cudaDeviceProp
#define gpuGetDeviceProperties     cudaGetDeviceProperties
#define gpuGetDeviceCount          cudaGetDeviceCount
#define gpuSetDevice               cudaSetDevice
#define gpuDeviceSynchronize       cudaDeviceSynchronize
#define gpuMemGetInfo              cudaMemGetInfo
#define gpuMalloc                  cudaMalloc
#define gpuFree                    cudaFree
#define gpuMallocHost(ptr,size)    cudaMallocHost((ptr),(size))
#define gpuFreeHost                cudaFreeHost
#define gpuMemcpy                  cudaMemcpy
#define gpuMemcpyHostToDevice      cudaMemcpyHostToDevice
#define gpuMemset                  cudaMemset
#define gpuRangePush               nvtxRangePushA
#define gpuRangePop                nvtxRangePop
#define gpuStreamSynchronize(stream) cudaStreamSynchronize(stream)

#else

#define HAVE_GPU 0

#endif

#endif
