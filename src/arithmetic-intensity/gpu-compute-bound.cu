#include<stdio.h>
#include<stdlib.h>
#include"gpu_api.h"

typedef enum{
    TPB_64=64, 
    TPB_128=128,
    TPB_256=256,
    TPB_512=512,
    TPB_1024=1024
}threadsPerBlock;

 float *d_a=NULL;
 float *d_b=NULL;
 float *h_a=NULL;
 float *h_b=NULL;
 float *d_c=NULL;
 float *h_c=NULL;

__global__ void compute_bound_kernel(float*d_a, size_t n, int repeat, int inner_iters){

    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = blockDim.x * gridDim.x;
    for (size_t i=idx; i<n; i+=stride){
        float x=d_a[i];
        for(int r=0;r<repeat;r++){
            #pragma unroll 1
            for(int k = 0; k < inner_iters; k++) {
                x = x * 1.000001f + 0.000001f;
            }
        }

        d_a[i]=x;
    }
}

void init_vector(size_t n) {
    CHECK_GPU_ERROR(gpuMallocHost((void**)&h_a,n*sizeof(float)));
    CHECK_GPU_ERROR(gpuMalloc((void**)&d_a,n*sizeof(float)));
    CHECK_GPU_ERROR(gpuMallocHost((void**)&h_b,n*sizeof(float)));
    CHECK_GPU_ERROR(gpuMalloc((void**)&d_b,n*sizeof(float)));
    CHECK_GPU_ERROR(gpuMallocHost((void**)&h_c,n*sizeof(float)));
    CHECK_GPU_ERROR(gpuMalloc((void**)&d_c,n*sizeof(float)));
    for(int i=0;i<n;i++){
            h_a[i]=1.0f;
            h_b[i]=2.0f;
            h_c[i]=0.0f;    
    }
    CHECK_GPU_ERROR(gpuMemcpy(d_a,h_a,n*sizeof(float),gpuMemcpyHostToDevice));
    CHECK_GPU_ERROR(gpuMemcpy(d_b,h_b,n*sizeof(float),gpuMemcpyHostToDevice));
    CHECK_GPU_ERROR(gpuMemcpy(d_c,h_c,n*sizeof(float),gpuMemcpyHostToDevice));
}
void free_vector(void){
    CHECK_GPU_ERROR(gpuFree(d_a));
    CHECK_GPU_ERROR(gpuFreeHost(h_a));
    CHECK_GPU_ERROR(gpuFree(d_b));
    CHECK_GPU_ERROR(gpuFreeHost(h_b));
    CHECK_GPU_ERROR(gpuFree(d_c));
    CHECK_GPU_ERROR(gpuFreeHost(h_c));
}

int main(){
    size_t n=1000000;
    int device_num=0;
    int device_count=0;

    CHECK_GPU_ERROR(gpuGetDeviceCount(&device_count));
    if(device_count<=0){
        fprintf(stderr,"No GPU devices found\n");
        return 1;
    }
    CHECK_GPU_ERROR(gpuSetDevice(device_num));
    gpuDeviceProp prop;
    CHECK_GPU_ERROR(gpuGetDeviceProperties(&prop,device_num));
    int grid=prop.multiProcessorCount*4;
    int block=TPB_256;

    gpuStream_t stream;
    CHECK_GPU_ERROR(gpuStreamCreate(&stream));

    init_vector(n);
    
    compute_bound_kernel<<<grid,block,0,stream>>>(d_a,n,100,1000);
    CHECK_GPU_ERROR(gpuPeekAtLastError());
    CHECK_GPU_ERROR(gpuStreamSynchronize(stream));
    
    free_vector();
    return 0;

}
