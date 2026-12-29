// Independent Apple GPU reference for scripts/hmx-panels.c.
// Inputs are dyadic. Every partial sum is exact in FP32 before final rounding.
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <cstdio>
#include <vector>
#include <cstring>
using U=uint32_t;
using H=__fp16;
int main(int argc,char **argv) { @autoreleasepool {
    auto dev=MTLCreateSystemDefaultDevice();
    auto q=[dev newCommandQueue];
    if(!q || argc<2)return 2;
    for(int arg=1;arg<argc;arg++) @autoreleasepool {
        U m,n,k;
        if(sscanf(argv[arg],"%ux%ux%u",&m,&n,&k)!=3 || !m||!n||!k||
           m>2048||n>2048||k>1024||m%32||n%64||k%64)return 3;
        auto matrix=[&](U rows,U cols){
            auto desc=[MPSMatrixDescriptor matrixDescriptorWithRows:rows columns:cols
                rowBytes:cols*sizeof(float) dataType:MPSDataTypeFloat32];
            auto buf=[dev newBufferWithLength:desc.rowBytes*rows options:MTLResourceStorageModeShared];
            return [[MPSMatrix alloc] initWithBuffer:buf descriptor:desc];
        };
        auto A=matrix(m,k), B=matrix(k,n), C=matrix(m,n);
        if(!A||!B||!C)return 4;
        float *a=(float *)A.data.contents,*b=(float *)B.data.contents,*c=(float *)C.data.contents;
        U seed=777;
        for(U i=0;i<m*k+k*n;i++){
            seed=1664525*seed+1013904223;
            float x=((int)(seed>>29)-4)*0.125f;
            if(i<m*k)a[i]=x;else b[i-m*k]=x;
        }
        auto mm=[[MPSMatrixMultiplication alloc] initWithDevice:dev resultRows:m
            resultColumns:n interiorColumns:k];
        for(int changed=0;changed<=1;changed++){
            if(changed) b[k*n-1]+=0.5f;
            auto cmd=[q commandBuffer];
            [mm encodeToCommandBuffer:cmd leftMatrix:A rightMatrix:B resultMatrix:C];
            [cmd commit]; [cmd waitUntilCompleted];
            if(cmd.status!=MTLCommandBufferStatusCompleted){NSLog(@"%@",cmd.error);return 5;}
            U hash=0;
            for(U i=0;i<m*n;i++){
                H y=c[i]; uint16_t bits; memcpy(&bits,&y,2);
                hash=hash*31+bits;
            }
            printf("%ux%ux%u changed=%d hash=%08x\n",m,n,k,changed,hash);
        }
    }
    return 0;
}}
