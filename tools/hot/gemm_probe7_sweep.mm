#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach/mach_time.h>
#include <cmath>
#include <cstdio>
#include <algorithm>

static const char *kGemm7Source = R"MSL(
#include <metal_stdlib>
using namespace metal;

kernel void gemm_reg8x8_vec4_dyn_fp16(
    device const half4 *A [[buffer(0)]],
    device const half4 *B [[buffer(1)]],
    device half4 *C [[buffer(2)]],
    constant uint &N [[buffer(3)]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 gid [[threadgroup_position_in_grid]])
{
    threadgroup half4 As[128][4];
    threadgroup half4 Bs[16][32];
    const uint tx = tid.x, ty = tid.y, t = ty * 16 + tx, N4 = N >> 2;
    const uint row0 = gid.y * 128, col4 = gid.x * 32;
    half4 acc[8][2];
    #pragma unroll
    for (uint i = 0; i < 8; ++i) { acc[i][0] = half4(0.0h); acc[i][1] = half4(0.0h); }

    #pragma clang loop unroll(disable)
    for (uint k0 = 0; k0 < N; k0 += 16) {
        #pragma unroll
        for (uint l = 0; l < 2; ++l) {
            const uint idx = t + l * 256;
            As[idx >> 2][idx & 3] = A[(row0 + (idx >> 2)) * N4 + (k0 >> 2) + (idx & 3)];
            Bs[idx >> 5][idx & 31] = B[(k0 + (idx >> 5)) * N4 + col4 + (idx & 31)];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint k4 = 0; k4 < 4; ++k4) {
            half4 a[8];
            #pragma unroll
            for (uint i = 0; i < 8; ++i) a[i] = As[ty + i * 16][k4];
            #pragma unroll
            for (uint s = 0; s < 4; ++s) {
                const uint k = k4 * 4 + s;
                const half4 b0 = Bs[k][tx], b1 = Bs[k][tx + 16];
                #pragma unroll
                for (uint i = 0; i < 8; ++i) {
                    acc[i][0] = fma(half4(a[i][s]), b0, acc[i][0]);
                    acc[i][1] = fma(half4(a[i][s]), b1, acc[i][1]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        const uint dst = (row0 + ty + i * 16) * N4 + col4 + tx;
        C[dst] = acc[i][0]; C[dst + 16] = acc[i][1];
    }
}

kernel void gemm_reg4x8_vec4_dyn_fp32(
    device const float4 *A [[buffer(0)]],
    device const float4 *B [[buffer(1)]],
    device float4 *C [[buffer(2)]],
    constant uint &N [[buffer(3)]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 gid [[threadgroup_position_in_grid]])
{
    threadgroup half4 As[64][8];
    threadgroup half4 Bs[16][64];
    const uint tx = tid.x, ty = tid.y, t = ty * 16 + tx, N4 = N >> 2;
    const uint row0 = gid.y * 64, col4 = gid.x * 32;
    float4 acc[4][2];
    #pragma unroll
    for (uint i = 0; i < 4; ++i) { acc[i][0] = float4(0.0f); acc[i][1] = float4(0.0f); }

    #pragma clang loop unroll(disable)
    for (uint k0 = 0; k0 < N; k0 += 16) {
        const uint ar = t >> 2, ac = t & 3;
        const float4 av = A[(row0 + ar) * N4 + (k0 >> 2) + ac];
        As[ar][ac * 2] = as_type<half4>(av.xy);
        As[ar][ac * 2 + 1] = as_type<half4>(av.zw);
        #pragma unroll
        for (uint l = 0; l < 2; ++l) {
            const uint idx = t + l * 256;
            const uint br = idx >> 5, bc = idx & 31;
            const float4 bv = B[(k0 + br) * N4 + col4 + bc];
            Bs[br][bc * 2] = as_type<half4>(bv.xy);
            Bs[br][bc * 2 + 1] = as_type<half4>(bv.zw);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint k2 = 0; k2 < 8; ++k2) {
            float2 a[4];
            #pragma unroll
            for (uint i = 0; i < 4; ++i) a[i] = as_type<float2>(As[ty + i * 16][k2]);
            #pragma unroll
            for (uint s = 0; s < 2; ++s) {
                const uint k = k2 * 2 + s;
                const float4 b0 = float4(as_type<float2>(Bs[k][tx * 2]), as_type<float2>(Bs[k][tx * 2 + 1]));
                const float4 b1 = float4(as_type<float2>(Bs[k][tx * 2 + 32]), as_type<float2>(Bs[k][tx * 2 + 33]));
                #pragma unroll
                for (uint i = 0; i < 4; ++i) {
                    acc[i][0] = fma(float4(a[i][s]), b0, acc[i][0]);
                    acc[i][1] = fma(float4(a[i][s]), b1, acc[i][1]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        const uint dst = (row0 + ty + i * 16) * N4 + col4 + tx;
        C[dst] = acc[i][0]; C[dst + 16] = acc[i][1];
    }
}
)MSL";

int main(void) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return 1;
        printf("Device: %s\n", dev.name.UTF8String);
        NSError *err = nil;
        MTLCompileOptions *opts = [MTLCompileOptions new];
        opts.fastMathEnabled = YES;
        id<MTLLibrary> lib = [dev newLibraryWithSource:@(kGemm7Source) options:opts error:&err];
        if (!lib) { NSLog(@"Compile: %@", err); return 1; }
        id<MTLComputePipelineState> p16 = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gemm_reg8x8_vec4_dyn_fp16"] error:&err];
        id<MTLComputePipelineState> p32 = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gemm_reg4x8_vec4_dyn_fp32"] error:&err];
        if (!p16 || !p32) { NSLog(@"PSO: %@", err); return 1; }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        mach_timebase_info_data_t tb{}; mach_timebase_info(&tb);
        const double tick = double(tb.numer) / double(tb.denom) * 1e-9;

        int valid = 1;
        for (uint32_t N : {256u, 512u, 1024u, 2048u}) {
            size_t M = size_t(N) * N;
            int reps = (N >= 2048u) ? 2 : 8;
            // FP16
            {
                id<MTLBuffer> bA = [dev newBufferWithLength:M * sizeof(_Float16) options:MTLResourceStorageModeShared];
                id<MTLBuffer> bB = [dev newBufferWithLength:M * sizeof(_Float16) options:MTLResourceStorageModeShared];
                id<MTLBuffer> bC = [dev newBufferWithLength:M * sizeof(_Float16) options:MTLResourceStorageModeShared];
                _Float16 *a = (_Float16 *)bA.contents, *b = (_Float16 *)bB.contents, *c = (_Float16 *)bC.contents;
                for (size_t i = 0; i < M; ++i) { a[i] = (_Float16)(0.01f * ((int)(i % 29) - 14)); b[i] = (_Float16)(0.01f * ((int)(i % 31) - 15)); }
                double elapsed = 0;
                for (int it = -1; it < 3; ++it) {
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                    [e setComputePipelineState:p16];
                    [e setBuffer:bA offset:0 atIndex:0]; [e setBuffer:bB offset:0 atIndex:1]; [e setBuffer:bC offset:0 atIndex:2];
                    [e setBytes:&N length:sizeof(N) atIndex:3];
                    for (int r = 0; r < reps; ++r)
                        [e dispatchThreadgroups:MTLSizeMake(N/128, N/128, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                    [e endEncoding];
                    uint64_t t0 = mach_absolute_time(); [cb commit]; [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) { NSLog(@"fp16 N=%u failed", N); return 1; }
                    if (it >= 0) elapsed += mach_absolute_time() - t0;
                }
                double sec = elapsed * tick / 3.0;
                double ops = double(reps) * 2.0 * double(N) * N * N;
                double maxErr = 0;
                for (size_t idx : {size_t(0), M/2, M-1}) {
                    double ref = 0;
                    for (uint32_t j = 0; j < N; ++j) ref += double(a[(idx/N)*N+j]) * double(b[size_t(j)*N + idx%N]);
                    maxErr = std::max(maxErr, std::abs(double(c[idx]) - ref));
                }
                bool ok = std::isfinite(maxErr) && maxErr <= 0.05; valid &= ok;
                printf("FP16_8x8 N=%-4u %8.3f ms  %9.2f GFLOPS  max_err=%.3g %s\n", N, sec*1e3, ops/sec/1e9, maxErr, ok?"PASS":"FAIL");
            }
            // FP32
            {
                id<MTLBuffer> bA = [dev newBufferWithLength:M * sizeof(float) options:MTLResourceStorageModeShared];
                id<MTLBuffer> bB = [dev newBufferWithLength:M * sizeof(float) options:MTLResourceStorageModeShared];
                id<MTLBuffer> bC = [dev newBufferWithLength:M * sizeof(float) options:MTLResourceStorageModeShared];
                float *a = (float *)bA.contents, *b = (float *)bB.contents, *c = (float *)bC.contents;
                for (size_t i = 0; i < M; ++i) { a[i] = 0.01f * ((int)(i % 29) - 14); b[i] = 0.01f * ((int)(i % 31) - 15); }
                double elapsed = 0;
                for (int it = -1; it < 3; ++it) {
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                    [e setComputePipelineState:p32];
                    [e setBuffer:bA offset:0 atIndex:0]; [e setBuffer:bB offset:0 atIndex:1]; [e setBuffer:bC offset:0 atIndex:2];
                    [e setBytes:&N length:sizeof(N) atIndex:3];
                    for (int r = 0; r < reps; ++r)
                        [e dispatchThreadgroups:MTLSizeMake(N/128, N/64, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                    [e endEncoding];
                    uint64_t t0 = mach_absolute_time(); [cb commit]; [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) { NSLog(@"fp32 N=%u failed", N); return 1; }
                    if (it >= 0) elapsed += mach_absolute_time() - t0;
                }
                double sec = elapsed * tick / 3.0;
                double ops = double(reps) * 2.0 * double(N) * N * N;
                double maxErr = 0;
                for (size_t idx : {size_t(0), M/2, M-1}) {
                    double ref = 0;
                    for (uint32_t j = 0; j < N; ++j) ref += double(a[(idx/N)*N+j]) * double(b[size_t(j)*N + idx%N]);
                    maxErr = std::max(maxErr, std::abs(double(c[idx]) - ref));
                }
                bool ok = std::isfinite(maxErr) && maxErr <= 1e-3; valid &= ok;
                printf("FP32_4x8 N=%-4u %8.3f ms  %9.2f GFLOPS  max_err=%.3g %s\n", N, sec*1e3, ops/sec/1e9, maxErr, ok?"PASS":"FAIL");
            }
        }
        return valid ? 0 : 1;
    }
}
