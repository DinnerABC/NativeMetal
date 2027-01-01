#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach/mach_time.h>
#include <cmath>
#include <cstdio>
#include <algorithm>

static const char *kGemm6Source = R"MSL(
#include <metal_stdlib>
using namespace metal;

kernel void gemm_reg4x8_vec4_k16_fp16(
    device const half4* A [[buffer(0)]],
    device const half4* B [[buffer(1)]],
    device float4* C       [[buffer(2)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    threadgroup half4 As[4][64];
    threadgroup half4 Bs[16][32];

    const uint t = tid.y * 16u + tid.x;
    const uint baseRow = gid.y * 64u;
    const uint baseCol4 = gid.x * 32u;
    const uint ly = tid.y * 4u;
    const uint lx = tid.x * 2u;

    half4 c00 = half4(0.0h), c01 = half4(0.0h);
    half4 c10 = half4(0.0h), c11 = half4(0.0h);
    half4 c20 = half4(0.0h), c21 = half4(0.0h);
    half4 c30 = half4(0.0h), c31 = half4(0.0h);

    #pragma clang loop unroll(disable)
    for (uint k0 = 0u; k0 < 1024u; k0 += 16u)
    {
        const uint ar = t >> 2u;
        const uint ak = t & 3u;
        const uint bk = t >> 5u;
        const uint bc = t & 31u;

        const half4 av = A[(baseRow + ar) * 256u + (k0 >> 2u) + ak];
        const half4 bv0 = B[(k0 + bk) * 256u + baseCol4 + bc];
        const half4 bv1 = B[(k0 + bk + 8u) * 256u + baseCol4 + bc];

        As[ak][ar] = av;
        Bs[bk][bc] = bv0;
        Bs[bk + 8u][bc] = bv1;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(disable)
        for (uint q = 0u; q < 4u; ++q)
        {
            const half4 a0 = As[q][ly + 0u];
            const half4 a1 = As[q][ly + 1u];
            const half4 a2 = As[q][ly + 2u];
            const half4 a3 = As[q][ly + 3u];

            #pragma clang loop unroll(full)
            for (uint s = 0u; s < 4u; ++s)
            {
                const half4 b0 = Bs[q * 4u + s][lx];
                const half4 b1 = Bs[q * 4u + s][lx + 1u];

                c00 = fma(half4(a0[s]), b0, c00);
                c01 = fma(half4(a0[s]), b1, c01);
                c10 = fma(half4(a1[s]), b0, c10);
                c11 = fma(half4(a1[s]), b1, c11);
                c20 = fma(half4(a2[s]), b0, c20);
                c21 = fma(half4(a2[s]), b1, c21);
                c30 = fma(half4(a3[s]), b0, c30);
                c31 = fma(half4(a3[s]), b1, c31);
            }
        }

        if (k0 + 16u < 1024u)
            threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint out = (baseRow + ly) * 256u + baseCol4 + lx;
    C[out +   0u] = float4(c00); C[out +   1u] = float4(c01);
    C[out + 256u] = float4(c10); C[out + 257u] = float4(c11);
    C[out + 512u] = float4(c20); C[out + 513u] = float4(c21);
    C[out + 768u] = float4(c30); C[out + 769u] = float4(c31);
}

kernel void gemm_reg4x8_vec4_k32_fp16(
    device const half4* A [[buffer(0)]],
    device const half4* B [[buffer(1)]],
    device float4* C       [[buffer(2)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    threadgroup half4 As[8][64];
    threadgroup half4 Bs[32][32];

    const uint t = tid.y * 16u + tid.x;
    const uint baseRow = gid.y * 64u;
    const uint baseCol4 = gid.x * 32u;
    const uint ly = tid.y * 4u;
    const uint lx = tid.x * 2u;

    half4 c00 = half4(0.0h), c01 = half4(0.0h);
    half4 c10 = half4(0.0h), c11 = half4(0.0h);
    half4 c20 = half4(0.0h), c21 = half4(0.0h);
    half4 c30 = half4(0.0h), c31 = half4(0.0h);

    #pragma clang loop unroll(disable)
    for (uint k0 = 0u; k0 < 1024u; k0 += 32u)
    {
        const uint ar = t >> 3u;
        const uint ak = t & 7u;
        const uint bk = t >> 5u;
        const uint bc = t & 31u;

        const uint ai = (baseRow + ar) * 256u + (k0 >> 2u) + ak;
        const uint bi = (k0 + bk) * 256u + baseCol4 + bc;

        As[ak][ar] = A[ai];
        As[ak][ar + 32u] = A[ai + 8192u];
        Bs[bk][bc] = B[bi];
        Bs[bk + 8u][bc] = B[bi + 2048u];
        Bs[bk + 16u][bc] = B[bi + 4096u];
        Bs[bk + 24u][bc] = B[bi + 6144u];

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(disable)
        for (uint q = 0u; q < 8u; ++q)
        {
            const half4 a0 = As[q][ly + 0u];
            const half4 a1 = As[q][ly + 1u];
            const half4 a2 = As[q][ly + 2u];
            const half4 a3 = As[q][ly + 3u];

            #pragma clang loop unroll(full)
            for (uint s = 0u; s < 4u; ++s)
            {
                const half4 b0 = Bs[q * 4u + s][lx];
                const half4 b1 = Bs[q * 4u + s][lx + 1u];

                c00 = fma(half4(a0[s]), b0, c00);
                c01 = fma(half4(a0[s]), b1, c01);
                c10 = fma(half4(a1[s]), b0, c10);
                c11 = fma(half4(a1[s]), b1, c11);
                c20 = fma(half4(a2[s]), b0, c20);
                c21 = fma(half4(a2[s]), b1, c21);
                c30 = fma(half4(a3[s]), b0, c30);
                c31 = fma(half4(a3[s]), b1, c31);
            }
        }

        if (k0 + 32u < 1024u)
            threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint out = (baseRow + ly) * 256u + baseCol4 + lx;
    C[out +   0u] = float4(c00); C[out +   1u] = float4(c01);
    C[out + 256u] = float4(c10); C[out + 257u] = float4(c11);
    C[out + 512u] = float4(c20); C[out + 513u] = float4(c21);
    C[out + 768u] = float4(c30); C[out + 769u] = float4(c31);
}

kernel void gemm_reg4x8_vec4_k32_fp32(
    device const half4* A [[buffer(0)]],
    device const half4* B [[buffer(1)]],
    device float4* C       [[buffer(2)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    threadgroup half4 As[8][64];
    threadgroup half4 Bs[32][32];

    const uint t = tid.y * 16u + tid.x;
    const uint baseRow = gid.y * 64u;
    const uint baseCol4 = gid.x * 32u;
    const uint ly = tid.y * 4u;
    const uint lx = tid.x * 2u;

    float4 c00 = float4(0.0f), c01 = float4(0.0f);
    float4 c10 = float4(0.0f), c11 = float4(0.0f);
    float4 c20 = float4(0.0f), c21 = float4(0.0f);
    float4 c30 = float4(0.0f), c31 = float4(0.0f);

    #pragma clang loop unroll(disable)
    for (uint k0 = 0u; k0 < 1024u; k0 += 32u)
    {
        const uint ar = t >> 3u;
        const uint ak = t & 7u;
        const uint bk = t >> 5u;
        const uint bc = t & 31u;

        const uint ai = (baseRow + ar) * 256u + (k0 >> 2u) + ak;
        const uint bi = (k0 + bk) * 256u + baseCol4 + bc;

        As[ak][ar] = A[ai];
        As[ak][ar + 32u] = A[ai + 8192u];
        Bs[bk][bc] = B[bi];
        Bs[bk + 8u][bc] = B[bi + 2048u];
        Bs[bk + 16u][bc] = B[bi + 4096u];
        Bs[bk + 24u][bc] = B[bi + 6144u];

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(disable)
        for (uint q = 0u; q < 8u; ++q)
        {
            const half4 a0 = As[q][ly + 0u];
            const half4 a1 = As[q][ly + 1u];
            const half4 a2 = As[q][ly + 2u];
            const half4 a3 = As[q][ly + 3u];

            #pragma clang loop unroll(full)
            for (uint s = 0u; s < 4u; ++s)
            {
                const float4 b0 = float4(Bs[q * 4u + s][lx]);
                const float4 b1 = float4(Bs[q * 4u + s][lx + 1u]);
                { const float a = float(a0[s]); c00 = fma(float4(a), b0, c00); c01 = fma(float4(a), b1, c01); }
                { const float a = float(a1[s]); c10 = fma(float4(a), b0, c10); c11 = fma(float4(a), b1, c11); }
                { const float a = float(a2[s]); c20 = fma(float4(a), b0, c20); c21 = fma(float4(a), b1, c21); }
                { const float a = float(a3[s]); c30 = fma(float4(a), b0, c30); c31 = fma(float4(a), b1, c31); }
            }
        }

        if (k0 + 32u < 1024u)
            threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint out = (baseRow + ly) * 256u + baseCol4 + lx;
    C[out +   0u] = c00; C[out +   1u] = c01;
    C[out + 256u] = c10; C[out + 257u] = c11;
    C[out + 512u] = c20; C[out + 513u] = c21;
    C[out + 768u] = c30; C[out + 769u] = c31;
}

kernel void gemm_reg8x8_vec4_k16_fp16(
    device const half4* A [[buffer(0)]],
    device const half4* B [[buffer(1)]],
    device float4* C       [[buffer(2)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    threadgroup half4 As[4][128];
    threadgroup half4 Bs[16][32];

    const uint t = tid.y * 16u + tid.x;
    const uint baseRow = gid.y * 128u;
    const uint baseCol4 = gid.x * 32u;
    const uint ly = tid.y * 8u;
    const uint lx = tid.x * 2u;

    half4 c00 = half4(0.0h), c01 = half4(0.0h);
    half4 c10 = half4(0.0h), c11 = half4(0.0h);
    half4 c20 = half4(0.0h), c21 = half4(0.0h);
    half4 c30 = half4(0.0h), c31 = half4(0.0h);
    half4 c40 = half4(0.0h), c41 = half4(0.0h);
    half4 c50 = half4(0.0h), c51 = half4(0.0h);
    half4 c60 = half4(0.0h), c61 = half4(0.0h);
    half4 c70 = half4(0.0h), c71 = half4(0.0h);

    #pragma clang loop unroll(disable)
    for (uint k0 = 0u; k0 < 1024u; k0 += 16u)
    {
        const uint ar = t >> 2u;
        const uint ak = t & 3u;
        const uint bk = t >> 5u;
        const uint bc = t & 31u;

        const uint ai = (baseRow + ar) * 256u + (k0 >> 2u) + ak;
        const uint bi = (k0 + bk) * 256u + baseCol4 + bc;

        As[ak][ar] = A[ai];
        As[ak][ar + 64u] = A[ai + 16384u];
        Bs[bk][bc] = B[bi];
        Bs[bk + 8u][bc] = B[bi + 2048u];

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(disable)
        for (uint q = 0u; q < 4u; ++q)
        {
            const half4 a0 = As[q][ly + 0u];
            const half4 a1 = As[q][ly + 1u];
            const half4 a2 = As[q][ly + 2u];
            const half4 a3 = As[q][ly + 3u];
            const half4 a4 = As[q][ly + 4u];
            const half4 a5 = As[q][ly + 5u];
            const half4 a6 = As[q][ly + 6u];
            const half4 a7 = As[q][ly + 7u];

            #pragma clang loop unroll(full)
            for (uint s = 0u; s < 4u; ++s)
            {
                const half4 b0 = Bs[q * 4u + s][lx];
                const half4 b1 = Bs[q * 4u + s][lx + 1u];

                c00 = fma(half4(a0[s]), b0, c00); c01 = fma(half4(a0[s]), b1, c01);
                c10 = fma(half4(a1[s]), b0, c10); c11 = fma(half4(a1[s]), b1, c11);
                c20 = fma(half4(a2[s]), b0, c20); c21 = fma(half4(a2[s]), b1, c21);
                c30 = fma(half4(a3[s]), b0, c30); c31 = fma(half4(a3[s]), b1, c31);
                c40 = fma(half4(a4[s]), b0, c40); c41 = fma(half4(a4[s]), b1, c41);
                c50 = fma(half4(a5[s]), b0, c50); c51 = fma(half4(a5[s]), b1, c51);
                c60 = fma(half4(a6[s]), b0, c60); c61 = fma(half4(a6[s]), b1, c61);
                c70 = fma(half4(a7[s]), b0, c70); c71 = fma(half4(a7[s]), b1, c71);
            }
        }

        if (k0 + 16u < 1024u)
            threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint out = (baseRow + ly) * 256u + baseCol4 + lx;
    C[out +    0u] = float4(c00); C[out +    1u] = float4(c01);
    C[out +  256u] = float4(c10); C[out +  257u] = float4(c11);
    C[out +  512u] = float4(c20); C[out +  513u] = float4(c21);
    C[out +  768u] = float4(c30); C[out +  769u] = float4(c31);
    C[out + 1024u] = float4(c40); C[out + 1025u] = float4(c41);
    C[out + 1280u] = float4(c50); C[out + 1281u] = float4(c51);
    C[out + 1536u] = float4(c60); C[out + 1537u] = float4(c61);
    C[out + 1792u] = float4(c70); C[out + 1793u] = float4(c71);
}
)MSL";

int main(void) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { fprintf(stderr, "No Metal device\n"); return 1; }
        printf("Device: %s\n", dev.name.UTF8String);

        constexpr int N = 1024;
        constexpr int M = N * N;
        id<MTLBuffer> bufA = [dev newBufferWithLength:M * sizeof(_Float16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufB = [dev newBufferWithLength:M * sizeof(_Float16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufC = [dev newBufferWithLength:M * sizeof(float) options:MTLResourceStorageModeShared];
        _Float16 *a = (_Float16 *)bufA.contents;
        _Float16 *b = (_Float16 *)bufB.contents;
        float *c = (float *)bufC.contents;
        for (int i = 0; i < M; ++i) {
            a[i] = (_Float16)(0.01f * ((i % 29) - 14));
            b[i] = (_Float16)(0.01f * ((i % 31) - 15));
        }

        NSError *err = nil;
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        opts.fastMathEnabled = YES;
        id<MTLLibrary> lib = [dev newLibraryWithSource:@(kGemm6Source) options:opts error:&err];
        if (!lib) { NSLog(@"Compile failed: %@", err); return 1; }

        struct Spec { const char *name; NSUInteger gx, gy; double tol; };
        const Spec specs[] = {
            {"gemm_reg4x8_vec4_k16_fp16", 8, 16, 0.05},
            {"gemm_reg4x8_vec4_k32_fp16", 8, 16, 0.05},
            {"gemm_reg4x8_vec4_k32_fp32", 8, 16, 1e-3},
            {"gemm_reg8x8_vec4_k16_fp16", 8,  8, 0.05},
        };

        id<MTLCommandQueue> q = [dev newCommandQueue];
        mach_timebase_info_data_t tb{};
        mach_timebase_info(&tb);
        const double tick = double(tb.numer) / double(tb.denom) * 1e-9;

        int valid = 1;
        for (const auto &s : specs) {
            id<MTLFunction> fn = [lib newFunctionWithName:@(s.name)];
            if (!fn) { fprintf(stderr, "Missing %s\n", s.name); return 1; }
            id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
            if (!pso) { NSLog(@"PSO %s failed: %@", s.name, err); return 1; }

            double elapsed = 0.0;
            for (int iter = -2; iter < 5; ++iter) {
                if (iter == -2) memset(c, 0, M * sizeof(float));
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso];
                [enc setBuffer:bufA offset:0 atIndex:0];
                [enc setBuffer:bufB offset:0 atIndex:1];
                [enc setBuffer:bufC offset:0 atIndex:2];
                for (int rep = 0; rep < 8; ++rep) {
                    [enc dispatchThreadgroups:MTLSizeMake(s.gx, s.gy, 1)
                        threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                }
                [enc endEncoding];
                uint64_t t0 = mach_absolute_time();
                [cb commit];
                [cb waitUntilCompleted];
                uint64_t dt = mach_absolute_time() - t0;
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    NSLog(@"%s failed: %@", s.name, cb.error); return 1;
                }
                if (iter >= 0) elapsed += dt;
            }
            double sec = elapsed * tick / 5.0;
            double ops = 8.0 * 2.0 * double(N) * double(N) * double(N);
            double maxErr = 0.0;
            for (int idx : {0, M / 2, M - 1}) {
                double ref = 0.0;
                for (int j = 0; j < N; ++j)
                    ref += double(a[(idx / N) * N + j]) * double(b[j * N + idx % N]);
                maxErr = std::isfinite(c[idx]) ? std::max(maxErr, std::abs(c[idx] - ref)) : INFINITY;
            }
            bool ok = maxErr <= s.tol;
            valid &= ok;
            printf("%-26s %8.3f ms  %9.2f GFLOPS  max_err=%.3g %s\n",
                   s.name, sec * 1e3, ops / sec / 1e9, maxErr, ok ? "PASS" : "FAIL");
        }
        return valid ? 0 : 1;
    }
}
