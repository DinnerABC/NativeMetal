#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach/mach_time.h>
#include <dlfcn.h>
#include <cmath>
#include <cstdio>
#include <algorithm>

static const char *source = R"MSL(
#include <metal_stdlib>
using namespace metal;

template<typename V>
inline V arithmetic(uint i, device const float4 *seed) {
    V a = V(seed[i]), b = V(seed[i ^ 1u]);
    V c0 = a, c1 = b, c2 = a+b, c3 = a-b;
    V c4 = a*2, c5 = b*2, c6 = a*3, c7 = b*3;
    V c8 = a*4, c9 = b*4, c10 = a*5, c11 = b*5;
    V c12 = a*6, c13 = b*6, c14 = a*7, c15 = b*7;
    for (uint k = 0; k < 1024; ++k) {
        c0 = fma(a,b,c0);   c1 = fma(a,b,c1);
        c2 = fma(a,b,c2);   c3 = fma(a,b,c3);
        c4 = fma(a,b,c4);   c5 = fma(a,b,c5);
        c6 = fma(a,b,c6);   c7 = fma(a,b,c7);
        c8 = fma(a,b,c8);   c9 = fma(a,b,c9);
        c10 = fma(a,b,c10); c11 = fma(a,b,c11);
        c12 = fma(a,b,c12); c13 = fma(a,b,c13);
        c14 = fma(a,b,c14); c15 = fma(a,b,c15);
    }
    return ((c0+c1)+(c2+c3))+((c4+c5)+(c6+c7))
         + ((c8+c9)+(c10+c11))+((c12+c13)+(c14+c15));
}

kernel void alu_fp32_fma(device const float4 *seed [[buffer(0)]],
                         device float4 *out [[buffer(1)]],
                         uint2 p [[thread_position_in_grid]]) {
    uint i = p.y*256+p.x;
    out[i] = arithmetic<float4>(i,seed);
}

kernel void alu_fp16_fma(device const float4 *seed [[buffer(0)]],
                         device float4 *out [[buffer(1)]],
                         uint2 p [[thread_position_in_grid]]) {
    uint i = p.y*256+p.x;
    out[i] = float4(arithmetic<half4>(i,seed));
}

constant uint N = 1024;

kernel void gemm_tiled_tg16(device const half *A [[buffer(0)]],
                            device const half *B [[buffer(1)]],
                            device float *C [[buffer(2)]],
                            uint2 p [[thread_position_in_grid]],
                            uint2 t [[thread_position_in_threadgroup]]) {
    threadgroup half As[16][16], Bs[16][16];
    uint x = t.x, y = t.y;
    float acc = 0;
    for (uint k = 0; k < N; k += 16) {
        As[y][x] = A[p.y*N+k+x];
        Bs[y][x] = B[(k+y)*N+p.x];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint j = 0; j < 16; ++j)
            acc = fma(float(As[y][j]),float(Bs[j][x]),acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    C[p.y*N+p.x] = acc;
}

kernel void gemm_reg2x2_tg16(device const half *A [[buffer(0)]],
                             device const half *B [[buffer(1)]],
                             device float *C [[buffer(2)]],
                             uint2 g [[threadgroup_position_in_grid]],
                             uint2 t [[thread_position_in_threadgroup]]) {
    threadgroup half As[32][32], Bs[32][32];
    uint x = t.x, y = t.y, row = g.y*32+y, col = g.x*32+x;
    float c00 = 0, c01 = 0, c10 = 0, c11 = 0;
    for (uint k = 0; k < N; k += 32) {
        #pragma unroll
        for (uint dy = 0; dy < 32; dy += 16) {
            #pragma unroll
            for (uint dx = 0; dx < 32; dx += 16) {
                As[y+dy][x+dx] = A[(row+dy)*N+k+x+dx];
                Bs[y+dy][x+dx] = B[(k+y+dy)*N+col+dx];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint j = 0; j < 32; ++j) {
            float a0 = As[y][j], a1 = As[y+16][j];
            float b0 = Bs[j][x], b1 = Bs[j][x+16];
            c00 = fma(a0,b0,c00); c01 = fma(a0,b1,c01);
            c10 = fma(a1,b0,c10); c11 = fma(a1,b1,c11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    C[row*N+col] = c00;
    C[row*N+col+16] = c01;
    C[(row+16)*N+col] = c10;
    C[(row+16)*N+col+16] = c11;
}

kernel void gemm_reg4x4_fp32(
    device const half *A [[buffer(0)]],
    device const half *B [[buffer(1)]],
    device float *C      [[buffer(2)]],
    uint2 t [[thread_position_in_threadgroup]],
    uint2 g [[threadgroup_position_in_grid]])
{
    threadgroup half As[64][17];
    threadgroup half Bs[16][65];
    const uint tx = t.x, ty = t.y;
    const uint row = g.y * 64, col = g.x * 64;
    const uint r = ty * 4, c = tx * 4;
    float4 c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    for (uint k = 0; k < 1024; k += 16) {
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            As[ty + 16*i][tx] = A[(row + ty + 16*i) * 1024 + k + tx];
            Bs[ty][tx + 16*i] = B[(k + ty) * 1024 + col + tx + 16*i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint j = 0; j < 16; ++j) {
            const float a0 = float(As[r][j]), a1 = float(As[r+1][j]);
            const float a2 = float(As[r+2][j]), a3 = float(As[r+3][j]);
            const float4 b = float4(Bs[j][c], Bs[j][c+1], Bs[j][c+2], Bs[j][c+3]);
            c0 = fma(float4(a0), b, c0); c1 = fma(float4(a1), b, c1);
            c2 = fma(float4(a2), b, c2); c3 = fma(float4(a3), b, c3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    device float4 *out = reinterpret_cast<device float4 *>(C + (row + r) * 1024 + col + c);
    out[0] = c0; out[256] = c1; out[512] = c2; out[768] = c3;
}

kernel void gemm_reg4x4_fp16(
    device const half *A [[buffer(0)]],
    device const half *B [[buffer(1)]],
    device float *C      [[buffer(2)]],
    uint2 t [[thread_position_in_threadgroup]],
    uint2 g [[threadgroup_position_in_grid]])
{
    threadgroup half As[64][17];
    threadgroup half Bs[16][65];
    const uint tx = t.x, ty = t.y;
    const uint row = g.y * 64, col = g.x * 64;
    const uint r = ty * 4, c = tx * 4;
    half4 c0 = 0.0h, c1 = 0.0h, c2 = 0.0h, c3 = 0.0h;
    for (uint k = 0; k < 1024; k += 16) {
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            As[ty + 16*i][tx] = A[(row + ty + 16*i) * 1024 + k + tx];
            Bs[ty][tx + 16*i] = B[(k + ty) * 1024 + col + tx + 16*i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint j = 0; j < 16; ++j) {
            const half a0 = As[r][j], a1 = As[r+1][j];
            const half a2 = As[r+2][j], a3 = As[r+3][j];
            const half4 b = half4(Bs[j][c], Bs[j][c+1], Bs[j][c+2], Bs[j][c+3]);
            c0 = fma(half4(a0), b, c0); c1 = fma(half4(a1), b, c1);
            c2 = fma(half4(a2), b, c2); c3 = fma(half4(a3), b, c3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    device float4 *out = reinterpret_cast<device float4 *>(C + (row + r) * 1024 + col + c);
    out[0] = float4(c0); out[256] = float4(c1); out[512] = float4(c2); out[768] = float4(c3);
}

kernel void gemm_reg4x4_vec4_fp16(
    device const half *A [[buffer(0)]],
    device const half *B [[buffer(1)]],
    device float *C      [[buffer(2)]],
    uint2 t [[thread_position_in_threadgroup]],
    uint2 g [[threadgroup_position_in_grid]])
{
    threadgroup half4 As[16][16];
    threadgroup half4 Bs[16][16];
    const uint tx = t.x, ty = t.y;
    const uint row = g.y * 64 + ty * 4;
    const uint col = g.x * 64 + tx * 4;
    device const half4 *B4 = reinterpret_cast<device const half4 *>(B);
    half4 c0 = 0.0h, c1 = 0.0h, c2 = 0.0h, c3 = 0.0h;
    for (uint k = 0; k < 1024; k += 16) {
        const uint ai = row * 1024 + k + tx;
        As[tx][ty] = half4(A[ai], A[ai + 1024], A[ai + 2048], A[ai + 3072]);
        Bs[ty][tx] = B4[(k + ty) * 256 + (col >> 2)];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint j = 0; j < 16; ++j) {
            const half4 a = As[j][ty];
            const half4 b = Bs[j][tx];
            c0 = fma(half4(a.x), b, c0);
            c1 = fma(half4(a.y), b, c1);
            c2 = fma(half4(a.z), b, c2);
            c3 = fma(half4(a.w), b, c3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    device float4 *out = reinterpret_cast<device float4 *>(C + row * 1024 + col);
    out[0] = float4(c0); out[256] = float4(c1); out[512] = float4(c2); out[768] = float4(c3);
}

kernel void gemm_reg4x4_vec4_fp32(
    device const half *A [[buffer(0)]],
    device const half *B [[buffer(1)]],
    device float *C      [[buffer(2)]],
    uint2 t [[thread_position_in_threadgroup]],
    uint2 g [[threadgroup_position_in_grid]])
{
    threadgroup half4 As[16][16];
    threadgroup half4 Bs[16][16];
    const uint tx = t.x, ty = t.y;
    const uint row = g.y * 64 + ty * 4;
    const uint col = g.x * 64 + tx * 4;
    device const half4 *B4 = reinterpret_cast<device const half4 *>(B);
    float4 c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    for (uint k = 0; k < 1024; k += 16) {
        const uint ai = row * 1024 + k + tx;
        As[tx][ty] = half4(A[ai], A[ai + 1024], A[ai + 2048], A[ai + 3072]);
        Bs[ty][tx] = B4[(k + ty) * 256 + (col >> 2)];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint j = 0; j < 16; ++j) {
            const float4 a = float4(As[j][ty]);
            const float4 b = float4(Bs[j][tx]);
            c0 = fma(float4(a.x), b, c0);
            c1 = fma(float4(a.y), b, c1);
            c2 = fma(float4(a.z), b, c2);
            c3 = fma(float4(a.w), b, c3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    device float4 *out = reinterpret_cast<device float4 *>(C + row * 1024 + col);
    out[0] = c0; out[256] = c1; out[512] = c2; out[768] = c3;
}


kernel void gemm_reg4x8_vec4_fp16(
    device const half *A [[buffer(0)]],
    device const half *B [[buffer(1)]],
    device float *C      [[buffer(2)]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 gid [[threadgroup_position_in_grid]])
{
    threadgroup half4 As[16][16];
    threadgroup half4 Bs[16][32];
    const uint tx = tid.x, ty = tid.y;
    const uint row = gid.y * 64u + ty * 4u;
    const uint col4 = gid.x * 32u + tx;
    device const half4 *B4 = reinterpret_cast<device const half4 *>(B);
    device float4 *out = reinterpret_cast<device float4 *>(C);
    half4 c00 = half4(0.0h), c01 = half4(0.0h);
    half4 c10 = half4(0.0h), c11 = half4(0.0h);
    half4 c20 = half4(0.0h), c21 = half4(0.0h);
    half4 c30 = half4(0.0h), c31 = half4(0.0h);
    for (uint k = 0u; k < 1024u; k += 16u) {
        const uint ai = row * 1024u + k + tx;
        const uint bi = (k + ty) * 256u + col4;
        As[tx][ty] = half4(A[ai], A[ai + 1024u], A[ai + 2048u], A[ai + 3072u]);
        Bs[ty][tx]       = B4[bi];
        Bs[ty][tx + 16u] = B4[bi + 16u];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            const half4 a  = As[j][ty];
            const half4 b0 = Bs[j][tx];
            const half4 b1 = Bs[j][tx + 16u];
            c00 = fma(half4(a.x), b0, c00); c01 = fma(half4(a.x), b1, c01);
            c10 = fma(half4(a.y), b0, c10); c11 = fma(half4(a.y), b1, c11);
            c20 = fma(half4(a.z), b0, c20); c21 = fma(half4(a.z), b1, c21);
            c30 = fma(half4(a.w), b0, c30); c31 = fma(half4(a.w), b1, c31);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint ci = row * 256u + col4;
    out[ci]        = float4(c00); out[ci + 16u]  = float4(c01);
    out[ci + 256u] = float4(c10); out[ci + 272u] = float4(c11);
    out[ci + 512u] = float4(c20); out[ci + 528u] = float4(c21);
    out[ci + 768u] = float4(c30); out[ci + 784u] = float4(c31);
}

kernel void gemm_reg4x8_vec4_fp32(
    device const half *A [[buffer(0)]],
    device const half *B [[buffer(1)]],
    device float *C      [[buffer(2)]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 gid [[threadgroup_position_in_grid]])
{
    threadgroup half4 As[16][16];
    threadgroup half4 Bs[16][32];
    const uint tx = tid.x, ty = tid.y;
    const uint row = gid.y * 64u + ty * 4u;
    const uint col4 = gid.x * 32u + tx;
    device const half4 *B4 = reinterpret_cast<device const half4 *>(B);
    device float4 *out = reinterpret_cast<device float4 *>(C);
    float4 c00 = float4(0.0f), c01 = float4(0.0f);
    float4 c10 = float4(0.0f), c11 = float4(0.0f);
    float4 c20 = float4(0.0f), c21 = float4(0.0f);
    float4 c30 = float4(0.0f), c31 = float4(0.0f);
    for (uint k = 0u; k < 1024u; k += 16u) {
        const uint ai = row * 1024u + k + tx;
        const uint bi = (k + ty) * 256u + col4;
        As[tx][ty] = half4(A[ai], A[ai + 1024u], A[ai + 2048u], A[ai + 3072u]);
        Bs[ty][tx]       = B4[bi];
        Bs[ty][tx + 16u] = B4[bi + 16u];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            const float4 a  = float4(As[j][ty]);
            const float4 b0 = float4(Bs[j][tx]);
            const float4 b1 = float4(Bs[j][tx + 16u]);
            c00 = fma(float4(a.x), b0, c00); c01 = fma(float4(a.x), b1, c01);
            c10 = fma(float4(a.y), b0, c10); c11 = fma(float4(a.y), b1, c11);
            c20 = fma(float4(a.z), b0, c20); c21 = fma(float4(a.z), b1, c21);
            c30 = fma(float4(a.w), b0, c30); c31 = fma(float4(a.w), b1, c31);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint ci = row * 256u + col4;
    out[ci]        = c00; out[ci + 16u]  = c01;
    out[ci + 256u] = c10; out[ci + 272u] = c11;
    out[ci + 512u] = c20; out[ci + 528u] = c21;
    out[ci + 768u] = c30; out[ci + 784u] = c31;
}

)MSL";

int main(int argc, char **argv) {
    @autoreleasepool {
        NSString *path = argc > 1 ? [NSString stringWithUTF8String:argv[1]] : nil;
        bool plugin = [path containsString:@".bundle/"] || [path hasSuffix:@".bundle"];
        if (plugin) {
            if ([path hasSuffix:@".bundle"])
                path = [NSBundle bundleWithPath:path.stringByStandardizingPath].executablePath;
            if (!path) { fprintf(stderr,"Invalid bundle path\n"); return 1; }
            if (!dlopen(path.fileSystemRepresentation, RTLD_NOW | RTLD_GLOBAL)) {
                fprintf(stderr,"dlopen: %s\n",dlerror()); return 1;
            }
        }
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (plugin && ![dev.name localizedCaseInsensitiveContainsString:@"Adreno"]) {
            dev = nil;
            for (id<MTLDevice> d in MTLCopyAllDevices())
                if ([d.name localizedCaseInsensitiveContainsString:@"Adreno"]) {
                    dev = d; break;
                }
        }
        if (!dev) { fprintf(stderr,"Requested Metal device unavailable\n"); return 1; }
        printf("Device: %s\n",dev.name.UTF8String);
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        NSError *err = nil;
        MTLCompileOptions *opts = [MTLCompileOptions new];
        opts.fastMathEnabled = YES;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:source]
                                               options:opts error:&err];
        if (!lib || !queue) { NSLog(@"Metal initialization failed: %@",err); return 1; }

        constexpr int N = 1024, M = N*N, T = 256*256;
        auto buffer = [&](NSUInteger bytes) {
            return [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        };
        id<MTLBuffer> A = buffer(M*2), B = buffer(M*2), C = buffer(M*4);
        id<MTLBuffer> seed = buffer(T*16), out = buffer(T*16);
        if (!A || !B || !C || !seed || !out) { fprintf(stderr,"Allocation failed\n"); return 1; }
        auto a = static_cast<_Float16 *>(A.contents);
        auto b = static_cast<_Float16 *>(B.contents);
        auto c = static_cast<float *>(C.contents);
        auto s = static_cast<float *>(seed.contents);
        uint32_t rng = 12345;
        auto randomFloat = [&]() {
            rng = rng*1664525u+1013904223u;
            return float(rng >> 8)*(1.0f/16777216.0f);
        };
        for (int i = 0; i < M; ++i) {
            a[i] = randomFloat()-0.5f;
            b[i] = randomFloat()-0.5f;
            if (i < T*4) s[i] = 0.125f+0.375f*randomFloat();
        }
        mach_timebase_info_data_t tb{};
        mach_timebase_info(&tb);
        const double tick = 1e-9*tb.numer/tb.denom;
        const char *names[] = {"gemm_reg4x4_vec4_fp32","gemm_reg4x4_vec4_fp16","gemm_reg4x8_vec4_fp32","gemm_reg4x8_vec4_fp16"};
        bool valid = true;
        for (int k = 0; k < 4; ++k) {
            bool gemm = true;
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:names[k]]];
            if (!fn) { fprintf(stderr,"Missing kernel %s\n",names[k]); return 1; }
            id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:fn error:&err];
            if (!ps || ps.maxTotalThreadsPerThreadgroup < 256) {
                NSLog(@"Pipeline %s failed or unsupported: %@",names[k],err); return 1;
            }
            NSUInteger groups = (k == 0) ? 64 : (k == 1 ? 32 : 16);
            if (gemm) std::fill_n(c,M,NAN);
            uint64_t elapsed = 0;
            for (int iter = -1; iter < 5; ++iter) @autoreleasepool {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:ps];
                [enc setBuffer:(gemm ? A : seed) offset:0 atIndex:0];
                [enc setBuffer:(gemm ? B : out) offset:0 atIndex:1];
                if (gemm) [enc setBuffer:C offset:0 atIndex:2];
                NSUInteger gx = (k >= 2) ? 8 : 16, gy = 16;
                for (int rep = 0; rep < 8; ++rep) {
                    [enc dispatchThreadgroups:MTLSizeMake(gx,gy,1)
                        threadsPerThreadgroup:MTLSizeMake(16,16,1)];
                }
                [enc endEncoding];
                uint64_t start = mach_absolute_time();
                [cb commit];
                [cb waitUntilCompleted];
                uint64_t dt = mach_absolute_time()-start;
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    NSLog(@"%s failed: %@",names[k],cb.error); return 1;
                }
                if (iter >= 0) elapsed += dt;
            }
            double sec = elapsed*tick/5.0;
            double ops = 8.0 * (gemm ? 2.0*N*N*N : double(T)*1024*16*8);
            printf("%-20s %9.3f ms  %10.2f GFLOPS",names[k],sec*1e3,ops/sec/1e9);
            if (gemm) {
                double maxErr = 0;
                for (int idx : {0,M/2}) {
                    double ref = 0;
                    for (int j = 0; j < N; ++j)
                        ref += double(a[(idx/N)*N+j])*double(b[j*N+idx%N]);
                    maxErr = std::isfinite(c[idx]) ? std::max(maxErr,std::abs(c[idx]-ref)) : INFINITY;
                }
                double tol = (k == 1 || k == 3) ? 0.05 : 1e-3;
                bool ok = maxErr <= tol;
                valid &= ok;
                printf("  C[0]=%.7g C[%d]=%.7g max_err=%.3g %s",
                       c[0],M/2,c[M/2],maxErr,ok ? "PASS" : "FAIL");
            }
            putchar('\n');
        }
        return valid ? 0 : 1;
    }
}
