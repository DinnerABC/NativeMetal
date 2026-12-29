// GPU Ray Tracing Parity Test (Apple 44 instanced-triangle pattern):
// Runs rtParityKernel on Mac native Metal (default) or on sheng Adreno 740
// (when passed a hot plugin path with NM_V2_TEST_RAYTRACING=1).
//
// Usage:
//   ./rt_gpu_parity <rt_gpu_parity.metallib> <out.rgba32f> [plugin_path]

#define main oldmain
#include "ml_order.mm"
#undef main

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

struct RtParams {
    uint32_t width;
    uint32_t height;
    uint32_t rayMask;
    uint32_t pad;
};

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc < 3) {
            fprintf(stderr, "Usage: %s <rt_gpu_parity.metallib> <out.rgba32f> [plugin_path]\n", argv[0]);
            return 2;
        }
        const char *libPath = argv[1];
        const char *outPath = argv[2];
        const char *pluginPath = (argc >= 4) ? argv[3] : nullptr;

        void *dl = nullptr;
        id<MTLDevice> dev = create_device(pluginPath, &dl);
        if (!dev) { fprintf(stderr, "FAIL: create_device\n"); return 1; }
        fprintf(stderr, "device=%s supportsRaytracing=%d\n",
                dev.name.UTF8String, (int)dev.supportsRaytracing);
        if (!dev.supportsRaytracing) { fprintf(stderr, "FAIL: supportsRaytracing==NO\n"); return 3; }

        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:libPath]] error:&err];
        if (!lib) { NSLog(@"newLibraryWithURL failed: %@", err); return 4; }
        id<MTLFunction> fn = [lib newFunctionWithName:@"rtParityKernel"];
        if (!fn) { fprintf(stderr, "FAIL: rtParityKernel not found\n"); return 5; }
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) { NSLog(@"newComputePipelineStateWithFunction failed: %@", err); return 6; }

        // Build a 12-triangle unit cube BLAS (exercises multi-level BVH2 splits)
        const float cubeVerts[8 * 3] = {
            -1,-1,-1,  1,-1,-1,  1, 1,-1, -1, 1,-1,
            -1,-1, 1,  1,-1, 1,  1, 1, 1, -1, 1, 1,
        };
        const uint16_t cubeIdx[12 * 3] = {
            0,2,1, 0,3,2, // -Z
            4,5,6, 4,6,7, // +Z
            0,1,5, 0,5,4, // -Y
            2,3,7, 2,7,6, // +Y
            0,4,7, 0,7,3, // -X
            1,2,6, 1,6,5, // +X
        };
        id<MTLBuffer> vb = [dev newBufferWithBytes:cubeVerts length:sizeof(cubeVerts) options:MTLResourceStorageModeShared];
        id<MTLBuffer> ib = [dev newBufferWithBytes:cubeIdx length:sizeof(cubeIdx) options:MTLResourceStorageModeShared];

        auto *triGeom = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
        triGeom.vertexBuffer = vb;
        triGeom.vertexStride = 12;
        triGeom.indexBuffer = ib;
        triGeom.indexType = MTLIndexTypeUInt16;
        triGeom.triangleCount = 12;
        triGeom.opaque = YES;

        auto *primDesc = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
        primDesc.geometryDescriptors = @[triGeom];
        MTLAccelerationStructureSizes blasSz = [dev accelerationStructureSizesWithDescriptor:primDesc];
        id<MTLAccelerationStructure> blas = [dev newAccelerationStructureWithSize:blasSz.accelerationStructureSize];
        id<MTLBuffer> scratch = [dev newBufferWithLength:std::max<NSUInteger>(blasSz.buildScratchBufferSize, 65536)
                                                 options:MTLResourceStorageModeShared];

        // 3 instances: left rotated cube, center scaled cube, right masked-out cube
        MTLAccelerationStructureInstanceDescriptor insts[3] = {};
        const float c = cosf(0.5f), s = sinf(0.5f);
        // Instance 0: left (-1.5, 0.2, -1.0), rotated around Y by 0.5 rad, scale 0.8, mask 0x1
        insts[0].transformationMatrix.columns[0] = { 0.8f * c, 0.f, -0.8f * s};
        insts[0].transformationMatrix.columns[1] = { 0.f,      0.8f, 0.f};
        insts[0].transformationMatrix.columns[2] = { 0.8f * s, 0.f,  0.8f * c};
        insts[0].transformationMatrix.columns[3] = {-1.5f,     0.2f,-1.0f};
        insts[0].mask = 0x1u;
        insts[0].accelerationStructureIndex = 0;
        // Instance 1: right (+1.4, -0.1, -0.5), scale (0.7, 1.1, 0.7), mask 0x1
        insts[1].transformationMatrix.columns[0] = { 0.7f, 0.f,  0.f};
        insts[1].transformationMatrix.columns[1] = { 0.f,  1.1f, 0.f};
        insts[1].transformationMatrix.columns[2] = { 0.f,  0.f,  0.7f};
        insts[1].transformationMatrix.columns[3] = { 1.4f,-0.1f,-0.5f};
        insts[1].mask = 0x1u;
        insts[1].accelerationStructureIndex = 0;
        // Instance 2: center (0, 0.5, 1.0) in front, mask 0x2 (filtered out by rayMask=0x1!)
        insts[2].transformationMatrix.columns[0] = { 0.9f, 0.f, 0.f};
        insts[2].transformationMatrix.columns[1] = { 0.f,  0.9f,0.f};
        insts[2].transformationMatrix.columns[2] = { 0.f,  0.f, 0.9f};
        insts[2].transformationMatrix.columns[3] = { 0.f,  0.5f,1.0f};
        insts[2].mask = 0x2u;
        insts[2].accelerationStructureIndex = 0;

        id<MTLBuffer> instBuf = [dev newBufferWithBytes:insts length:sizeof(insts) options:MTLResourceStorageModeShared];
        auto *tlasDesc = [MTLInstanceAccelerationStructureDescriptor descriptor];
        tlasDesc.instancedAccelerationStructures = @[blas];
        tlasDesc.instanceDescriptorBuffer = instBuf;
        tlasDesc.instanceCount = 3;
        MTLAccelerationStructureSizes tlasSz = [dev accelerationStructureSizesWithDescriptor:tlasDesc];
        id<MTLAccelerationStructure> tlas = [dev newAccelerationStructureWithSize:tlasSz.accelerationStructureSize];

        id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLCommandBuffer> cbBuild = [q commandBuffer];
        id<MTLAccelerationStructureCommandEncoder> asEnc = [cbBuild accelerationStructureCommandEncoder];
        [asEnc buildAccelerationStructure:blas descriptor:primDesc scratchBuffer:scratch scratchBufferOffset:0];
        [asEnc buildAccelerationStructure:tlas descriptor:tlasDesc scratchBuffer:scratch scratchBufferOffset:0];
        [asEnc endEncoding];
        [cbBuild commit];
        [cbBuild waitUntilCompleted];
        if (cbBuild.status != MTLCommandBufferStatusCompleted) {
            NSLog(@"AS build failed: %@", cbBuild.error);
            return 7;
        }

        const uint32_t W = 64, H = 64;
        id<MTLBuffer> outBuf = [dev newBufferWithLength:W * H * 16 options:MTLResourceStorageModeShared];
        RtParams params = {W, H, 0x1u, 0u};
        id<MTLBuffer> paramBuf = [dev newBufferWithBytes:&params length:sizeof(params) options:MTLResourceStorageModeShared];

        id<MTLCommandBuffer> cbTrace = [q commandBuffer];
        id<MTLComputeCommandEncoder> ce = [cbTrace computeCommandEncoder];
        [ce setComputePipelineState:pso];
        [ce setBuffer:outBuf offset:0 atIndex:0];
        [ce setAccelerationStructure:tlas atBufferIndex:1];
        [ce setBuffer:paramBuf offset:0 atIndex:2];
        [ce useResource:blas usage:MTLResourceUsageRead];
        [ce dispatchThreads:MTLSizeMake(W, H, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        [ce endEncoding];
        [cbTrace commit];
        [cbTrace waitUntilCompleted];
        if (cbTrace.status != MTLCommandBufferStatusCompleted) {
            NSLog(@"RT trace failed: %@", cbTrace.error);
            return 8;
        }

        const float *px = (const float *)outBuf.contents;
        uint32_t hits = 0, inst0 = 0, inst1 = 0, inst2 = 0, nonfinite = 0;
        double sumDist = 0, sumU = 0, sumV = 0;
        for (uint32_t i = 0; i < W * H; ++i) {
            float d = px[4*i+0], u = px[4*i+1], v = px[4*i+2], code = px[4*i+3];
            if (!std::isfinite(d) || !std::isfinite(u) || !std::isfinite(v) || !std::isfinite(code)) {
                nonfinite++;
                continue;
            }
            if (code > 0.f) {
                hits++;
                sumDist += d; sumU += u; sumV += v;
                int inst = (int)(code / 100.f) - 1;
                if (inst == 0) inst0++;
                else if (inst == 1) inst1++;
                else if (inst == 2) inst2++;
            }
        }
        FILE *f = fopen(outPath, "wb");
        if (!f || fwrite(px, 16, W * H, f) != W * H || fclose(f)) return 9;
        printf("size=%ux%u hits=%u inst0=%u inst1=%u inst2=%u nonfinite=%u sumDist=%.6f sumU=%.6f sumV=%.6f\n",
               W, H, hits, inst0, inst1, inst2, nonfinite, sumDist, sumU, sumV);
        return (hits > 0 && inst0 > 0 && inst1 > 0 && inst2 == 0 && nonfinite == 0) ? 0 : 10;
    }
}
