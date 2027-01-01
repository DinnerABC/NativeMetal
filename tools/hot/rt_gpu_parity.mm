// GPU Ray Tracing Parity Test for Apple 44 (instanced triangles),
// Apple 47 (instance + primitive motion blur + world_space_data),
// and Apple 48 (Catmull-Rom round curves).
//
// Usage:
//   ./rt_gpu_parity <rt_gpu_parity.metallib> <out_prefix> [plugin_path]
// Writes <out_prefix>-44.rgba32f, <out_prefix>-47.rgba32f, <out_prefix>-48.rgba32f.

#define main oldmain
#include "ml_order.mm"
#undef main

#include <sys/stat.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

struct RtParams {
    uint32_t width;
    uint32_t height;
    uint32_t rayMask;
    float time;
};

static int dump_and_report(const char *tag, const std::string &path, const float *px, uint32_t W, uint32_t H) {
    uint32_t hits = 0, inst0 = 0, inst1 = 0, inst2 = 0, nonfinite = 0;
    double sum0 = 0, sum1 = 0, sum2 = 0;
    for (uint32_t i = 0; i < W * H; ++i) {
        float a = px[4*i+0], b = px[4*i+1], c = px[4*i+2], code = px[4*i+3];
        if (!std::isfinite(a) || !std::isfinite(b) || !std::isfinite(c) || !std::isfinite(code)) {
            nonfinite++;
            continue;
        }
        if (code > 0.f) {
            hits++;
            sum0 += a; sum1 += b; sum2 += c;
            int inst = (int)(code / 100.f) - 1;
            if (inst == 0) inst0++;
            else if (inst == 1) inst1++;
            else if (inst == 2) inst2++;
        }
    }
    FILE *f = fopen(path.c_str(), "wb");
    if (!f || fwrite(px, 16, W * H, f) != W * H || fclose(f)) return 9;
    printf("%s size=%ux%u hits=%u inst0=%u inst1=%u inst2=%u nonfinite=%u sum0=%.6f sum1=%.6f sum2=%.6f\n",
           tag, W, H, hits, inst0, inst1, inst2, nonfinite, sum0, sum1, sum2);
    return (hits > 0 && nonfinite == 0) ? 0 : 10;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc < 3) {
            fprintf(stderr, "Usage: %s <rt_gpu_parity.metallib> <out_prefix> [plugin_path]\n", argv[0]);
            return 2;
        }
        const char *libPath = argv[1];
        const std::string outPrefix = argv[2];
        const char *pluginPath = (argc >= 4) ? argv[3] : nullptr;

        void *dl = nullptr;
        id<MTLDevice> dev = create_device(pluginPath, &dl);
        if (!dev) { fprintf(stderr, "FAIL: create_device\n"); return 1; }
        fprintf(stderr, "device=%s supportsRaytracing=%d supportsPrimitiveMotionBlur=%d\n",
                dev.name.UTF8String, (int)dev.supportsRaytracing, (int)dev.supportsPrimitiveMotionBlur);
        if (!dev.supportsRaytracing) return 3;
        if (pluginPath) {
            Dl_info symbol{};
            struct stat expected{}, actual{};
            auto imp = class_getMethodImplementation(object_getClass(dev), @selector(newCommandQueue));
            if (!imp || !dladdr((const void *)imp, &symbol) || !symbol.dli_fname ||
                stat(pluginPath, &expected) || stat(symbol.dli_fname, &actual) ||
                expected.st_dev != actual.st_dev || expected.st_ino != actual.st_ino) return 17;
        }

        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:libPath]] error:&err];
        if (!lib) { NSLog(@"newLibraryWithURL failed: %@", err); return 4; }

        auto makePso = [&](NSString *name) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [lib newFunctionWithName:name];
            if (!fn) { fprintf(stderr, "FAIL: %s not found\n", name.UTF8String); return nil; }
            NSError *e = nil;
            id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&e];
            if (!p) NSLog(@"PSO %@ failed: %@", name, e);
            return p;
        };
        id<MTLComputePipelineState> pso44 = makePso(@"rtParityKernel");
        id<MTLComputePipelineState> pso47 = makePso(@"rtParityMotionKernel");
        id<MTLComputePipelineState> pso48 = makePso(@"rtParityCurveKernel");
        if (!pso44 || !pso47 || !pso48) return 6;

        id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLBuffer> scratch = [dev newBufferWithLength:262144 options:MTLResourceStorageModeShared];
        const uint32_t W = 64, H = 64;
        id<MTLBuffer> outBuf = [dev newBufferWithLength:W * H * 16 options:MTLResourceStorageModeShared];

        const float cubeVerts[8 * 3] = {
            -1,-1,-1,  1,-1,-1,  1, 1,-1, -1, 1,-1,
            -1,-1, 1,  1,-1, 1,  1, 1, 1, -1, 1, 1,
        };
        const uint16_t cubeIdx[12 * 3] = {
            0,2,1, 0,3,2, 4,5,6, 4,6,7, 0,1,5, 0,5,4,
            2,3,7, 2,7,6, 0,4,7, 0,7,3, 1,2,6, 1,6,5,
        };
        id<MTLBuffer> vb = [dev newBufferWithBytes:cubeVerts length:sizeof(cubeVerts) options:MTLResourceStorageModeShared];
        id<MTLBuffer> ib = [dev newBufferWithBytes:cubeIdx length:sizeof(cubeIdx) options:MTLResourceStorageModeShared];

        // ---- Case 44: Instanced Static Triangles ----
        {
            auto *triGeom = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
            triGeom.vertexBuffer = vb; triGeom.vertexStride = 12;
            triGeom.indexBuffer = ib; triGeom.indexType = MTLIndexTypeUInt16;
            triGeom.triangleCount = 12; triGeom.opaque = YES;
            auto *primDesc = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
            primDesc.geometryDescriptors = @[triGeom];
            id<MTLAccelerationStructure> blas = [dev newAccelerationStructureWithSize:[dev accelerationStructureSizesWithDescriptor:primDesc].accelerationStructureSize];

            MTLAccelerationStructureInstanceDescriptor insts[3] = {};
            const float c = cosf(0.5f), s = sinf(0.5f);
            insts[0].transformationMatrix.columns[0] = { 0.8f*c, 0.f, -0.8f*s};
            insts[0].transformationMatrix.columns[1] = { 0.f,    0.8f, 0.f};
            insts[0].transformationMatrix.columns[2] = { 0.8f*s, 0.f,  0.8f*c};
            insts[0].transformationMatrix.columns[3] = {-1.5f,   0.2f,-1.0f};
            insts[0].mask = 0x1u; insts[0].accelerationStructureIndex = 0;

            insts[1].transformationMatrix.columns[0] = { 0.7f, 0.f,  0.f};
            insts[1].transformationMatrix.columns[1] = { 0.f,  1.1f, 0.f};
            insts[1].transformationMatrix.columns[2] = { 0.f,  0.f,  0.7f};
            insts[1].transformationMatrix.columns[3] = { 1.4f,-0.1f,-0.5f};
            insts[1].mask = 0x1u; insts[1].accelerationStructureIndex = 0;

            insts[2].transformationMatrix.columns[0] = { 0.9f, 0.f, 0.f};
            insts[2].transformationMatrix.columns[1] = { 0.f,  0.9f,0.f};
            insts[2].transformationMatrix.columns[2] = { 0.f,  0.f, 0.9f};
            insts[2].transformationMatrix.columns[3] = { 0.f,  0.5f,1.0f};
            insts[2].mask = 0x2u; insts[2].accelerationStructureIndex = 0;

            id<MTLBuffer> instBuf = [dev newBufferWithBytes:insts length:sizeof(insts) options:MTLResourceStorageModeShared];
            auto *tlasDesc = [MTLInstanceAccelerationStructureDescriptor descriptor];
            tlasDesc.instancedAccelerationStructures = @[blas];
            tlasDesc.instanceDescriptorBuffer = instBuf;
            tlasDesc.instanceCount = 3;
            id<MTLAccelerationStructure> tlas = [dev newAccelerationStructureWithSize:[dev accelerationStructureSizesWithDescriptor:tlasDesc].accelerationStructureSize];

            id<MTLCommandBuffer> cb = [q commandBuffer];
            auto asEnc = [cb accelerationStructureCommandEncoder];
            [asEnc buildAccelerationStructure:blas descriptor:primDesc scratchBuffer:scratch scratchBufferOffset:0];
            [asEnc buildAccelerationStructure:tlas descriptor:tlasDesc scratchBuffer:scratch scratchBufferOffset:0];
            [asEnc endEncoding];
            [cb commit]; [cb waitUntilCompleted];

            for (unsigned mask : {1u, 2u, 0u}) {
            RtParams p = {W, H, mask, 0.f};
            id<MTLBuffer> pb = [dev newBufferWithBytes:&p length:sizeof(p) options:MTLResourceStorageModeShared];
            id<MTLCommandBuffer> cb2 = [q commandBuffer];
            auto ce = [cb2 computeCommandEncoder];
            [ce setComputePipelineState:pso44];
            [ce setBuffer:outBuf offset:0 atIndex:0];
            [ce setAccelerationStructure:tlas atBufferIndex:1];
            [ce setBuffer:pb offset:0 atIndex:2];
            [ce useResource:blas usage:MTLResourceUsageRead];
            [ce dispatchThreads:MTLSizeMake(W, H, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
            [ce endEncoding];
            [cb2 commit]; [cb2 waitUntilCompleted];
            if (cb2.status != MTLCommandBufferStatusCompleted) return 11;
            const auto *px=(const float *)outBuf.contents;
            unsigned hits=0;
            for(unsigned i=0;i<W*H;i++) {
                float code=px[i*4+3];
                if (!std::isfinite(code) || code<0) return 17;
                if (!code) { if (px[i*4]!=0) return 18; continue; }
                unsigned instance=unsigned(code/100);
                if (!mask || (mask==1 ? (instance!=1 && instance!=2) : instance!=3)) return 19;
                ++hits;
            }
            if ((mask!=0)!=(hits!=0)) return 20;
            printf("instance mask=%u hits=%u PASS\n",mask,hits);
            if (mask==1 && dump_and_report("case44", outPrefix + "-44.rgba32f", (const float *)outBuf.contents, W, H)) return 12;
            }
        }

        // ---- Case 47: Instance Motion + Primitive Motion Blur ----
        {
            float cubeVertsKf1[8 * 3];
            for (int i = 0; i < 8; ++i) {
                cubeVertsKf1[3*i+0] = cubeVerts[3*i+0] * 1.3f;
                cubeVertsKf1[3*i+1] = cubeVerts[3*i+1] * 0.8f + 0.4f;
                cubeVertsKf1[3*i+2] = cubeVerts[3*i+2] - 0.6f;
            }
            id<MTLBuffer> vb1 = [dev newBufferWithBytes:cubeVertsKf1 length:sizeof(cubeVertsKf1) options:MTLResourceStorageModeShared];
            auto *kf0 = [MTLMotionKeyframeData data]; kf0.buffer = vb;
            auto *kf1 = [MTLMotionKeyframeData data]; kf1.buffer = vb1;
            auto *mTriGeom = [MTLAccelerationStructureMotionTriangleGeometryDescriptor descriptor];
            mTriGeom.vertexBuffers = @[kf0, kf1];
            mTriGeom.vertexStride = 12;
            mTriGeom.indexBuffer = ib; mTriGeom.indexType = MTLIndexTypeUInt16;
            mTriGeom.triangleCount = 12; mTriGeom.opaque = YES;
            auto *mPrimDesc = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
            mPrimDesc.geometryDescriptors = @[mTriGeom];
            mPrimDesc.motionKeyframeCount = 2;
            mPrimDesc.motionStartTime = 0.f; mPrimDesc.motionEndTime = 1.f;
            mPrimDesc.motionStartBorderMode = MTLMotionBorderModeClamp;
            mPrimDesc.motionEndBorderMode = MTLMotionBorderModeClamp;
            id<MTLAccelerationStructure> mBlas = [dev newAccelerationStructureWithSize:[dev accelerationStructureSizesWithDescriptor:mPrimDesc].accelerationStructureSize];

            MTLPackedFloat4x3 xfs[2] = {};
            xfs[0].columns[0] = {0.8f, 0.f, 0.f}; xfs[0].columns[1] = {0.f, 0.8f, 0.f};
            xfs[0].columns[2] = {0.f, 0.f, 0.8f}; xfs[0].columns[3] = {-1.2f, -0.2f, 0.0f};
            const float c = cosf(0.6f), s = sinf(0.6f);
            xfs[1].columns[0] = {0.8f*c, 0.f, -0.8f*s}; xfs[1].columns[1] = {0.f, 0.8f, 0.f};
            xfs[1].columns[2] = {0.8f*s, 0.f,  0.8f*c}; xfs[1].columns[3] = { 1.2f, 0.2f, -1.0f};
            id<MTLBuffer> xfBuf = [dev newBufferWithBytes:xfs length:sizeof(xfs) options:MTLResourceStorageModeShared];

            MTLAccelerationStructureMotionInstanceDescriptor mi = {};
            mi.accelerationStructureIndex = 0; mi.mask = 0xFFu;
            mi.motionTransformsStartIndex = 0; mi.motionTransformsCount = 2;
            mi.motionStartTime = 0.f; mi.motionEndTime = 1.f;
            mi.motionStartBorderMode = MTLMotionBorderModeClamp;
            mi.motionEndBorderMode = MTLMotionBorderModeClamp;
            id<MTLBuffer> miBuf = [dev newBufferWithBytes:&mi length:sizeof(mi) options:MTLResourceStorageModeShared];

            auto *mTlasDesc = [MTLInstanceAccelerationStructureDescriptor descriptor];
            mTlasDesc.instancedAccelerationStructures = @[mBlas];
            mTlasDesc.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeMotion;
            mTlasDesc.instanceDescriptorBuffer = miBuf;
            mTlasDesc.instanceCount = 1;
            mTlasDesc.motionTransformBuffer = xfBuf;
            mTlasDesc.motionTransformCount = 2;
            id<MTLAccelerationStructure> mTlas = [dev newAccelerationStructureWithSize:[dev accelerationStructureSizesWithDescriptor:mTlasDesc].accelerationStructureSize];

            id<MTLCommandBuffer> cb = [q commandBuffer];
            auto asEnc = [cb accelerationStructureCommandEncoder];
            [asEnc buildAccelerationStructure:mBlas descriptor:mPrimDesc scratchBuffer:scratch scratchBufferOffset:0];
            [asEnc buildAccelerationStructure:mTlas descriptor:mTlasDesc scratchBuffer:scratch scratchBufferOffset:0];
            [asEnc endEncoding];
            [cb commit]; [cb waitUntilCompleted];

            RtParams p = {W, H, 0xFFu, 0.5f};
            id<MTLBuffer> pb = [dev newBufferWithBytes:&p length:sizeof(p) options:MTLResourceStorageModeShared];
            id<MTLCommandBuffer> cb2 = [q commandBuffer];
            auto ce = [cb2 computeCommandEncoder];
            [ce setComputePipelineState:pso47];
            [ce setBuffer:outBuf offset:0 atIndex:0];
            [ce setAccelerationStructure:mTlas atBufferIndex:1];
            [ce setBuffer:pb offset:0 atIndex:2];
            [ce useResource:mBlas usage:MTLResourceUsageRead];
            [ce dispatchThreads:MTLSizeMake(W, H, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
            [ce endEncoding];
            [cb2 commit]; [cb2 waitUntilCompleted];
            if (cb2.status != MTLCommandBufferStatusCompleted) return 13;
            if (dump_and_report("case47", outPrefix + "-47.rgba32f", (const float *)outBuf.contents, W, H)) return 14;
        }

        // ---- Case 48: Catmull-Rom Round Curves ----
        {
            const float cp[5 * 3] = {
                -2.4f, -0.8f, -1.0f,
                -1.4f, -0.5f, -0.5f,
                 0.0f,  0.7f,  0.0f,
                 1.4f, -0.5f, -0.5f,
                 2.4f, -0.8f, -1.0f,
            };
            const float rad[5] = {0.22f, 0.28f, 0.35f, 0.28f, 0.22f};
            const uint16_t cidx[2] = {0, 1};
            id<MTLBuffer> cpb = [dev newBufferWithBytes:cp length:sizeof(cp) options:MTLResourceStorageModeShared];
            id<MTLBuffer> rb  = [dev newBufferWithBytes:rad length:sizeof(rad) options:MTLResourceStorageModeShared];
            id<MTLBuffer> cib = [dev newBufferWithBytes:cidx length:sizeof(cidx) options:MTLResourceStorageModeShared];

            auto *cGeom = [MTLAccelerationStructureCurveGeometryDescriptor descriptor];
            cGeom.controlPointBuffer = cpb; cGeom.controlPointCount = 5; cGeom.controlPointStride = 12;
            cGeom.radiusBuffer = rb; cGeom.radiusStride = 4;
            cGeom.indexBuffer = cib; cGeom.indexType = MTLIndexTypeUInt16;
            cGeom.segmentCount = 2; cGeom.segmentControlPointCount = 4;
            cGeom.curveBasis = MTLCurveBasisCatmullRom;
            cGeom.curveType = MTLCurveTypeRound;
            cGeom.curveEndCaps = MTLCurveEndCapsSphere;
            cGeom.opaque = YES;
            auto *cPrimDesc = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
            cPrimDesc.geometryDescriptors = @[cGeom];
            id<MTLAccelerationStructure> cBlas = [dev newAccelerationStructureWithSize:[dev accelerationStructureSizesWithDescriptor:cPrimDesc].accelerationStructureSize];

            MTLAccelerationStructureInstanceDescriptor ci = {};
            ci.transformationMatrix.columns[0] = {1,0,0}; ci.transformationMatrix.columns[1] = {0,1,0};
            ci.transformationMatrix.columns[2] = {0,0,1}; ci.transformationMatrix.columns[3] = {0,0,0};
            ci.mask = 0xFFu; ci.accelerationStructureIndex = 0;
            id<MTLBuffer> ciBuf = [dev newBufferWithBytes:&ci length:sizeof(ci) options:MTLResourceStorageModeShared];
            auto *cTlasDesc = [MTLInstanceAccelerationStructureDescriptor descriptor];
            cTlasDesc.instancedAccelerationStructures = @[cBlas];
            cTlasDesc.instanceDescriptorBuffer = ciBuf;
            cTlasDesc.instanceCount = 1;
            id<MTLAccelerationStructure> cTlas = [dev newAccelerationStructureWithSize:[dev accelerationStructureSizesWithDescriptor:cTlasDesc].accelerationStructureSize];

            id<MTLCommandBuffer> cb = [q commandBuffer];
            auto asEnc = [cb accelerationStructureCommandEncoder];
            [asEnc buildAccelerationStructure:cBlas descriptor:cPrimDesc scratchBuffer:scratch scratchBufferOffset:0];
            [asEnc buildAccelerationStructure:cTlas descriptor:cTlasDesc scratchBuffer:scratch scratchBufferOffset:0];
            [asEnc endEncoding];
            [cb commit]; [cb waitUntilCompleted];

            RtParams p = {W, H, 0xFFu, 0.f};
            id<MTLBuffer> pb = [dev newBufferWithBytes:&p length:sizeof(p) options:MTLResourceStorageModeShared];
            id<MTLCommandBuffer> cb2 = [q commandBuffer];
            auto ce = [cb2 computeCommandEncoder];
            [ce setComputePipelineState:pso48];
            [ce setBuffer:outBuf offset:0 atIndex:0];
            [ce setAccelerationStructure:cTlas atBufferIndex:1];
            [ce setBuffer:pb offset:0 atIndex:2];
            [ce useResource:cBlas usage:MTLResourceUsageRead];
            [ce dispatchThreads:MTLSizeMake(W, H, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
            [ce endEncoding];
            [cb2 commit]; [cb2 waitUntilCompleted];
            if (cb2.status != MTLCommandBufferStatusCompleted) return 15;
            if (dump_and_report("case48", outPrefix + "-48.rgba32f", (const float *)outBuf.contents, W, H)) return 16;
        }

        return 0;
    }
}
