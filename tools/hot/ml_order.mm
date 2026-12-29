#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <IOKit/IOKitLib.h>
#include <dlfcn.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <vector>

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

#import <objc/runtime.h>

@interface NSObject (HotPlugin)
- (instancetype)initWithAcceleratorPort:(io_service_t)port;
@end

static id<MTLDevice> create_device(const char *execPath, void **outDl) {
    if (!execPath || !execPath[0]) {
        return MTLCreateSystemDefaultDevice();
    }
    void *dl = dlopen(execPath, RTLD_NOW | RTLD_LOCAL);
    if (!dl) {
        fprintf(stderr, "dlopen(%s) failed: %s\n", execPath, dlerror());
        return nil;
    }
    if (outDl) *outDl = dl;
    Class cls = objc_lookUpClass("NativeAdrenoMetalDevice");
    if (!cls) {
        fprintf(stderr, "NativeAdrenoMetalDevice class not found\n");
        return nil;
    }
    io_service_t svc = IOServiceGetMatchingService(kIOMainPortDefault,
        IOServiceMatching("NativeAdrenoGpuPublished"));
    if (!svc) {
        svc = IOServiceGetMatchingService(kIOMainPortDefault,
            IOServiceMatching("NativeAdrenoGpu"));
    }
    if (!svc) {
        fprintf(stderr, "NativeAdrenoGpu service not found\n");
        return nil;
    }
    id<MTLDevice> dev = (id<MTLDevice>)[[cls alloc] initWithAcceleratorPort:svc];
    IOObjectRelease(svc);
    if (!dev) {
        fprintf(stderr, "initWithAcceleratorPort returned nil\n");
    }
    return dev;
}

static bool run_matmul_case(id<MTLDevice> dev,
                            id<MTLLibrary> mlLib,
                            id<MTL4Compiler> comp,
                            id<MTL4CommandQueue> q4,
                            id<MTL4CommandAllocator> alloc,
                            id<MTL4CommandBuffer> cb4,
                            id<MTLSharedEvent> ev,
                            uint64_t *evVal,
                            uint32_t M, uint32_t K, uint32_t N,
                            int iters,
                            float *outMaxErr,
                            double *outMedUs) {
    NSError *err = nil;
    MTL4LibraryFunctionDescriptor *lfd = [MTL4LibraryFunctionDescriptor new];
    lfd.library = mlLib;
    lfd.name = @"main";

    MTL4MachineLearningPipelineDescriptor *mlDesc = [MTL4MachineLearningPipelineDescriptor new];
    mlDesc.machineLearningFunctionDescriptor = lfd;
    MTL4PipelineOptions *opts = [MTL4PipelineOptions new];
    opts.shaderReflection = MTL4ShaderReflectionBindingInfo;
    mlDesc.options = opts;

    NSInteger dimsA[2] = {(NSInteger)K, (NSInteger)M};
    NSInteger dimsB[2] = {(NSInteger)N, (NSInteger)K};
    [mlDesc setInputDimensions:[[MTLTensorExtents alloc] initWithRank:2 values:dimsA] atBufferIndex:0];
    [mlDesc setInputDimensions:[[MTLTensorExtents alloc] initWithRank:2 values:dimsB] atBufferIndex:1];

    id<MTL4MachineLearningPipelineState> pso = [comp newMachineLearningPipelineStateWithDescriptor:mlDesc error:&err];
    if (!pso) {
        fprintf(stderr, "newMachineLearningPipelineState failed: %s\n", err.description.UTF8String);
        return false;
    }

    MTLTensorDescriptor *td = [MTLTensorDescriptor new];
    td.dataType = MTLTensorDataTypeFloat32;
    td.usage = MTLTensorUsageMachineLearning | MTLTensorUsageCompute;
    td.resourceOptions = MTLResourceStorageModeShared;

    td.dimensions = [[MTLTensorExtents alloc] initWithRank:2 values:dimsA];
    id<MTLTensor> tA = [dev newTensorWithDescriptor:td error:&err];
    td.dimensions = [[MTLTensorExtents alloc] initWithRank:2 values:dimsB];
    id<MTLTensor> tB = [dev newTensorWithDescriptor:td error:&err];
    NSInteger dimsY[2] = {(NSInteger)N, (NSInteger)M};
    td.dimensions = [[MTLTensorExtents alloc] initWithRank:2 values:dimsY];
    id<MTLTensor> tY = [dev newTensorWithDescriptor:td error:&err];
    if (!tA || !tB || !tY) {
        fprintf(stderr, "newTensor failed: %s\n", err.description.UTF8String);
        return false;
    }

    // Deterministic FP16-representable small integers/halves so both FP32 & FP16->MM32 are exact
    std::vector<float> hostA((size_t)M * K), hostB((size_t)K * N), refY((size_t)M * N, 0.0f);
    for (uint32_t i = 0; i < M * K; ++i) hostA[i] = (float)((int)(i % 7) - 3) * 0.25f;
    for (uint32_t i = 0; i < K * N; ++i) hostB[i] = (float)((int)((i * 3) % 5) - 2) * 0.25f;
#ifdef NM_HVX_BENCH
    {
        uint32_t state = 1234567;
        auto sample = [&]() {
            state = state * 1664525u + 1013904223u;
            return (float)((int)(state >> 27)-16) / 32.f;
        };
#else
    if (getenv("FP32_DATA")) {
        uint32_t state = 1234567;
        auto sample = [&]() {
            state = state * 1664525u + 1013904223u;
            return (float)(state >> 8) / 16777216.f - 0.5f;
        };
#endif
        for (auto &v : hostA) v = sample();
        for (auto &v : hostB) v = sample();
    }
    for (uint32_t r = 0; r < M; ++r) {
        for (uint32_t c = 0; c < N; ++c) {
            float acc = 0.0f;
            for (uint32_t k = 0; k < K; ++k) acc += hostA[(size_t)r * K + k] * hostB[(size_t)k * N + c];
            refY[(size_t)r * N + c] = acc;
        }
    }

    NSInteger orig0[2] = {0, 0};
    NSInteger strA[2] = {1, (NSInteger)K}, strB[2] = {1, (NSInteger)N}, strY[2] = {1, (NSInteger)N};
    MTLTensorExtents *eOrig0 = [[MTLTensorExtents alloc] initWithRank:2 values:orig0];
    [tA replaceSliceOrigin:eOrig0 sliceDimensions:tA.dimensions withBytes:hostA.data()
                   strides:[[MTLTensorExtents alloc] initWithRank:2 values:strA]];
    [tB replaceSliceOrigin:eOrig0 sliceDimensions:tB.dimensions withBytes:hostB.data()
                   strides:[[MTLTensorExtents alloc] initWithRank:2 values:strB]];

    MTL4ArgumentTableDescriptor *atd = [MTL4ArgumentTableDescriptor new];
    atd.maxBufferBindCount = 4;
    id<MTL4ArgumentTable> at = [dev newArgumentTableWithDescriptor:atd error:&err];
    [at setResource:tA.gpuResourceID atBufferIndex:0];
    [at setResource:tB.gpuResourceID atBufferIndex:1];
    [at setResource:tY.gpuResourceID atBufferIndex:2];

    MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
    hd.size = pso.intermediatesHeapSize > 0 ? pso.intermediatesHeapSize : 4096;
    hd.storageMode = MTLStorageModePrivate;
    id<MTLHeap> heap = [dev newHeapWithDescriptor:hd];

    bool mixed = getenv("MIXED") != nullptr;
    id<MTLTensor> output = mixed ? [dev newTensorWithDescriptor:td error:&err] : tY;
    td.dimensions = tA.dimensions;
    id<MTLTensor> input = mixed ? [dev newTensorWithDescriptor:td error:&err] : tA;
    if (!output || !input) return false;
    [at setResource:input.gpuResourceID atBufferIndex:0];
    id<MTLResidencySet> rs = [dev newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&err];
    if (!rs || !heap) return false;
    for (id<MTLAllocation> obj in @[tA,tB,tY,output,input,heap]) [rs addAllocation:obj];
    [rs commit]; [q4 addResidencySet:rs];
    std::vector<double> timesUs;
    for (int it = 0; it < (mixed ? 1 : iters); ++it) {
        [alloc reset];
        uint64_t t0 = now_ns();
        [cb4 beginCommandBufferWithAllocator:alloc];
        id<MTLFence> ready = mixed ? [dev newFence] : nil;
        id<MTLFence> done = mixed ? [dev newFence] : nil;
        if (mixed) {
            if (!ready || !done) return false;
            id<MTL4ComputeCommandEncoder> pre = [cb4 computeCommandEncoder];
            [pre copyFromTensor:tA sourceOrigin:eOrig0 sourceDimensions:tA.dimensions
                       toTensor:input destinationOrigin:eOrig0 destinationDimensions:input.dimensions];
            [pre updateFence:ready afterEncoderStages:MTLStageBlit];
            [pre endEncoding];
        }
        id<MTL4MachineLearningCommandEncoder> mlEnc = [cb4 machineLearningCommandEncoder];
        if (!mlEnc) {
            fprintf(stderr, "machineLearningCommandEncoder returned nil\n");
            return false;
        }
        if (mixed) [mlEnc waitForFence:ready beforeEncoderStages:MTLStageMachineLearning];
        if (mixed) [mlEnc barrierAfterQueueStages:MTLStageBlit beforeStages:MTLStageMachineLearning
                                  visibilityOptions:MTL4VisibilityOptionDevice];
        [mlEnc setPipelineState:pso];
        [mlEnc setArgumentTable:at];
        [mlEnc dispatchNetworkWithIntermediatesHeap:heap];
        if (mixed) [mlEnc updateFence:done afterEncoderStages:MTLStageMachineLearning];
        [mlEnc endEncoding];
        if (mixed) {
            id<MTL4ComputeCommandEncoder> copy = [cb4 computeCommandEncoder];
            [copy waitForFence:done beforeEncoderStages:MTLStageBlit];
            [copy barrierAfterQueueStages:MTLStageMachineLearning beforeStages:MTLStageBlit visibilityOptions:MTL4VisibilityOptionDevice];
            [copy copyFromTensor:tY sourceOrigin:eOrig0 sourceDimensions:tY.dimensions
                       toTensor:output destinationOrigin:eOrig0 destinationDimensions:output.dimensions];
            [copy endEncoding];
        }
        [cb4 endCommandBuffer];

        [q4 commit:&cb4 count:1];
        (*evVal)++;
        [q4 signalEvent:ev value:*evVal];
        if (![ev waitUntilSignaledValue:*evVal timeoutMS:5000]) {
            fprintf(stderr, "ML pass timed out\n");
            return false;
        }
        uint64_t t1 = now_ns();
        timesUs.push_back((double)(t1 - t0) / 1000.0);
    }

    [q4 removeResidencySet:rs];
    std::vector<float> outY((size_t)M * N, 0.0f);
    [output getBytes:outY.data() strides:[[MTLTensorExtents alloc] initWithRank:2 values:strY]
 fromSliceOrigin:eOrig0 sliceDimensions:tY.dimensions];

    float maxErr = 0.0f;
    for (size_t i = 0; i < refY.size(); ++i) {
        float diff = fabsf(outY[i] - refY[i]);
        if (!isfinite(diff)) return false;
        if (diff > maxErr) maxErr = diff;
    }
    std::sort(timesUs.begin(), timesUs.end());
    *outMaxErr = maxErr;
    *outMedUs = timesUs[timesUs.size() / 2];
    return maxErr < 1e-3f;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc < 2) {
            fprintf(stderr, "Usage: %s <matrix-multiplication.mtlpackage> [plugin.dylib]\n", argv[0]);
            return 2;
        }
        const char *pkgPath = argv[1];
        const char *pluginPath = (argc >= 3) ? argv[2] : nullptr;
        void *dl = nullptr;
        id<MTLDevice> dev = create_device(pluginPath, &dl);
        if (!dev) return 1;

        printf("device=%s supportsTensors=%d\n", dev.name.UTF8String,
               (int)[dev respondsToSelector:@selector(supportsTensors)]);

        NSError *err = nil;
        id<MTLLibrary> mlLib = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:pkgPath]] error:&err];
        if (!mlLib) {
            fprintf(stderr, "newLibraryWithURL(%s) failed: %s\n", pkgPath, err.description.UTF8String);
            return 1;
        }

        id<MTL4Compiler> comp = [dev newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&err];
        id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueue];
        id<MTL4CommandAllocator> alloc = [dev newCommandAllocator];
        id<MTL4CommandBuffer> cb4 = [dev newCommandBuffer];
        id<MTLSharedEvent> ev = [dev newSharedEvent];
        uint64_t evVal = 0;

        // 1. Test real GPU copyFromTensor blit (4x3 -> 2x2 sub-slice)
        {
            NSInteger d43[2] = {4, 3}, d22[2] = {2, 2}, o0[2] = {0, 0}, o11[2] = {1, 1};
            NSInteger s43[2] = {1, 4}, s22[2] = {1, 2};
            MTLTensorDescriptor *td = [MTLTensorDescriptor new];
            td.dataType = MTLTensorDataTypeFloat32;
            td.usage = MTLTensorUsageCompute | MTLTensorUsageMachineLearning;
            td.resourceOptions = MTLResourceStorageModeShared;
            td.dimensions = [[MTLTensorExtents alloc] initWithRank:2 values:d43];
            id<MTLTensor> tSrc = [dev newTensorWithDescriptor:td error:&err];
            td.dimensions = [[MTLTensorExtents alloc] initWithRank:2 values:d22];
            id<MTLTensor> tDst = [dev newTensorWithDescriptor:td error:&err];
            float src[12];
            for (int i = 0; i < 12; ++i) src[i] = (float)(i + 1);
            [tSrc replaceSliceOrigin:[[MTLTensorExtents alloc] initWithRank:2 values:o0]
                     sliceDimensions:tSrc.dimensions withBytes:src
                             strides:[[MTLTensorExtents alloc] initWithRank:2 values:s43]];
            [alloc reset];
            [cb4 beginCommandBufferWithAllocator:alloc];
            id<MTL4ComputeCommandEncoder> ce4 = [cb4 computeCommandEncoder];
            [ce4 copyFromTensor:tSrc
                   sourceOrigin:[[MTLTensorExtents alloc] initWithRank:2 values:o11]
               sourceDimensions:[[MTLTensorExtents alloc] initWithRank:2 values:d22]
                       toTensor:tDst
              destinationOrigin:[[MTLTensorExtents alloc] initWithRank:2 values:o0]
          destinationDimensions:[[MTLTensorExtents alloc] initWithRank:2 values:d22]];
            [ce4 endEncoding];
            [cb4 endCommandBuffer];
            [q4 commit:&cb4 count:1];
            evVal++;
            [q4 signalEvent:ev value:evVal];
            if (![ev waitUntilSignaledValue:evVal timeoutMS:3000]) {
                fprintf(stderr, "copyFromTensor timed out\n");
                return 1;
            }
            float dst[4] = {0};
            [tDst getBytes:dst strides:[[MTLTensorExtents alloc] initWithRank:2 values:s22]
           fromSliceOrigin:[[MTLTensorExtents alloc] initWithRank:2 values:o0]
           sliceDimensions:tDst.dimensions];
            bool ok = (dst[0] == 6.0f && dst[1] == 7.0f && dst[2] == 10.0f && dst[3] == 11.0f);
            printf("copyFromTensor_2x2=%s vals=[%.1f,%.1f,%.1f,%.1f]\n",
                   ok ? "PASS" : "FAIL", dst[0], dst[1], dst[2], dst[3]);
            if (!ok) return 1;
        }

        // 2. Test Apple's official matrix-multiplication.mtlpackage across 6 sizes (small -> 512^3)
        struct Case { uint32_t M, K, N; int iters; };
#ifdef NM_HVX_BENCH
        Case cases[] = {
            {17,31,13,2}, {64,64,256,3}, {68,128,320,3}, {128,128,128,3},
            {128,192,256,3},{256,256,256,5},{256,512,512,3},{512,512,512,5},
        };
#else
        Case cases[] = {
            {3, 4, 2, 5},
            {17, 31, 13, 3}, {16, 16, 16, 5},
            {64, 64, 64, 5},
            {128, 128, 128, 5},
            {256, 256, 256, 5},
            {512, 512, 512, 3},
        };
#endif
        for (const auto &c : cases) {
            float maxErr = 0.0f;
            double medUs = 0.0;
            bool ok = run_matmul_case(dev, mlLib, comp, q4, alloc, cb4, ev, &evVal,
                                      c.M, c.K, c.N, c.iters, &maxErr, &medUs);
            printf("matmul_%ux%ux%u=%s max_err=%.6f med_us=%.2f\n",
                   c.M, c.K, c.N, ok ? "PASS" : "FAIL", maxErr, medUs);
            if (!ok) return 1;
        }

        if (dl) {
            using FnStats = void (*)(uint64_t *, uint64_t *, uint32_t *, uint32_t *);
            FnStats fnStats = (FnStats)dlsym(dl, "nm_v2_mtl4_ml_get_stats");
            using FnDma = void (*)(uint64_t *, uint64_t *);
            FnDma fnDma = (FnDma)dlsym(dl, "nm_v2_mtl4_ml_get_dma_stats");
            if (fnStats) {
                uint64_t htpD = 0, fbD = 0, dmaA = 0, dmaR = 0;
                uint32_t arch = 0, workers = 0;
                fnStats(&htpD, &fbD, &arch, &workers);
                if (fnDma) fnDma(&dmaA, &dmaR);
                printf("ml_backend_stats htp_dispatches=%llu fallback_dispatches=%llu htp_arch=%u htp_workers=%u dma_allocs=%llu dma_reuses=%llu\n",
                       (unsigned long long)htpD, (unsigned long long)fbD, arch, workers,
                       (unsigned long long)dmaA, (unsigned long long)dmaR);
            }
        }
        printf("ALL_ML_PROBE_PASS\n");
        return 0;
    }
}
