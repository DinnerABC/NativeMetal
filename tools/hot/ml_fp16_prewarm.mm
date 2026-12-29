// FP16 ML .mtlpackage end-to-end test: measures pipeline creation time
// (with/without NM_MTL4_HMX_PREWARM=1), first-dispatch latency, steady-state
// median latency, weight-mutation cache invalidation, and RPC-failure CPU fallback.
//
// Usage:
//   ./ml_fp16_prewarm [M N K] [plugin_path]
// Defaults: M=128 N=256 K=192 (or pass e.g. 512 512 512).
// Set NM_MTL4_HMX_PREWARM=1 / NM_MTL4_ML_LOG=1 / NATIVE_HEXAGON_LIBCDSPRPC=...

#define main oldmain
#include "ml_order.mm"
#undef main

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

static uint16_t f32_to_f16_bits(float f) {
    __fp16 h = (__fp16)f;
    uint16_t b = 0;
    memcpy(&b, &h, sizeof(b));
    return b;
}

static float f16_bits_to_f32(uint16_t b) {
    __fp16 h = 0;
    memcpy(&h, &b, sizeof(h));
    return (float)h;
}

static void ref_matmul_f16(const uint16_t *A, const uint16_t *B, uint16_t *Y,
                           uint32_t M, uint32_t N, uint32_t K) {
    std::vector<float> row(N);
    for (uint32_t m = 0; m < M; ++m) {
        std::fill(row.begin(), row.end(), 0.0f);
        for (uint32_t k = 0; k < K; ++k) {
            const float av = f16_bits_to_f32(A[(size_t)m * K + k]);
            const uint16_t *bRow = B + (size_t)k * N;
            for (uint32_t n = 0; n < N; ++n) {
                row[n] += av * f16_bits_to_f32(bRow[n]);
            }
        }
        uint16_t *yRow = Y + (size_t)m * N;
        for (uint32_t n = 0; n < N; ++n) yRow[n] = f32_to_f16_bits(row[n]);
    }
}

static NSString *create_temp_fp16_mtlpackage(NSError **err) {
    NSFileManager *fm = [NSFileManager defaultManager];
    NSString *tmpRoot = [NSTemporaryDirectory() stringByAppendingPathComponent:
        [NSString stringWithFormat:@"nmv2-fp16-ml-%u.mtlpackage", arc4random()]];
    NSString *mpsDir = [tmpRoot stringByAppendingPathComponent:@"library.mpsgraphpackage"];
    if (![fm createDirectoryAtPath:mpsDir withIntermediateDirectories:YES attributes:nil error:err])
        return nil;
    NSString *manifestJson = @"{\"mtlpackage\":{\"version\":{\"major\":1,\"minor\":0,\"patch\":0},\"pkgtype\":\"MLLibrary\",\"content\":{\"mpspkgname\":\"library.mpsgraphpackage\"}}}";
    if (![manifestJson writeToFile:[tmpRoot stringByAppendingPathComponent:@"manifest.json"]
                        atomically:YES encoding:NSUTF8StringEncoding error:err])
        return nil;
    NSString *plist = @"<?xml version=\"1.0\" encoding=\"UTF-8\"?><plist version=\"1.0\"><dict><key>Package Version</key><dict><key>6.0.10</key><dict><key>Original</key><string>model_0.mpsgraph</string></dict></dict></dict></plist>";
    if (![plist writeToFile:[mpsDir stringByAppendingPathComponent:@"manifest.plist"]
                 atomically:YES encoding:NSUTF8StringEncoding error:err])
        return nil;
    NSString *mpsBody = @"MLIR20.0.0git mps builtin module func matmul return tensor<*xf16> mps.arg0 inputA mps.arg1 inputB mps.output0 output main";
    if (![mpsBody writeToFile:[mpsDir stringByAppendingPathComponent:@"model_0.mpsgraph"]
                   atomically:YES encoding:NSUTF8StringEncoding error:err])
        return nil;
    return tmpRoot;
}

static double us_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
}

int main(int argc, char **argv) {
    @autoreleasepool {
        uint32_t M = 128, N = 256, K = 192;
        const char *pluginPath = nullptr;
        if (argc >= 4) {
            M = (uint32_t)strtoul(argv[1], nullptr, 10);
            N = (uint32_t)strtoul(argv[2], nullptr, 10);
            K = (uint32_t)strtoul(argv[3], nullptr, 10);
            if (argc >= 5) pluginPath = argv[4];
        } else if (argc == 2) {
            pluginPath = argv[1];
        }

        void *dl = nullptr;
        id<MTLDevice> dev = create_device(pluginPath, &dl);
        if (!dev) {
            fprintf(stderr, "FAIL: create_device failed\n");
            return 1;
        }

        NSError *err = nil;
        NSString *pkgPath = create_temp_fp16_mtlpackage(&err);
        if (!pkgPath) {
            fprintf(stderr, "FAIL: temp .mtlpackage creation failed: %s\n",
                    err ? err.localizedDescription.UTF8String : "unknown");
            return 2;
        }

        id<MTLLibrary> mlLib = [dev newLibraryWithURL:[NSURL fileURLWithPath:pkgPath] error:&err];
        if (!mlLib) {
            fprintf(stderr, "FAIL: newLibraryWithURL failed: %s\n",
                    err ? err.localizedDescription.UTF8String : "unknown");
            [[NSFileManager defaultManager] removeItemAtPath:pkgPath error:nil];
            return 3;
        }

        MTL4LibraryFunctionDescriptor *lfd = [MTL4LibraryFunctionDescriptor new];
        lfd.library = mlLib;
        lfd.name = @"main";

        MTL4MachineLearningPipelineDescriptor *mlDesc = [MTL4MachineLearningPipelineDescriptor new];
        mlDesc.machineLearningFunctionDescriptor = lfd;
        NSInteger dimsA[2] = {(NSInteger)K, (NSInteger)M};
        NSInteger dimsB[2] = {(NSInteger)N, (NSInteger)K};
        NSInteger dimsY[2] = {(NSInteger)N, (NSInteger)M};
        [mlDesc setInputDimensions:[[MTLTensorExtents alloc] initWithRank:2 values:dimsA] atBufferIndex:0];
        [mlDesc setInputDimensions:[[MTLTensorExtents alloc] initWithRank:2 values:dimsB] atBufferIndex:1];

        id<MTL4Compiler> comp = [dev newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&err];
        if (!comp) return 4;

        auto tPso0 = std::chrono::steady_clock::now();
        id<MTL4MachineLearningPipelineState> pso = [comp newMachineLearningPipelineStateWithDescriptor:mlDesc error:&err];
        double psoUs = us_since(tPso0);
        if (!pso) {
            fprintf(stderr, "FAIL: newMachineLearningPipelineStateWithDescriptor failed: %s\n",
                    err ? err.localizedDescription.UTF8String : "unknown");
            [[NSFileManager defaultManager] removeItemAtPath:pkgPath error:nil];
            return 5;
        }

        MTLTensorDescriptor *td = [MTLTensorDescriptor new];
        td.dataType = MTLTensorDataTypeFloat16;
        td.usage = MTLTensorUsageMachineLearning;
        td.resourceOptions = MTLResourceStorageModeShared;

        td.dimensions = [[MTLTensorExtents alloc] initWithRank:2 values:dimsA];
        id<MTLTensor> tA = [dev newTensorWithDescriptor:td error:&err];
        td.dimensions = [[MTLTensorExtents alloc] initWithRank:2 values:dimsB];
        id<MTLTensor> tB = [dev newTensorWithDescriptor:td error:&err];
        td.dimensions = [[MTLTensorExtents alloc] initWithRank:2 values:dimsY];
        id<MTLTensor> tY = [dev newTensorWithDescriptor:td error:&err];
        if (!tA || !tB || !tY) return 6;

        std::vector<uint16_t> hA((size_t)M * K), hB((size_t)K * N), hY((size_t)M * N), hRef((size_t)M * N);
        for (size_t i = 0; i < hA.size(); ++i)
            hA[i] = f32_to_f16_bits(((int)((i * 37u) % 19u) - 9) * 0.0625f);
        for (size_t i = 0; i < hB.size(); ++i)
            hB[i] = f32_to_f16_bits(((int)((i * 53u) % 17u) - 8) * 0.0625f);
        ref_matmul_f16(hA.data(), hB.data(), hRef.data(), M, N, K);

        NSInteger orig0[2] = {0, 0};
        NSInteger strA[2] = {1, (NSInteger)K};
        NSInteger strB[2] = {1, (NSInteger)N};
        NSInteger strY[2] = {1, (NSInteger)N};
        MTLTensorExtents *eOrig0 = [[MTLTensorExtents alloc] initWithRank:2 values:orig0];
        MTLTensorExtents *eStrA = [[MTLTensorExtents alloc] initWithRank:2 values:strA];
        MTLTensorExtents *eStrB = [[MTLTensorExtents alloc] initWithRank:2 values:strB];
        MTLTensorExtents *eStrY = [[MTLTensorExtents alloc] initWithRank:2 values:strY];
        [tA replaceSliceOrigin:eOrig0 sliceDimensions:tA.dimensions withBytes:hA.data() strides:eStrA];
        [tB replaceSliceOrigin:eOrig0 sliceDimensions:tB.dimensions withBytes:hB.data() strides:eStrB];

        MTL4ArgumentTableDescriptor *atd = [MTL4ArgumentTableDescriptor new];
        atd.maxBufferBindCount = 4;
        id<MTL4ArgumentTable> at = [dev newArgumentTableWithDescriptor:atd error:&err];
        [at setResource:tA.gpuResourceID atBufferIndex:0];
        [at setResource:tB.gpuResourceID atBufferIndex:1];
        [at setResource:tY.gpuResourceID atBufferIndex:2];

        MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
        hd.size = pso.intermediatesHeapSize;
        hd.storageMode = MTLStorageModePrivate;
        id<MTLHeap> heap = [dev newHeapWithDescriptor:hd];

        id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueue];
        id<MTL4CommandAllocator> alloc = [dev newCommandAllocator];
        id<MTL4CommandBuffer> cb4 = [dev newCommandBuffer];
        id<MTLSharedEvent> ev = [dev newSharedEvent];
        uint64_t evVal = 0;

        auto dispatchOnce = [&]() -> double {
            auto t0 = std::chrono::steady_clock::now();
            [alloc reset];
            [cb4 beginCommandBufferWithAllocator:alloc];
            id<MTL4MachineLearningCommandEncoder> mlEnc = [cb4 machineLearningCommandEncoder];
            [mlEnc setPipelineState:pso];
            [mlEnc setArgumentTable:at];
            [mlEnc dispatchNetworkWithIntermediatesHeap:heap];
            [mlEnc endEncoding];
            [cb4 endCommandBuffer];
            [q4 commit:&cb4 count:1];
            [q4 signalEvent:ev value:++evVal];
            if (![ev waitUntilSignaledValue:evVal timeoutMS:10000]) return -1.0;
            return us_since(t0);
        };

        auto checkErr = [&](const std::vector<uint16_t> &expected, float &maxErr, uint32_t &badCount) {
            [tY getBytes:hY.data() strides:eStrY fromSliceOrigin:eOrig0 sliceDimensions:tY.dimensions];
            maxErr = 0.0f;
            badCount = 0;
            for (size_t i = 0; i < hY.size(); ++i) {
                float diff = fabsf(f16_bits_to_f32(hY[i]) - f16_bits_to_f32(expected[i]));
                if (!std::isfinite(diff) || diff > 1e-2f) badCount++;
                if (diff > maxErr) maxErr = diff;
            }
        };

        double firstUs = dispatchOnce();
        if (firstUs < 0) return 7;
        float errFirst = 0; uint32_t badFirst = 0;
        checkErr(hRef, errFirst, badFirst);

        std::vector<double> steady;
        for (int i = 0; i < 5; ++i) {
            double u = dispatchOnce();
            if (u < 0) return 8;
            steady.push_back(u);
        }
        std::sort(steady.begin(), steady.end());
        double steadyMed = steady[steady.size() / 2];
        float errSteady = 0; uint32_t badSteady = 0;
        checkErr(hRef, errSteady, badSteady);

        // Mutate last weight in-place to verify cache invalidation
        hB.back() = f32_to_f16_bits(f16_bits_to_f32(hB.back()) + 0.5f);
        [tB replaceSliceOrigin:eOrig0 sliceDimensions:tB.dimensions withBytes:hB.data() strides:eStrB];
        ref_matmul_f16(hA.data(), hB.data(), hRef.data(), M, N, K);
        double mutatedUs = dispatchOnce();
        if (mutatedUs < 0) return 9;
        float errMut = 0; uint32_t badMut = 0;
        checkErr(hRef, errMut, badMut);

        uint64_t htpCnt = 0, fbCnt = 0, dmaAlloc = 0, dmaReuse = 0;
        uint32_t arch = 0, workers = 0;
        if (dl) {
            using FnStats = void (*)(uint64_t *, uint64_t *, uint32_t *, uint32_t *);
            using FnDma = void (*)(uint64_t *, uint64_t *);
            FnStats fnStats = (FnStats)dlsym(dl, "nm_v2_mtl4_ml_get_stats");
            FnDma fnDma = (FnDma)dlsym(dl, "nm_v2_mtl4_ml_get_dma_stats");
            if (fnStats) fnStats(&htpCnt, &fbCnt, &arch, &workers);
            if (fnDma) fnDma(&dmaAlloc, &dmaReuse);
        }

        const char *pw = getenv("NM_MTL4_HMX_PREWARM");
        printf("shape=%ux%ux%u prewarm=%s pso_us=%.1f first_us=%.1f steady_us=%.1f mutated_us=%.1f "
               "max_err=%.6f bad=%u htp=%llu fallback=%llu arch=%u workers=%u dma_alloc=%llu dma_reuse=%llu\n",
               M, N, K, (pw && !strcmp(pw, "1")) ? "1" : "0",
               psoUs, firstUs, steadyMed, mutatedUs,
               std::max({errFirst, errSteady, errMut}), badFirst + badSteady + badMut,
               (unsigned long long)htpCnt, (unsigned long long)fbCnt,
               arch, workers,
               (unsigned long long)dmaAlloc, (unsigned long long)dmaReuse);

        [[NSFileManager defaultManager] removeItemAtPath:pkgPath error:nil];
        return (badFirst + badSteady + badMut) == 0 ? 0 : 10;
    }
}
