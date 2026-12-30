// SPDX-License-Identifier: BSD-2-Clause-Patent
#import "hot_device.h"
#include <sys/stat.h>
#include <algorithm>
#include <vector>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAIL line %d %s %s\n", __LINE__, #x, \
    err.localizedDescription.UTF8String ?: ""); return 1; } } while (0)

static uint64_t now() { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }

int main(int argc, char **argv) {
  @autoreleasepool {
    setbuf(stdout, nullptr);
    NSError *err = nil;
    auto d = create_device(argc == 2 ? argv[1] : nullptr, nullptr);
    CHECK(argc <= 2 && d);
    CHECK([d supportsFamily:MTLGPUFamilyMetal4]);
    if (argc == 2) {
        struct stat requested{}, loaded{};
        // NativeMetal constructs the real device class dynamically.
        Dl_info info{};
        auto imp = class_getMethodImplementation(object_getClass(d), @selector(newCommandQueue));
        CHECK(imp && dladdr((const void *)imp, &info));
        const char *image = info.dli_fname;
        printf("driver=%s\n", image ?: "(unknown)");
        CHECK(image && !stat(argv[1], &requested) && !stat(image, &loaded) &&
              requested.st_dev == loaded.st_dev && requested.st_ino == loaded.st_ino);
    }
    const auto hz = d.queryTimestampFrequency;
    printf("device=%s Hz=%llu\n", d.name.UTF8String, hz);
    CHECK(hz && [d sizeOfCounterHeapEntry:MTL4CounterHeapTypeTimestamp] == 8);
    auto lib = [d newLibraryWithURL:[NSURL fileURLWithPath:@"p3.metallib"] error:&err];
    auto c = [d newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&err];
    CHECK(lib && c);
    auto fn = [&](NSString *name) {
        auto f = [MTL4LibraryFunctionDescriptor new];
        f.library = lib;
        f.name = name;
        return f;
    };
    auto cd = [MTL4ComputePipelineDescriptor new];
    cd.computeFunctionDescriptor = fn(@"p3compute");
    auto cp = [c newComputePipelineStateWithDescriptor:cd compilerTaskOptions:nil error:&err];
    CHECK(cp);
    auto rd = [MTL4RenderPipelineDescriptor new];
    rd.vertexFunctionDescriptor = fn(@"p3vertex");
    rd.fragmentFunctionDescriptor = fn(@"p3fragment");
    rd.colorAttachments[0].pixelFormat = MTLPixelFormatUnspecialized;
    auto base = [c newRenderPipelineStateWithDescriptor:rd compilerTaskOptions:nil error:&err];
    CHECK(base);
    rd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    id<MTLRenderPipelineState> rp = nil;
    std::vector<uint64_t> times;
    for (int i = 0; i <= 101; ++i) @autoreleasepool {
        uint64_t t = now();
        rp = [c newRenderPipelineStateBySpecializationWithDescriptor:rd pipeline:base error:&err];
        auto dt = now() - t;
        CHECK(rp);
        if (!i) printf("specialization first_ns=%llu ", dt);
        else times.push_back(dt);
    }
    std::sort(times.begin(), times.end());
    printf("warm_p50_ns=%llu warm_p95_ns=%llu\n", times[50], times[95]);
    auto q = [d newMTL4CommandQueue];
    auto cb = [d newCommandBuffer];
    auto ring = @[[d newCommandAllocator], [d newCommandAllocator], [d newCommandAllocator]];
    auto hd = [MTL4CounterHeapDescriptor new];
    hd.count = 3;
    hd.type = MTL4CounterHeapTypeTimestamp;
    auto heap = [d newCounterHeapWithDescriptor:hd error:&err];
    auto priv = [d newBufferWithLength:256 options:MTLResourceStorageModePrivate];
    auto read = [d newBufferWithLength:256 options:MTLResourceStorageModeShared];
    auto output = [d newBufferWithLength:262144 * 4 options:MTLResourceStorageModeShared];
    auto pixels = [d newBufferWithLength:256*256*4 options:MTLResourceStorageModeShared];
    auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                           width:256 height:256 mipmapped:NO];
    td.storageMode = MTLStorageModePrivate;
    td.usage = MTLTextureUsageRenderTarget;
    auto tex = [d newTextureWithDescriptor:td];
    auto rs = [d newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&err];
    auto ad = [MTL4ArgumentTableDescriptor new];
    ad.maxBufferBindCount = 1;
    auto args = [d newArgumentTableWithDescriptor:ad error:&err];
    CHECK(q && cb && heap && priv && read && output && pixels && tex && rs && args);
    for (id x in @[priv, read, output, pixels, tex]) [rs addAllocation:x];
    [rs commit];
    [q addResidencySet:rs];
    [args setAddress:output.gpuAddress atIndex:0];
    std::vector<double> elapsed[2];
    bool grew = false, correct = true;
    for (unsigned frame = 0; frame < 18; ++frame) @autoreleasepool {
        bool heavy = frame % 2;
        id<MTL4CommandAllocator> a = ring[frame % 3];
        auto before = a.allocatedSize;
        [a reset];
        auto reset = a.allocatedSize;
        [heap invalidateCounterRange:NSMakeRange(0,3)];
        memset(read.contents, 0, 24);
        memset(pixels.contents, 0, pixels.length);
        unsigned last = heavy ? 262143 : 63;
        ((unsigned *)output.contents)[last] = 0;
        auto written = [d newFence], resolved = [d newFence];
        CHECK(written && resolved);
        [cb beginCommandBufferWithAllocator:a options:[MTL4CommandBufferOptions new]];
        [cb writeTimestampIntoHeap:heap atIndex:0];
        auto e = [cb computeCommandEncoder];
        [e setComputePipelineState:cp];
        [e setArgumentTable:args];
        [e dispatchThreadgroups:MTLSizeMake(heavy ? 4096 : 1,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        [e writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:heap atIndex:1];
        [e endEncoding];
        auto pass = [MTL4RenderPassDescriptor new];
        pass.colorAttachments[0].texture = tex;
        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        auto r = [cb renderCommandEncoderWithDescriptor:pass];
        [r setRenderPipelineState:rp];
        for (int j = 0; j < (heavy ? 32 : 1); ++j)
            [r drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [r writeTimestampWithGranularity:MTL4TimestampGranularityPrecise afterStage:MTLRenderStageFragment
                                intoHeap:heap atIndex:2];
        [r updateFence:written afterEncoderStages:MTLStageFragment];
        [r endEncoding];
        [cb resolveCounterHeap:heap withRange:NSMakeRange(0,3) intoBuffer:MTL4BufferRange{priv.gpuAddress,24}
                     waitFence:written updateFence:resolved];
        auto blit = [cb computeCommandEncoder];
        [blit waitForFence:resolved beforeEncoderStages:MTLStageBlit];
        [blit copyFromBuffer:priv sourceOffset:0 toBuffer:read destinationOffset:0 size:24];
        [blit copyFromTexture:tex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0)
                   sourceSize:MTLSizeMake(256,256,1) toBuffer:pixels destinationOffset:0
       destinationBytesPerRow:1024 destinationBytesPerImage:262144];
        [blit endEncoding];
        [cb endCommandBuffer];
        auto after = a.allocatedSize;
        grew |= after > reset;
        auto done = dispatch_semaphore_create(0);
        auto opts = [MTL4CommitOptions new];
        __block NSError *failure = nil;
        [opts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
            failure = fb.error;
            dispatch_semaphore_signal(done);
        }];
        [q commit:&cb count:1 options:opts];
        CHECK(!dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 15LL*NSEC_PER_SEC)));
        err = failure;
        CHECK(!err);
        auto data = [heap resolveCounterRange:NSMakeRange(0,3)];
        CHECK(data.length == 24);
        auto t = (const uint64_t *)data.bytes;
        bool equal = !memcmp(data.bytes, read.contents, 24);
        bool ordered = t[0] && t[0] < t[1] && t[1] < t[2];
        auto px = (const uint8_t *)pixels.contents + (128*256+128)*4;
        bool color = px[0] == 255 && abs(int(px[1])-128) <= 1 && !px[2] && px[3] == 255;
        unsigned v = last + 1;
        for (int j=0; j<512; ++j) v = (v ^ (v >> 7))*1664525u + 1013904223u;
        bool compute = ((unsigned *)output.contents)[last] == v;
        correct &= equal && ordered && color && compute;
        double ns = ordered ? double(t[1]-t[0])*1e9/hz : 0;
        if (frame >= 2) elapsed[heavy].push_back(ns);
        printf("frame=%u heavy=%d alloc=%llu/%llu/%llu compute_ns=%.1f render_ns=%.1f private_equal=%d ordered=%d color=%d compute=%d\n",
               frame, heavy, before, reset, after, ns, ordered ? double(t[2]-t[1])*1e9/hz : 0,
               equal, ordered, color, compute);
    }
    for (auto &samples : elapsed) std::sort(samples.begin(), samples.end());
    printf("light_ns=%.1f heavy_ns=%.1f growth=%d correct=%d\n",elapsed[0][4],elapsed[1][4],grew,correct);
    CHECK(correct && elapsed[1][4] > 2*elapsed[0][4]);
    // Apple may reserve its heaps at creation time.
    if (argc == 2) CHECK(grew);
    return 0;
  }
}
