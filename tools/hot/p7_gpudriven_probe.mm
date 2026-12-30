// SPDX-License-Identifier: BSD-2-Clause-Patent
#import "hot_device.h"
#include <sys/stat.h>
#include <vector>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAIL line %d %s %s\n", __LINE__, #x, \
    err.localizedDescription.UTF8String ?: ""); return 1; } } while (0)

@protocol NM7Arena
- (BOOL)nmv2BindIndexArena:(id<MTLBuffer>)arena;
@end
@protocol NM7Diagnostics
- (NSArray<NSNumber *> *)nmv2EncodingCounts;
@end
static NSArray *counts(id cb) {
    return [cb respondsToSelector:@selector(nmv2EncodingCounts)] ?
        [(id<NM7Diagnostics>)cb nmv2EncodingCounts] : nil;
}


static int probe(id<MTLDevice> dev) {
    NSError *err = nil;
    auto q = [dev newMTL4CommandQueue];
    auto rs = [dev newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&err];
    CHECK(q && rs);
    [q addResidencySet:rs];
    auto begin = [&] {
        auto cb = [dev newCommandBuffer];
        [cb beginCommandBufferWithAllocator:[dev newCommandAllocator]];
        return cb;
    };
    auto submit = [&](id<MTL4CommandBuffer> cb) {
        [cb endCommandBuffer];
        auto done = dispatch_semaphore_create(0);
        auto opts = [MTL4CommitOptions new];
        __block NSError *failure = nil;
        [opts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
            failure = fb.error;
            dispatch_semaphore_signal(done);
        }];
        [q commit:&cb count:1 options:opts];
        if (dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 15LL*NSEC_PER_SEC))) return false;
        err = failure;
        return !failure;
    };
    // Exercise counters even on installed versions without chain support.
    auto desc = [MTL4CounterHeapDescriptor new];
    desc.type = MTL4CounterHeapTypeTimestamp;
    desc.count = 16;
    auto heap = [dev newCounterHeapWithDescriptor:desc error:&err];
    auto priv = [dev newBufferWithLength:256 options:MTLResourceStorageModePrivate];
    auto read = [dev newBufferWithLength:128 options:MTLResourceStorageModeShared];
    auto fence = [dev newFence];
    CHECK(heap && priv && read.contents && fence && priv.storageMode == MTLStorageModePrivate);
    [rs addAllocation:priv];
    [rs addAllocation:read];
    [rs commit];
    auto cb = begin();
    for (NSUInteger i=0; i<16; ++i) [cb writeTimestampIntoHeap:heap atIndex:i];
    [cb resolveCounterHeap:heap withRange:NSMakeRange(0,16) intoBuffer:MTL4BufferRange{priv.gpuAddress+32,128}
                 waitFence:nil updateFence:fence];
    auto sampleStats = counts(cb);
    if (sampleStats) CHECK([sampleStats[3] intValue]==16 && ![sampleStats[2] intValue]);
    printf("gpu_scale=%d\n",sampleStats?[sampleStats[3] intValue]:-1);
    auto blit = [cb computeCommandEncoder];
    [blit waitForFence:fence beforeEncoderStages:MTLStageBlit];
    [blit copyFromBuffer:priv sourceOffset:32 toBuffer:read destinationOffset:0 size:128];
    [blit endEncoding];
    CHECK(submit(cb));
    auto data = [heap resolveCounterRange:NSMakeRange(0,16)];
    CHECK(data.length == 128);
    auto t = (const uint64_t *)data.bytes;
    bool ordered = t[0] != 0;
    for (int i=1; i<16; ++i) ordered &= t[i] > t[i-1];
    bool equal = !memcmp(t, read.contents,128);
    printf("timestamps=16 monotonic=%d private_equal=%d\n", ordered, equal);
    for (int i=0; i<16; ++i) printf("t%d=%llu\n",i,(unsigned long long)t[i]);
    CHECK(ordered && equal);

    // Concurrent CPU producers, alternating GPU dependencies. Bound outstanding
    // requests and check both timelines, including intermediate values.
    auto other = [dev newMTL4CommandQueue];
    auto a = [dev newSharedEvent], b = [dev newSharedEvent];
    CHECK(other && a && b);
    for (uint64_t start=0;start<256;start+=16) {
        dispatch_apply(2,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^(size_t lane) {
            for (uint64_t k=start+1;k<=start+16;k++) {
                if (lane) {
                    [other waitForEvent:a value:k];
                    [other signalEvent:b value:k];
                } else {
                    if (k>1) [q waitForEvent:b value:k-1];
                    [q signalEvent:a value:k];
                }
            }
        });
        CHECK([b waitUntilSignaledValue:start+16 timeoutMS:15000]);
        CHECK(a.signaledValue == start+16 && b.signaledValue == start+16);
    }
    printf("events=256/256 queues=2 errors=0\n");
    auto allocator = [dev newCommandAllocator];
    CHECK(allocator);
    uint64_t high = 0, initial = rs.allocatedSize;
    for (int frame=0;frame<500;frame++) @autoreleasepool {
        [allocator reset];
        auto tmp = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
        CHECK(tmp.contents);
        [rs addAllocation:tmp];
        [rs commit];
        [cb beginCommandBufferWithAllocator:allocator];
        [cb useResidencySet:rs];
        auto enc = [cb computeCommandEncoder];
        [enc fillBuffer:tmp range:NSMakeRange(0,256) value:(uint8_t)frame];
        [enc endEncoding];
        CHECK(submit(cb));
        for (int j=0;j<256;j++) CHECK(((uint8_t *)tmp.contents)[j] == (uint8_t)frame);
        [rs removeAllocation:tmp];
        [rs commit];
        CHECK(rs.allocatedSize == initial);
        if (frame < 32) high = MAX(high,allocator.allocatedSize);
        else CHECK(allocator.allocatedSize <= high);
    }
    printf("frames=500 allocator_high=%llu residency=%llu errors=0\n",high,initial);
    auto lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:@"p7.metallib"] error:&err];
    CHECK(lib);
    for (int indexed=0;indexed<2;indexed++) {
        auto fn = [lib newFunctionWithName:indexed ? @"generateIndexed" : @"generateDraws"];
        CHECK(fn);
        auto cs = [dev newComputePipelineStateWithFunction:fn error:&err];
        auto pd = [MTLRenderPipelineDescriptor new];
        pd.vertexFunction = [lib newFunctionWithName:@"stripe"];
        pd.fragmentFunction = [lib newFunctionWithName:@"red"];
        pd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        pd.supportIndirectCommandBuffers = YES;
        auto pipeline = [dev newRenderPipelineStateWithDescriptor:pd error:&err];
        CHECK(cs && pipeline);
        auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
            width:64 height:16 mipmapped:NO];
        td.storageMode = MTLStorageModeShared;
        td.usage = MTLTextureUsageRenderTarget;
        auto color = [dev newTextureWithDescriptor:td];
        auto d = [MTLIndirectCommandBufferDescriptor new];
        d.inheritPipelineState = d.inheritBuffers = YES;
        d.commandTypes = indexed ? MTLIndirectCommandTypeDrawIndexed : MTLIndirectCommandTypeDraw;
        auto icb = [dev newIndirectCommandBufferWithDescriptor:d maxCommandCount:4 options:0];
        auto args = [fn newArgumentEncoderWithBufferIndex:0];
        CHECK(icb && args && color && args.encodedLength);
        auto buf = [dev newBufferWithLength:args.encodedLength options:0];
        CHECK(buf.contents);
        [args setArgumentBuffer:buf offset:0];
        [args setIndirectCommandBuffer:icb atIndex:0];
        auto ad = [MTL4ArgumentTableDescriptor new];
        ad.maxBufferBindCount = 2;
        auto table = [dev newArgumentTableWithDescriptor:ad error:&err];
        CHECK(table);
        [table setAddress:buf.gpuAddress atIndex:0];
        if (indexed) {
            auto indices = [dev newBufferWithLength:24*sizeof(uint32_t) options:0];
            CHECK(indices.contents);
            for (unsigned i=0; i<24; i++) ((uint32_t *)indices.contents)[i]=i;
            if ([icb respondsToSelector:@selector(nmv2BindIndexArena:)])
                CHECK([(id<NM7Arena>)icb nmv2BindIndexArena:indices]);
            [table setAddress:indices.gpuAddress atIndex:1];
            [rs addAllocation:indices];
        }
        [rs addAllocation:icb];
        [rs addAllocation:color];
        [rs addAllocation:buf];
        [rs commit];
        auto pass = [MTL4RenderPassDescriptor new];
        pass.colorAttachments[0].texture = color;
        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass.colorAttachments[0].clearColor = MTLClearColorMake(0,0,0,1);
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        for (int split=0;split<2;split++) {
            [icb resetWithRange:NSMakeRange(0,4)];
            cb = begin();
            auto ce = [cb computeCommandEncoder];
            [ce setComputePipelineState:cs];
            [ce setArgumentTable:table];
            [ce dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(4,1,1)];
            [ce endEncoding];
            if (split) {
                [cb endCommandBuffer];
                [q commit:&cb count:1];
                cb = begin();
            }
            auto re = [cb renderCommandEncoderWithDescriptor:pass];
            [re barrierAfterQueueStages:MTLStageDispatch beforeStages:MTLStageVertex
                visibilityOptions:MTL4VisibilityOptionDevice];
            [re setRenderPipelineState:pipeline];
            [re executeCommandsInBuffer:icb withRange:NSMakeRange(0,4)];
            [re endEncoding];
            auto stats = counts(cb);
            if (stats) CHECK([stats[0] intValue]==4 && ![stats[1] intValue] && ![stats[2] intValue]);
            CHECK(submit(cb));
            uint32_t pixels[1024]{};
            [color getBytes:pixels bytesPerRow:256 fromRegion:MTLRegionMake2D(0,0,64,16) mipmapLevel:0];
            unsigned bad = 0;
            for (unsigned j=0;j<1024;j++) bad += pixels[j] != ((j & 16) ? 0xff000000u : 0xff0000ffu);
            printf("icb=%s indexed=%d errors=%u draws=%d readbacks=%d segs=%d\n",split?"cross":"same",indexed,bad,
                stats?[stats[0] intValue]:-1,stats?[stats[1] intValue]:-1,stats?[stats[2] intValue]:-1);
            CHECK(!bad);
        }
    }
    puts("p7 total_errors=0");
    return 0;
}
int main(int argc, char **argv) {
  @autoreleasepool {
    setbuf(stdout, nullptr);
    NSError *err = nil;
    CHECK(argc == 1 || argc == 2);
    auto dev = create_device(argc == 2 ? argv[1] : nullptr, nullptr);
    CHECK(dev);
    CHECK([dev supportsFamily:MTLGPUFamilyMetal4]);
    if (argc == 2) {
        struct stat expected{}, actual{};
        Dl_info info{};
        auto imp = class_getMethodImplementation(object_getClass(dev), @selector(newCommandQueue));
        CHECK(imp && dladdr((const void *)imp, &info));
        CHECK(info.dli_fname && !stat(argv[1], &expected) && !stat(info.dli_fname, &actual) &&
              expected.st_dev == actual.st_dev && expected.st_ino == actual.st_ino);
        printf("driver=%s\n",info.dli_fname);
    }
    printf("device=%s pid=%d\n",dev.name.UTF8String,getpid());
    return probe(dev);
  }
}
