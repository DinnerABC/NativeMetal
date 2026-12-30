// SPDX-License-Identifier: BSD-2-Clause-Patent
#import "hot_device.h"
#include <sys/stat.h>
#include <vector>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAIL line %d %s %s\n", __LINE__, #x, \
    err.localizedDescription.UTF8String ?: ""); return 1; } } while (0)

#include "p5c_chain.h"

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
    desc.count = 8;
    auto heap = [dev newCounterHeapWithDescriptor:desc error:&err];
    auto priv = [dev newBufferWithLength:128 options:MTLResourceStorageModePrivate];
    auto read = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
    auto fence = [dev newFence];
    CHECK(heap && priv && read.contents && fence && priv.storageMode == MTLStorageModePrivate);
    [rs addAllocation:priv];
    [rs addAllocation:read];
    [rs commit];
    auto cb = begin();
    for (NSUInteger i=0; i<8; ++i) [cb writeTimestampIntoHeap:heap atIndex:i];
    [cb resolveCounterHeap:heap withRange:NSMakeRange(0,8) intoBuffer:MTL4BufferRange{priv.gpuAddress+32,64}
                 waitFence:nil updateFence:fence];
    auto blit = [cb computeCommandEncoder];
    [blit waitForFence:fence beforeEncoderStages:MTLStageBlit];
    [blit copyFromBuffer:priv sourceOffset:32 toBuffer:read destinationOffset:0 size:64];
    [blit endEncoding];
    CHECK(submit(cb));
    auto data = [heap resolveCounterRange:NSMakeRange(0,8)];
    CHECK(data.length == 64);
    auto t = (const uint64_t *)data.bytes;
    bool ordered = t[0] != 0;
    for (int i=1; i<8; ++i) ordered &= t[i] > t[i-1];
    bool equal = !memcmp(t, read.contents,64);
    printf("timestamps=8 monotonic=%d private_equal=%d\n", ordered, equal);
    for (int i=0; i<8; ++i) printf("t%d=%llu\n",i,(unsigned long long)t[i]);
    CHECK(ordered && equal);

    P5CChain chain{};
    CHECK(chain.init(dev,6,&err));
    auto hd = [MTLHeapDescriptor new];
    hd.size = chain.pipeline.intermediatesHeapSize;
    hd.storageMode = MTLStorageModePrivate;
    auto scratch = [dev newHeapWithDescriptor:hd];
    CHECK(scratch && hd.size == 8192 && !scratch.usedSize);
    [rs addAllocation:scratch];
    for (auto tensor : chain.tensors) [rs addAllocation:tensor];
    [rs commit];
    cb = begin();
    chain.encode(cb,scratch);
    auto used = scratch.usedSize;
    CHECK(submit(cb));
    auto errors = chain.errors();
    printf("bindings=8 errors=%d heap_used=%lu\n",errors,(unsigned long)used);
    CHECK(!errors && used == hd.size);
    puts("p5c total_errors=0");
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
