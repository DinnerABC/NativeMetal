// SPDX-License-Identifier: BSD-2-Clause-Patent
#import "hot_device.h"
#include <sys/stat.h>
#include <vector>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAIL line %d %s %s\n", __LINE__, #x, \
    err.localizedDescription.UTF8String ?: ""); return 1; } } while (0)

static int probe(id<MTLDevice> dev) {
    NSError *err = nil;
    constexpr unsigned W = 48, H = 16, N = W*H;
    auto lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:@"p5b.metallib"] error:&err];
    auto q = [dev newMTL4CommandQueue];
    auto rs = [dev newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&err];
    CHECK(lib && q && rs);
    [q addResidencySet:rs];
    auto texture = [&](MTLPixelFormat format, MTLTextureUsage usage, MTLStorageMode mode) {
        auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:W height:H mipmapped:NO];
        td.usage = usage;
        td.storageMode = mode;
        auto tex = [dev newTextureWithDescriptor:td];
        if (tex) [rs addAllocation:tex];
        return tex;
    };
    auto color = texture(MTLPixelFormatRGBA8Unorm, MTLTextureUsageRenderTarget, MTLStorageModeShared);
    auto depth = texture(MTLPixelFormatDepth32Float, MTLTextureUsageRenderTarget, MTLStorageModePrivate);
    auto src = texture(MTLPixelFormatR32Uint, MTLTextureUsageShaderRead, MTLStorageModeShared);
    auto out = [dev newBufferWithLength:4*N options:MTLResourceStorageModeShared];
    CHECK(color && depth && src && out.contents);
    [rs addAllocation:out];
    [rs commit];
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
    auto render = [&](NSString *fs, bool icb) {
        auto pd = [MTLRenderPipelineDescriptor new];
        pd.vertexFunction = [lib newFunctionWithName:@"boundsVS"];
        pd.fragmentFunction = [lib newFunctionWithName:fs];
        pd.colorAttachments[0].pixelFormat = color.pixelFormat;
        pd.depthAttachmentPixelFormat = depth.pixelFormat;
        pd.supportIndirectCommandBuffers = icb;
        return [dev newRenderPipelineStateWithDescriptor:pd error:&err];
    };
    auto blue = render(@"blueFS",false), red = render(@"redFS",false), green = render(@"greenFS",false);
    auto ds = [MTLDepthStencilDescriptor new];
    ds.depthCompareFunction = MTLCompareFunctionAlways;
    ds.depthWriteEnabled = YES;
    auto write = [dev newDepthStencilStateWithDescriptor:ds];
    ds.depthWriteEnabled = NO;
    auto read = [dev newDepthStencilStateWithDescriptor:ds];
    CHECK(blue && red && green && write && read);
    auto pass = [MTL4RenderPassDescriptor new];
    pass.colorAttachments[0].texture = color;
    pass.colorAttachments[0].loadAction = MTLLoadActionClear;
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    pass.depthAttachment.texture = depth;
    pass.depthAttachment.loadAction = MTLLoadActionClear;
    pass.depthAttachment.clearDepth = 1;
    pass.depthAttachment.storeAction = MTLStoreActionStore;
    auto region = MTLRegionMake2D(0,0,W,H);
    unsigned errors = 0;
    auto pixels = [&](const char *name, bool bounded, uint32_t paint) {
        uint32_t data[N]{};
        [color getBytes:data bytesPerRow:W*4 fromRegion:region mipmapLevel:0];
        unsigned bad[3]{};
        for (unsigned i=0; i<N; ++i) {
            unsigned stripe = (i%W)/16;
            bad[stripe] += data[i] != (bounded && stripe != 1 ? 0xffff0000u : paint);
        }
        errors += bad[0]+bad[1]+bad[2];
        printf("%s errors=%u/%u/%u pixels=%u\n", name,bad[0],bad[1],bad[2],N);
    };
    for (int restore=0; restore<2; ++restore) {
        auto cb = begin();
        auto re = [cb renderCommandEncoderWithDescriptor:pass];
        CHECK(re);
        [re setRenderPipelineState:blue];
        [re setDepthStencilState:write];
        for (unsigned i=0; i<3; ++i) {
            [re setScissorRect:MTLScissorRect{16*i,0,16,H}];
            [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:i*3 vertexCount:3];
        }
        [re setScissorRect:MTLScissorRect{0,0,W,H}];
        [re setDepthTestMinBound:.35f maxBound:.65f];
        [re setDepthStencilState:read];
        [re setRenderPipelineState:red];
        [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        if (restore) {
            [re setDepthTestMinBound:0 maxBound:1];
            [re setRenderPipelineState:green];
            [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        }
        [re endEncoding];
        CHECK(submit(cb));
        pixels(restore ? "restore" : "bounded",!restore,restore ? 0xff00ff00u : 0xff0000ffu);
    }
    auto ad = [MTL4ArgumentTableDescriptor new];
    ad.maxBufferBindCount = ad.maxTextureBindCount = 1;
    auto table = [dev newArgumentTableWithDescriptor:ad error:&err];
    CHECK(table);
    [table setAddress:out.gpuAddress atIndex:0];
    [table setTexture:src.gpuResourceID atIndex:0];
    auto compute = [&](bool icb) {
        auto pd = [MTLComputePipelineDescriptor new];
        pd.computeFunction = [lib newFunctionWithName:@"exactRead"];
        pd.supportIndirectCommandBuffers = icb;
        return [dev newComputePipelineStateWithDescriptor:pd options:0 reflection:nil error:&err];
    };
    auto direct = compute(false);
    CHECK(direct);
    uint32_t expected[N];
    auto upload = [&](unsigned salt) {
        for (unsigned i=0; i<N; ++i) expected[i] = 0x12340000u + salt*N + i;
        [src replaceRegion:region mipmapLevel:0 withBytes:expected bytesPerRow:4*W];
        memset(out.contents,0,4*N);
    };
    auto compare = [&](const char *name) {
        unsigned bad = 0;
        for (unsigned i=0; i<N; ++i) bad += ((uint32_t *)out.contents)[i] != expected[i];
        printf("%s errors=%u values=%u\n",name,bad,N);
        errors += bad;
    };
    for (unsigned slice=0; slice<2; ++slice) {
        upload(slice);
        auto cb = begin();
        auto ce = [cb computeCommandEncoder];
        if (slice) [ce optimizeContentsForGPUAccess:src slice:0 level:0];
        else [ce optimizeContentsForGPUAccess:src];
        [ce setComputePipelineState:direct];
        [ce setArgumentTable:table];
        [ce dispatchThreadgroups:MTLSizeMake(N/32,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        [ce endEncoding];
        CHECK(submit(cb));
        compare(slice ? "slice" : "whole");
    }
    for (int draw=0; draw<=1; ++draw) {
        auto d = [MTLIndirectCommandBufferDescriptor new];
        d.inheritBuffers = d.inheritPipelineState = YES;
        d.commandTypes = draw ? MTLIndirectCommandTypeDraw : MTLIndirectCommandTypeConcurrentDispatch;
        auto a = [dev newIndirectCommandBufferWithDescriptor:d maxCommandCount:2 options:0];
        auto b = [dev newIndirectCommandBufferWithDescriptor:d maxCommandCount:2 options:0];
        CHECK(a && b);
        [rs addAllocation:a];
        [rs addAllocation:b];
        [rs commit];
        auto cb = begin();
        auto ce = [cb computeCommandEncoder];
        [ce resetCommandsInBuffer:a withRange:NSMakeRange(0,2)];
        [ce endEncoding];
        CHECK(submit(cb));
        if (draw)
            [[a indirectRenderCommandAtIndex:0] drawPrimitives:MTLPrimitiveTypeTriangle
                vertexStart:0 vertexCount:3 instanceCount:1 baseInstance:0];
        else
            [[a indirectComputeCommandAtIndex:0] concurrentDispatchThreadgroups:MTLSizeMake(N/32,1,1)
                threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        cb = begin();
        ce = [cb computeCommandEncoder];
        [ce copyIndirectCommandBuffer:a sourceRange:NSMakeRange(0,1) destination:b destinationIndex:1];
        [ce endEncoding];
        CHECK(submit(cb));
        cb = begin();
        if (draw) {
            auto rp = render(@"redFS",true);
            CHECK(rp);
            auto re = [cb renderCommandEncoderWithDescriptor:pass];
            [re setRenderPipelineState:rp];
            [re executeCommandsInBuffer:b withRange:NSMakeRange(1,1)];
            [re endEncoding];
        } else {
            upload(2);
            auto cp = compute(true);
            CHECK(cp);
            ce = [cb computeCommandEncoder];
            [ce setComputePipelineState:cp];
            [ce setArgumentTable:table];
            [ce executeCommandsInBuffer:b withRange:NSMakeRange(1,1)];
            [ce endEncoding];
        }
        CHECK(submit(cb));
        if (draw) pixels("icb-render",false,0xff0000ffu);
        else compare("icb-compute");
    }
    printf("p5b total_errors=%u\n",errors);
    return errors != 0;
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
