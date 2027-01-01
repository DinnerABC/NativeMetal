// SPDX-License-Identifier: BSD-2-Clause-Patent
#import "hot_device.h"
#include <sys/stat.h>
#include <unistd.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAIL line %d %s %s\n", __LINE__, #x, \
    err.localizedDescription.UTF8String ?: ""); return 1; } } while (0)

static int execute(id<MTLDevice> device, id<MTLComputePipelineState> cs, id<MTLRenderPipelineState> rs) {
    NSError *err = nil;
    auto q = [device newCommandQueue];
    auto cb = [q commandBuffer];
    auto values = [device newBufferWithLength:256 * sizeof(uint32_t) options:MTLResourceStorageModeShared];
    CHECK(cb && values.contents);
    memset(values.contents, 0, values.length);
    auto enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:cs];
    [enc setBuffer:values offset:0 atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(8,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    [enc endEncoding];
    auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
        width:16 height:16 mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget;
    td.storageMode = MTLStorageModeShared;
    auto texture = [device newTextureWithDescriptor:td];
    CHECK(texture);
    auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture = texture;
    pass.colorAttachments[0].loadAction = MTLLoadActionClear;
    pass.colorAttachments[0].clearColor = MTLClearColorMake(0,1,0,0);
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    auto draw = [cb renderCommandEncoderWithDescriptor:pass];
    CHECK(draw);
    [draw setRenderPipelineState:rs];
    [draw drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [draw endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    err = cb.error;
    CHECK(cb.status == MTLCommandBufferStatusCompleted && !err);
    uint32_t pixels[256]{};
    [texture getBytes:pixels bytesPerRow:64 fromRegion:MTLRegionMake2D(0,0,16,16) mipmapLevel:0];
    unsigned compute = 0, render = 0;
    for (unsigned i = 0; i < 256; ++i) {
        compute += ((uint32_t *)values.contents)[i] == i * 3u + 7u;
        render += pixels[i] == 0xffff00ffu;
    }
    printf("compute=%u/256 render=%u/256\n", compute, render);
    CHECK(compute == 256 && render == 256);
    return 0;
}

int main(int argc, char **argv) {
  @autoreleasepool {
    setbuf(stdout, nullptr);
    NSError *err = nil;
    CHECK(argc == 3 || argc == 4);
    bool write = !strcmp(argv[1], "write");
    CHECK(write || !strcmp(argv[1], "read"));
    auto dev = create_device(argc == 4 ? argv[3] : nullptr, nullptr);
    CHECK(dev && [dev supportsFamily:MTLGPUFamilyMetal4]);
    if (argc == 4) {
        struct stat expected{}, actual{};
        Dl_info info{};
        auto imp = class_getMethodImplementation(object_getClass(dev), @selector(newCommandQueue));
        CHECK(imp && dladdr((const void *)imp, &info));
        CHECK(info.dli_fname && !stat(argv[3], &expected) && !stat(info.dli_fname, &actual) &&
              expected.st_dev == actual.st_dev && expected.st_ino == actual.st_ino);
        printf("driver=%s\n",info.dli_fname);
    }
    printf("device=%s pid=%d mode=%s\n",dev.name.UTF8String,getpid(),argv[1]);
    auto lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:@"p5a.metallib"] error:&err];
    CHECK(lib);
    auto function = [&](NSString *name) {
        auto fd = [MTL4LibraryFunctionDescriptor new];
        fd.library = lib;
        fd.name = name;
        return fd;
    };
    auto url = [NSURL fileURLWithPath:@(argv[2])];
    auto bd = [MTL4BinaryFunctionDescriptor new];
    bd.name = @"p5aVisible";
    bd.functionDescriptor = function(bd.name);
    bd.options = MTL4BinaryFunctionOptionPipelineIndependent;
    auto cp = [MTL4ComputePipelineDescriptor new];
    cp.computeFunctionDescriptor = function(@"p5aCompute");
    auto rp = [MTL4RenderPipelineDescriptor new];
    rp.vertexFunctionDescriptor = function(@"p5aVertex");
    rp.fragmentFunctionDescriptor = function(@"p5aFragment");
    rp.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    auto cd = [MTL4CompilerDescriptor new];
    id<MTL4Archive> archive = nil;
    if (write) {
        auto sd = [MTL4PipelineDataSetSerializerDescriptor new];
        sd.configuration = MTL4PipelineDataSetSerializerConfigurationCaptureBinaries |
                           MTL4PipelineDataSetSerializerConfigurationCaptureDescriptors;
        cd.pipelineDataSetSerializer = [dev newPipelineDataSetSerializerWithDescriptor:sd];
        CHECK(cd.pipelineDataSetSerializer);
    } else {
        archive = [dev newArchiveWithURL:url error:&err];
        CHECK(archive);
    }
    auto compiler = [dev newCompilerWithDescriptor:cd error:&err];
    CHECK(compiler);
    auto binary = write ? [compiler newBinaryFunctionWithDescriptor:bd compilerTaskOptions:nil error:&err]
                        : [archive newBinaryFunctionWithDescriptor:bd error:&err];
    CHECK(binary && binary.functionType == MTLFunctionTypeVisible && [binary.name isEqual:bd.name]);
    CHECK([dev functionHandleWithBinaryFunction:binary]);
    if (getenv("NM_P15_APPEND")) {
        cp.supportBinaryLinking = YES;
        rp.supportFragmentBinaryLinking = YES;
        auto baseCS = [compiler newComputePipelineStateWithDescriptor:cp compilerTaskOptions:nil error:&err];
        auto baseRS = [compiler newRenderPipelineStateWithDescriptor:rp compilerTaskOptions:nil error:&err];
        CHECK(baseCS && baseRS);
        auto extra = [MTL4RenderPipelineBinaryFunctionsDescriptor new];
        extra.fragmentAdditionalBinaryFunctions = @[binary];
        auto cs = [baseCS newComputePipelineStateWithBinaryFunctions:@[binary] error:&err];
        CHECK(cs && [cs functionHandleWithBinaryFunction:binary]);
        auto rs = [baseRS newRenderPipelineStateWithBinaryFunctions:extra error:&err];
        CHECK(rs && [rs functionHandleWithBinaryFunction:binary stage:MTLRenderStageFragment]);
        CHECK(![baseCS functionHandleWithBinaryFunction:binary]);
        CHECK(![baseRS functionHandleWithBinaryFunction:binary stage:MTLRenderStageFragment]);
        CHECK(!execute(dev,cs,rs));
        auto visible = [lib newFunctionWithName:bd.name];
        CHECK(visible);
        auto legacy = [MTLRenderPipelineFunctionsDescriptor new];
        legacy.fragmentAdditionalBinaryFunctions = @[visible];
        auto cs2 = [baseCS newComputePipelineStateWithAdditionalBinaryFunctions:@[visible] error:&err];
        auto rs2 = [baseRS newRenderPipelineStateWithAdditionalBinaryFunctions:legacy error:&err];
        CHECK(cs2 && rs2 && [cs2 functionHandleWithFunction:visible] &&
              [rs2 functionHandleWithFunction:visible stage:MTLRenderStageFragment]);
        CHECK(!execute(dev,cs2,rs2));
        CHECK(![baseCS newComputePipelineStateWithAdditionalBinaryFunctions:@[[lib newFunctionWithName:@"p5aCompute"]] error:&err] && err);
        puts("PASS legacy visible functions on Metal 4 recipes and invalid stage rejection");
        puts("PASS Metal 4 additional binary functions and original PSO isolation");
        return 0;
    }
    auto link = [MTL4PipelineStageDynamicLinkingDescriptor new];
    auto stages = [MTL4RenderPipelineDynamicLinkingDescriptor new];
    link.binaryLinkedFunctions = @[binary];
    stages.fragmentLinkingDescriptor.binaryLinkedFunctions = @[binary];
    if (write) {
        CHECK([compiler newComputePipelineStateWithDescriptor:cp dynamicLinkingDescriptor:link compilerTaskOptions:nil error:&err]);
        CHECK([compiler newRenderPipelineStateWithDescriptor:rp dynamicLinkingDescriptor:stages compilerTaskOptions:nil error:&err]);
        auto ser = cd.pipelineDataSetSerializer;
        auto script = [ser serializeAsPipelinesScriptWithError:&err];
        CHECK(script.length && [script writeToURL:[url URLByAppendingPathExtension:@"script"] options:NSDataWritingAtomic error:&err]);
        CHECK([ser serializeAsArchiveAndFlushToURL:url error:&err]);
        printf("PASS capture scriptBytes=%lu\n",(unsigned long)script.length);
        return 0;
    }
    auto cs = [archive newComputePipelineStateWithDescriptor:cp dynamicLinkingDescriptor:link error:&err];
    CHECK(cs);
    auto rs = [archive newRenderPipelineStateWithDescriptor:rp dynamicLinkingDescriptor:stages error:&err];
    CHECK(rs && !execute(dev,cs,rs));
    auto opts = [MTL4CompilerTaskOptions new];
    opts.lookupArchives = @[archive];
    auto hit = [compiler newBinaryFunctionWithDescriptor:bd compilerTaskOptions:opts error:&err];
    CHECK(hit && [hit.name isEqual:binary.name]);
    link.binaryLinkedFunctions = @[hit];
    stages.fragmentLinkingDescriptor.binaryLinkedFunctions = @[hit];
    cs = [compiler newComputePipelineStateWithDescriptor:cp dynamicLinkingDescriptor:link compilerTaskOptions:opts error:&err];
    CHECK(cs);
    rs = [compiler newRenderPipelineStateWithDescriptor:rp dynamicLinkingDescriptor:stages compilerTaskOptions:opts error:&err];
    CHECK(rs && !execute(dev,cs,rs));
    printf("PASS archive and lookupArchives execution\n");
    return 0;
  }
}
