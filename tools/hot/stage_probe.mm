// SPDX-License-Identifier: BSD-2-Clause-Patent
#include "hot_device.h"
#include <sys/stat.h>
#include <initializer_list>
#define CHECK(x) do { if (!(x)) { fprintf(stderr,"FAIL %d %s\n",__LINE__,#x); return 1; } } while (0)
int main(int argc,char **argv) {
  @autoreleasepool {
    CHECK(argc==2);
    setbuf(stdout,nullptr);
    void *dl=nullptr;
    auto d=create_device(argv[1],&dl);
    CHECK(d && dl);
    Dl_info info{};
    struct stat expected{},actual{};
    auto imp=class_getMethodImplementation(object_getClass(d),@selector(newCommandQueue));
    CHECK(imp && dladdr((const void *)imp,&info) && info.dli_fname);
    CHECK(!stat(argv[1],&expected) && !stat(info.dli_fname,&actual));
    CHECK(expected.st_dev==actual.st_dev && expected.st_ino==actual.st_ino);
    auto region=MTLRegionMake3D(3,8,1,34,32,7);
    MTLRegion tile{},pixels{};
    for (auto mode : {MTLSparseTextureRegionAlignmentModeInward,MTLSparseTextureRegionAlignmentModeOutward}) {
        MTLSize size=MTLSizeMake(16,8,2);
        [d convertSparsePixelRegions:&region toTileRegions:&tile withTileSize:size alignmentMode:mode numRegions:1];
        [d convertSparseTileRegions:&tile toPixelRegions:&pixels withTileSize:size numRegions:1];
        bool in=mode==MTLSparseTextureRegionAlignmentModeInward;
        CHECK(pixels.origin.x==(in?16u:0u) && pixels.size.width==(in?16u:48u) && pixels.size.height==32);
        CHECK(pixels.origin.z==(in?2u:0u) && pixels.size.depth==(in?6u:8u));
    }
    CHECK([d sparseTileSizeInBytesForSparsePageSize:MTLSparsePageSize64]==65536);
    puts("sparse region conversion PASS");
    NSError *error=nil;
    auto lib=[d newLibraryWithURL:[NSURL fileURLWithPath:@"stage.metallib"] error:&error];
    CHECK(lib);
    auto fd=[MTL4LibraryFunctionDescriptor new];
    fd.library=lib; fd.name=@"tileCounts";
    auto desc=[MTL4TileRenderPipelineDescriptor new];
    desc.tileFunctionDescriptor=fd;
    desc.requiredThreadsPerThreadgroup=MTLSizeMake(4,4,1);
    desc.colorAttachments[0].pixelFormat=MTLPixelFormatRGBA8Unorm;
    auto compiler=[d newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&error];
    auto p=[compiler newRenderPipelineStateWithDescriptor:desc dynamicLinkingDescriptor:nil
                                      compilerTaskOptions:nil error:&error];
    if (!p) NSLog(@"%@",error);
    CHECK(p && p.requiredThreadsPerTileThreadgroup.width==4);
    auto td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                            width:61 height:39 mipmapped:NO];
    td.usage=MTLTextureUsageRenderTarget;
    td.storageMode=MTLStorageModePrivate;
    auto tex=[d newTextureWithDescriptor:td];
    auto out=[d newBufferWithLength:1024 options:MTLResourceStorageModeShared];
    auto ad=[MTL4ArgumentTableDescriptor new]; ad.maxBufferBindCount=1;
    auto table=[d newArgumentTableWithDescriptor:ad error:&error];
    CHECK(tex && out && table);
    [table setAddress:out.gpuAddress atIndex:0];
    auto rp=[MTL4RenderPassDescriptor new];
    rp.tileWidth=16; rp.tileHeight=16;
    rp.colorAttachments[0].texture=tex;
    rp.colorAttachments[0].loadAction=MTLLoadActionClear;
    rp.colorAttachments[0].storeAction=MTLStoreActionStore;
    auto q=[d newMTL4CommandQueue];
    auto cb=[d newCommandBuffer];
    auto alloc=[d newCommandAllocator];
    auto rs=[d newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&error];
    CHECK(rs && q && cb && alloc);
    [rs addAllocation:tex]; [rs addAllocation:out]; [rs commit]; [q addResidencySet:rs];
    [cb beginCommandBufferWithAllocator:alloc];
    auto enc=[cb renderCommandEncoderWithDescriptor:rp];
    CHECK(enc && enc.tileWidth==16 && enc.tileHeight==16);
    [enc setRenderPipelineState:p];
    [enc setArgumentTable:table atStages:MTLRenderStageTile];
    [enc dispatchThreadsPerTile:MTLSizeMake(4,4,1)];
    [enc endEncoding]; [cb endCommandBuffer];
    auto done=dispatch_semaphore_create(0);
    __block NSError *failure=nil;
    auto opts=[MTL4CommitOptions new];
    [opts addFeedbackHandler:^(id<MTL4CommitFeedback> f) {
        failure=f.error; dispatch_semaphore_signal(done);
    }];
    [q commit:&cb count:1 options:opts];
    CHECK(!dispatch_semaphore_wait(done,dispatch_time(DISPATCH_TIME_NOW,10LL*NSEC_PER_SEC)));
    if (failure) NSLog(@"%@",failure);
    CHECK(!failure);
    [q removeResidencySet:rs];
    for (unsigned i=0;i<256;i++) {
        auto got=((unsigned *)out.contents)[i];
        if(got!=(i<192?i+1:0)) { printf("tile mismatch i=%u got=%u\n",i,got); return 1; }
    }
    puts("tile 4x3 groups x 16 threads + 64 guard words PASS");
    return 0;
  }
}
