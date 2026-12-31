// SPDX-License-Identifier: BSD-2-Clause-Patent
#include "hot_device.h"
#include <sys/stat.h>
#include <sys/mman.h>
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
    NSError *err=nil;
    auto lib=[d newLibraryWithURL:[NSURL fileURLWithPath:@"sparse.metallib"] error:&err];
    CHECK(lib);
    auto ps=[d newComputePipelineStateWithFunction:[lib newFunctionWithName:@"sparseExchange"] error:&err];
    auto q=[d newMTL4CommandQueue];
    CHECK(ps && q);
    constexpr NSUInteger page=16384;
    for (auto type : {MTLHeapTypePlacement,MTLHeapTypeSparse}) {
      auto hd=[MTLHeapDescriptor new];
      hd.type=type; hd.storageMode=MTLStorageModePrivate; hd.size=4*page;
      if (type==MTLHeapTypePlacement) hd.maxCompatiblePlacementSparsePageSize=MTLSparsePageSize64;
      else hd.sparsePageSize=MTLSparsePageSize16;
      auto heap=[d newHeapWithDescriptor:hd];
      auto a=[d newBufferWithLength:5*page options:MTLResourceStorageModePrivate placementSparsePageSize:MTLSparsePageSize16];
      auto b=[d newBufferWithLength:5*page options:MTLResourceStorageModePrivate placementSparsePageSize:MTLSparsePageSize16];
      CHECK(a && b && heap && a.gpuAddress && b.gpuAddress && a.gpuAddress!=b.gpuAddress);
      CHECK(a.sparseBufferTier==MTLBufferSparseTier1 && b.sparseBufferTier==MTLBufferSparseTier1);
      CHECK(!a.allocatedSize && !b.allocatedSize && !heap.usedSize);
      MTL4UpdateSparseBufferMappingOperation map[]={
          {MTLSparseTextureMappingModeMap,{1,1},1},{MTLSparseTextureMappingModeMap,{2,1},2}};
      [q updateBufferMappings:a heap:heap operations:map count:2];
      CHECK(a.allocatedSize==2*page && heap.usedSize==2*page);
      auto exchange=[&](id<MTLBuffer> buf, unsigned start, unsigned old, unsigned value)->int {
        CHECK(buf.allocatedSize<=2*page);
        uint32_t input[]={uint32_t((start+1)*page/4-16),value};
        auto params=[d newBufferWithBytes:input length:sizeof(input) options:MTLResourceStorageModeShared];
        auto out=[d newBufferWithLength:128 options:MTLResourceStorageModeShared];
        auto cb=[d newCommandBuffer];
        auto allocator=[d newCommandAllocator];
        NSError *error=nil;
        auto rs=[d newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&error];
        CHECK(params && out && cb && allocator && rs);
        for (id obj in @[buf,out,params]) [rs addAllocation:obj];
        [rs commit]; [q addResidencySet:rs];
        auto ad=[MTL4ArgumentTableDescriptor new];
        ad.maxBufferBindCount=3;
        auto args=[d newArgumentTableWithDescriptor:ad error:&error];
        CHECK(args);
        [args setAddress:buf.gpuAddress atIndex:0];
        [args setAddress:out.gpuAddress atIndex:1];
        [args setAddress:params.gpuAddress atIndex:2];
        [cb beginCommandBufferWithAllocator:allocator];
        auto enc=[cb computeCommandEncoder];
        [enc setComputePipelineState:ps];
        [enc setArgumentTable:args];
        [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        [enc endEncoding]; [cb endCommandBuffer];
        auto done=dispatch_semaphore_create(0);
        auto opts=[MTL4CommitOptions new];
        __block NSError *failure=nil;
        [opts addFeedbackHandler:^(id<MTL4CommitFeedback> f) {
            failure=f.error; dispatch_semaphore_signal(done);
        }];
        [q commit:&cb count:1 options:opts];
        CHECK(!dispatch_semaphore_wait(done,dispatch_time(DISPATCH_TIME_NOW,10LL*NSEC_PER_SEC)));
        if (failure) NSLog(@"%@",failure);
        CHECK(!failure);
        [q removeResidencySet:rs];
        auto words=(uint32_t *)out.contents;
        CHECK(words);
        for (unsigned i=0;i<32;i++) CHECK(words[i]==((old && (buf.allocatedSize!=page || i<16))?old+i:0));
        return 0;
      };
      CHECK(!exchange(a,1,0,100));
      // Fail the second operation after replacing both mappings. Old data
      // and the heap allocation count must both survive the rollback.
      MTL4UpdateSparseBufferMappingOperation bad[]={
          {MTLSparseTextureMappingModeMap,{1,2},0},{MTLSparseTextureMappingModeMap,{5,1},0}};
      [q updateBufferMappings:a heap:heap operations:bad count:2];
      CHECK(a.allocatedSize==2*page && heap.usedSize==2*page);
      CHECK(!exchange(a,1,100,100));
      puts("rollback PASS");
      MTL4CopySparseBufferMappingOperation copy={{1,2},2};
      [q copyBufferMappingsFromBuffer:a toBuffer:b operations:&copy count:1];
      CHECK(!exchange(b,2,100,200));
      CHECK(!exchange(a,1,200,300));
      MTL4UpdateSparseBufferMappingOperation unmap={MTLSparseTextureMappingModeUnmap,{1,2},0};
      [q updateBufferMappings:a heap:nil operations:&unmap count:1];
      CHECK(!a.allocatedSize && !exchange(b,2,300,400));
      CHECK(!exchange(a,1,0,700));
      CHECK(!exchange(a,1,0,800));
      CHECK(!a.allocatedSize && !exchange(b,2,400,400));
      puts("hole read zero, discarded writes, live alias unchanged PASS");
      unmap.bufferRange.location=2;
      [q updateBufferMappings:b heap:nil operations:&unmap count:1];
      CHECK(!b.allocatedSize);
      [q updateBufferMappings:a heap:heap operations:map count:2];
      CHECK(!exchange(a,1,400,500));
      unmap.bufferRange=NSMakeRange(2,1);
      [q updateBufferMappings:a heap:nil operations:&unmap count:1];
      CHECK(a.allocatedSize==page && !exchange(a,1,500,500));
      [q updateBufferMappings:a heap:heap operations:map+1 count:1];
      CHECK(!exchange(a,1,500,600));
      puts("Tier 1 mixed resident and hole PASS");
      unmap.bufferRange=NSMakeRange(1,2);
      [q updateBufferMappings:a heap:nil operations:&unmap count:1];
      CHECK(!a.allocatedSize);
      printf("heap=%ld sparse cross-page compute, bidirectional alias, unmap and rebind PASS\n",(long)type);
    }
    auto td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                              width:256 height:64 mipmapped:NO];
    td.storageMode=MTLStorageModePrivate;
    td.usage=MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite;
    td.placementSparsePageSize=MTLSparsePageSize16;
    auto src=[d newTextureWithDescriptor:td], dst=[d newTextureWithDescriptor:td];
    auto hd=[MTLHeapDescriptor new];
    hd.type=MTLHeapTypePlacement; hd.storageMode=MTLStorageModePrivate;
    hd.size=4*page; hd.maxCompatiblePlacementSparsePageSize=MTLSparsePageSize16;
    auto h=[d newHeapWithDescriptor:hd];
    CHECK(h && src && dst && src.isSparse && dst.isSparse && !src.allocatedSize && !dst.allocatedSize);
    MTL4UpdateSparseTextureMappingOperation op{};
    op.mode=MTLSparseTextureMappingModeMap;
    op.textureRegion=MTLRegionMake2D(0,1,1,1);
    op.heapOffset=3;
    [q updateTextureMappings:src heap:h operations:&op count:1];
    CHECK(src.allocatedSize==page && h.usedSize==page);
    auto cq=[d newCommandQueue];
    auto out=[d newBufferWithLength:128 options:MTLResourceStorageModeShared];
    CHECK(cq && out);
    for(int pass=0;pass<2;++pass) {
        if(pass) {
            MTL4CopySparseTextureMappingOperation copy{};
            copy.sourceRegion=op.textureRegion;
            copy.destinationOrigin=MTLOriginMake(0,2,0);
            [q copyTextureMappingsFromTexture:src toTexture:dst operations:&copy count:1];
            CHECK(dst.allocatedSize==page);
            op.mode=MTLSparseTextureMappingModeUnmap;
            [q updateTextureMappings:src heap:nil operations:&op count:1];
            CHECK(!src.allocatedSize && dst.allocatedSize==page);
        }
        auto fn=[lib newFunctionWithName:pass?@"readTile":@"writeTile"];
        auto pipe=[d newComputePipelineStateWithFunction:fn error:&err];
        CHECK(pipe);
        auto cb=[cq commandBuffer];
        auto enc=[cb computeCommandEncoder];
        [enc setComputePipelineState:pipe];
        [enc setTexture:pass?dst:src atIndex:0];
        if(pass) [enc setBuffer:out offset:0 atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        CHECK(cb.status==MTLCommandBufferStatusCompleted);
    }
    for(unsigned i=0;i<32;++i) CHECK(((uint32_t *)out.contents)[i]==i+1);
    op.textureRegion.origin.y=2;
    [q updateTextureMappings:dst heap:nil operations:&op count:1];
    CHECK(!dst.allocatedSize);
    puts("RGBA8 sparse texture write, copy, source unmap, read, destination unmap PASS");
  }
}
