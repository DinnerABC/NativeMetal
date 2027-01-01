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
    auto lib=[d newLibraryWithURL:[NSURL fileURLWithPath:@"access.metallib"] error:&err];
    CHECK(lib);
    auto q=[d newMTL4CommandQueue];
    auto cq=[d newCommandQueue];
    constexpr NSUInteger page=16384;
    auto hd=[MTLHeapDescriptor new];
    hd.type=MTLHeapTypePlacement; hd.size=16*page; hd.storageMode=MTLStorageModePrivate;
    hd.maxCompatiblePlacementSparsePageSize=MTLSparsePageSize16;
    auto heap=[d newHeapWithDescriptor:hd];
    auto out=[d newBufferWithLength:2*page options:MTLResourceStorageModeShared];
    CHECK(q && cq && heap && out.contents);
    auto words=(uint32_t *)out.contents;
    auto finish=[](id<MTLCommandBuffer> cb) {
      [cb commit]; [cb waitUntilCompleted];
      if(cb.error) NSLog(@"%@",cb.error);
      return cb.status==MTLCommandBufferStatusCompleted;
    };
    auto pipeline=[&](NSString *name) {
      NSError *error=nil;
      auto ps=[d newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&error];
      if(!ps) NSLog(@"%@",error);
      return ps;
    };
    auto put=pipeline(@"putTiles"), get=pipeline(@"getTiles");
    CHECK(put && get);
    for(auto fmt:{MTLPixelFormatRGBA8Unorm,MTLPixelFormatBGRA8Unorm,MTLPixelFormatR8Unorm,MTLPixelFormatRG8Unorm}) {
      auto tile=[d sparseTileSizeWithTextureType:MTLTextureType2D pixelFormat:fmt sampleCount:1 sparsePageSize:MTLSparsePageSize16];
      uint32_t height=(uint32_t)tile.height;
      CHECK(tile.width==256 && height);
      auto td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:1024 height:height*2 mipmapped:NO];
      td.storageMode=MTLStorageModePrivate;
      td.usage=MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite;
      td.placementSparsePageSize=MTLSparsePageSize16;
      auto a=[d newTextureWithDescriptor:td], b=[d newTextureWithDescriptor:td];
      CHECK(a && b && a.isSparse && b.isSparse);
      CHECK(a.sparseTextureTier==MTLTextureSparseTier1);
      MTL4UpdateSparseTextureMappingOperation op{};
      op.mode=MTLSparseTextureMappingModeMap;
      op.textureRegion=MTLRegionMake2D(1,0,2,2);
      op.heapOffset=3;
      [q updateTextureMappings:a heap:heap operations:&op count:1];
      CHECK(a.allocatedSize==4*page);
      auto dispatch=[&](id<MTLTexture> image, bool write) {
        auto cb=[cq commandBuffer];
        auto enc=[cb computeCommandEncoder];
        [enc setComputePipelineState:write?put:get];
        [enc setTexture:image atIndex:0];
        [enc setBytes:&height length:4 atIndex:0];
        if(!write) [enc setBuffer:out offset:0 atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(8,1,1)];
        [enc endEncoding];
        return finish(cb);
      };
      CHECK(dispatch(a,true));
      MTL4CopySparseTextureMappingOperation copy{};
      copy.sourceRegion=op.textureRegion; copy.destinationOrigin=MTLOriginMake(2,0,0);
      [q copyTextureMappingsFromTexture:a toTexture:b operations:&copy count:1];
      CHECK(b.allocatedSize==4*page);
      op.mode=MTLSparseTextureMappingModeUnmap;
      [q updateTextureMappings:a heap:nil operations:&op count:1];
      CHECK(!a.allocatedSize && dispatch(a,true));
      for(unsigned pass=0;pass<2;pass++){
        memset(words,0xff,32);
        CHECK(dispatch(pass?b:a,false));
        for(unsigned i=0;i<8;i++) {
          bool live=pass && i%4>=2;
          unsigned expected=live ? 768+24+i : (height>16?256:0);
          if(words[i]!=expected) fprintf(stderr,"fmt=%lu pass=%u i=%u got=%u expected=%u\n",(unsigned long)fmt,pass,i,words[i],expected);
          CHECK(words[i]==expected);
        }
      }
      if(fmt==MTLPixelFormatRGBA8Unorm){
        auto sample=pipeline(@"filterTiles");
        CHECK(sample);
        auto cb=[cq commandBuffer]; auto enc=[cb computeCommandEncoder];
        [enc setComputePipelineState:sample]; [enc setTexture:b atIndex:0];
        [enc setBuffer:out offset:0 atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(3,1,1)];
        [enc endEncoding]; CHECK(finish(cb));
        printf("sparse_sample nearest %u %u %u, bilinear %u %u %u\n",
               words[0],words[1],words[2],words[3],words[4],words[5]);
        CHECK(words[0]==0 && words[1]==767 && words[2]==767);
        CHECK(words[3]==0 && words[4]==128 && words[5]==767);
      }
      op.textureRegion.origin.x=2;
      [q updateTextureMappings:b heap:nil operations:&op count:1];
      CHECK(!b.allocatedSize);
      printf("format=%lu 4x2 tiles sparse_read feedback, alpha, discard, copy, unmap PASS\n",(unsigned long)fmt);
    }
    auto buf=[d newBufferWithLength:2*page options:MTLResourceStorageModePrivate placementSparsePageSize:MTLSparsePageSize16];
    CHECK(buf && buf.sparseBufferTier==MTLBufferSparseTier1);
    MTL4UpdateSparseBufferMappingOperation map={MTLSparseTextureMappingModeMap,{0,1},0};
    [q updateBufferMappings:buf heap:heap operations:&map count:1];
    CHECK(buf.allocatedSize==page);
    // Record against one resident page, swap the mappings before
    // submission, then verify all bytes (including two unaligned edges).
    auto src=[d newBufferWithLength:2*page options:MTLResourceStorageModeShared];
    CHECK(src && src.contents);
    memset(src.contents,0x93,2*page);
    auto mapper=[d newMTL4CommandQueue];
    auto event=[d newSharedEvent];
    CHECK(mapper && event);
    uint64_t epoch=0;
    for (bool cross : {false,true}) for (unsigned target : {1u,0u}) {
        auto cmd=[d newCommandBuffer];
        [cmd beginCommandBufferWithAllocator:[d newCommandAllocator]];
        auto e=[cmd computeCommandEncoder];
        [e fillBuffer:buf range:NSMakeRange(0,2*page) value:0x31];
        [e copyFromBuffer:src sourceOffset:3 toBuffer:buf destinationOffset:page-7 size:19];
        [e copyFromBuffer:buf sourceOffset:0 toBuffer:out destinationOffset:0 size:2*page];
        [e endEncoding]; [cmd endCommandBuffer];
        MTL4UpdateSparseBufferMappingOperation swap[]={
            {MTLSparseTextureMappingModeUnmap,{1-target,1},0},
            {MTLSparseTextureMappingModeMap,{target,1},target}};
        if (cross) {
            [q signalEvent:event value:++epoch];
            [mapper waitForEvent:event value:epoch];
            [mapper updateBufferMappings:buf heap:heap operations:swap count:2];
            [mapper signalEvent:event value:++epoch];
            [q waitForEvent:event value:epoch];
        } else [q updateBufferMappings:buf heap:heap operations:swap count:2];
        CHECK(buf.allocatedSize==page);
        auto done=dispatch_semaphore_create(0);
        auto opt=[MTL4CommitOptions new];
        __block NSError *failure=nil;
        [opt addFeedbackHandler:^(id<MTL4CommitFeedback> fb){failure=fb.error;dispatch_semaphore_signal(done);}];
        [q commit:&cmd count:1 options:opt];
        CHECK(!dispatch_semaphore_wait(done,dispatch_time(DISPATCH_TIME_NOW,10LL*NSEC_PER_SEC)));
        if(failure) NSLog(@"remap %@",failure);
        CHECK(!failure);
        for (unsigned i=0;i<2*page;i++) {
            unsigned expected=i/page!=target?0:i>=page-7 && i<page+12?0x93:0x31;
            if (((uint8_t*)out.contents)[i]!=expected) {
                printf("remap target=%u byte=%u got=%u expected=%u\n",target,i,((uint8_t*)out.contents)[i],expected);
                return 1;
            }
        }
        printf("MTL4 post-encoding sparse remap target=%u 32768 bytes PASS cross=%d\n",target,cross);
    }
    for (unsigned target : {1u,0u}) {
        auto legacy=[cq commandBuffer];
        auto enc=[legacy blitCommandEncoder];
        [enc fillBuffer:buf range:NSMakeRange(0,2*page) value:0x5a];
        [enc copyFromBuffer:src sourceOffset:3 toBuffer:buf destinationOffset:page-7 size:19];
        [enc copyFromBuffer:buf sourceOffset:0 toBuffer:out destinationOffset:0 size:2*page];
        [enc endEncoding];
        MTL4UpdateSparseBufferMappingOperation swap[]={
            {MTLSparseTextureMappingModeUnmap,{1-target,1},0},
            {MTLSparseTextureMappingModeMap,{target,1},target}};
        [mapper updateBufferMappings:buf heap:heap operations:swap count:2];
        CHECK(finish(legacy));
        for(unsigned i=0;i<2*page;i++)
            CHECK(((uint8_t*)out.contents)[i]==(i/page!=target?0:i>=page-7 && i<page+12?0x93:0x5a));
        printf("Classic remap target=%u PASS\n",target);
    }
    auto readback=[&](){
      auto cb=[cq commandBuffer]; auto enc=[cb blitCommandEncoder];
      [enc copyFromBuffer:buf sourceOffset:0 toBuffer:out destinationOffset:0 size:2*page];
      [enc endEncoding]; return finish(cb);
    };
    memset(words,0x45,2*page);
    auto cb=[cq commandBuffer]; auto bl=[cb blitCommandEncoder];
    [bl fillBuffer:buf range:NSMakeRange(0,2*page) value:0x31];
    [bl copyFromBuffer:out sourceOffset:0 toBuffer:buf destinationOffset:page-64 size:128];
    [bl endEncoding]; CHECK(finish(cb) && readback());
    for(unsigned i=0;i<8192;i++) CHECK(words[i]==(i<4080?0x31313131u:i<4096?0x45454545u:0u));
    puts("Blit fill, copy across hole both directions PASS");
    auto indirect=pipeline(@"indirectAccess");
    CHECK(indirect);
    uint64_t addr=buf.gpuAddress;
    cb=[cq commandBuffer]; auto ce=[cb computeCommandEncoder];
    [ce setComputePipelineState:indirect];
    [ce setBytes:&addr length:8 atIndex:0];
    [ce setBuffer:out offset:0 atIndex:1];
    [ce useResource:buf usage:MTLResourceUsageRead|MTLResourceUsageWrite];
    [ce dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    [ce endEncoding]; CHECK(finish(cb));
    for(unsigned i=0;i<32;i++) CHECK(words[i]==(i<16?0x45454545u:0u));
    CHECK(readback() && words[4080]==71 && !words[4096]);
    puts("indirect device pointer read/write PASS");
    auto pd=[MTLRenderPipelineDescriptor new];
    pd.vertexFunction=[lib newFunctionWithName:@"vsAccess"];
    pd.fragmentFunction=[lib newFunctionWithName:@"fsAccess"];
    pd.colorAttachments[0].pixelFormat=MTLPixelFormatRGBA8Unorm;
    auto pipe=[d newRenderPipelineStateWithDescriptor:pd error:&err];
    if(!pipe) NSLog(@"%@",err);
    CHECK(pipe);
    auto td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:16 height:1 mipmapped:NO];
    td.usage=MTLTextureUsageRenderTarget; td.storageMode=MTLStorageModeShared;
    auto target=[d newTextureWithDescriptor:td];
    CHECK(target);
    auto rp=[MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture=target;
    rp.colorAttachments[0].loadAction=MTLLoadActionClear;
    rp.colorAttachments[0].storeAction=MTLStoreActionStore;
    cb=[cq commandBuffer]; auto re=[cb renderCommandEncoderWithDescriptor:rp];
    [re setRenderPipelineState:pipe]; [re setVertexBuffer:buf offset:0 atIndex:0];
    [re setFragmentBuffer:buf offset:0 atIndex:0];
    [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [re endEncoding]; CHECK(finish(cb));
    uint32_t pixels[16]={};
    [target getBytes:pixels bytesPerRow:64 fromRegion:MTLRegionMake2D(0,0,16,1) mipmapLevel:0];
    CHECK(readback());
    for(unsigned i=0;i<16;i++) {
      if(pixels[i]!=0xff000047 || words[32+i]!=71) fprintf(stderr,"pixel=%x word=%x\n",pixels[i],words[32+i]);
      CHECK(pixels[i]==0xff000047 && words[32+i]==71 && !words[4096+i]);
    }
    puts("vertex/fragment sparse read, fragment store and discard PASS");
  }
}
