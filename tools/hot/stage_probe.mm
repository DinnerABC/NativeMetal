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
    auto compiler=[d newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&error];
    auto ad=[MTL4ArgumentTableDescriptor new]; ad.maxBufferBindCount=1;
    auto q=[d newMTL4CommandQueue];
    auto done=dispatch_semaphore_create(0);
    __block NSError *failure=nil;
    for (int mode : {0,1,2}) {
        bool exchange=mode==1;
        auto fd=[MTL4LibraryFunctionDescriptor new];
        fd.library=lib; fd.name=mode==2?@"tileImage":exchange?@"tileExchange":@"tileCounts";
        auto desc=[MTL4TileRenderPipelineDescriptor new];
        desc.tileFunctionDescriptor=fd;
        desc.requiredThreadsPerThreadgroup=MTLSizeMake(4,4,1);
        desc.colorAttachments[0].pixelFormat=MTLPixelFormatRGBA8Unorm;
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
        auto table=[d newArgumentTableWithDescriptor:ad error:&error];
        CHECK(tex && out && table);
        [table setAddress:out.gpuAddress atIndex:0];
        auto rp=[MTL4RenderPassDescriptor new];
        if (exchange) rp.threadgroupMemoryLength=64;
        if (mode==2) {
            CHECK(p.imageblockSampleLength==8);
            CHECK([p imageblockMemoryLengthForDimensions:MTLSizeMake(16,16,1)]==2048);
            rp.imageblockSampleLength=p.imageblockSampleLength;
        }
        rp.tileWidth=16; rp.tileHeight=16;
        rp.colorAttachments[0].texture=tex;
        rp.colorAttachments[0].loadAction=MTLLoadActionClear;
        rp.colorAttachments[0].storeAction=MTLStoreActionStore;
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
        if (exchange) [enc setThreadgroupMemoryLength:64 offset:0 atIndex:0];
        [enc dispatchThreadsPerTile:MTLSizeMake(4,4,1)];
        [enc endEncoding]; [cb endCommandBuffer];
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
        printf("tile mode=%d 4x3 groups x 16 threads + 64 guard words PASS\n",mode);
    }
    auto meshLib=[d newLibraryWithURL:[NSURL fileURLWithPath:@"mesh.metallib"] error:&error];
    CHECK(meshLib);
    auto function=[&](NSString *name) {
        auto fn=[MTL4LibraryFunctionDescriptor new];
        fn.library=meshLib;
        fn.name=name;
        return fn;
    };
    auto md=[MTL4MeshRenderPipelineDescriptor new];
    md.objectFunctionDescriptor=function(@"emitObject");
    md.meshFunctionDescriptor=function(@"emitMesh");
    md.fragmentFunctionDescriptor=function(@"meshSolid");
    md.payloadMemoryLength=16;
    md.maxTotalThreadgroupsPerMeshGrid=1;
    md.rasterizationEnabled=YES;
    md.colorAttachments[0].pixelFormat=MTLPixelFormatRGBA8Unorm;
    md.colorAttachments[0].writeMask=MTLColorWriteMaskAll;
    auto meshPS=[compiler newRenderPipelineStateWithDescriptor:md dynamicLinkingDescriptor:nil
                                      compilerTaskOptions:nil error:&error];
    if (!meshPS) NSLog(@"mesh pipeline %@",error);
    CHECK(meshPS);
    auto rtDesc=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                 width:64 height:64 mipmapped:NO];
    rtDesc.usage=MTLTextureUsageRenderTarget|MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite;
    rtDesc.storageMode=MTLStorageModePrivate;
    auto rt=[d newTextureWithDescriptor:rtDesc];
    auto buf=[d newBufferWithLength:64*64*4 options:MTLResourceStorageModeShared];
    auto q2=[d newCommandQueue];
    CHECK(rt && buf && q2);
    // Exercise the backing primitives independently of Metal sparse
    // residency. Never bind or access the protected hole.
    constexpr size_t page=16384;
    auto pages=(uint8_t *)mmap(nullptr,3*page,PROT_NONE,MAP_PRIVATE|MAP_ANON,-1,0);
    CHECK(pages!=MAP_FAILED && !mprotect(pages,page,PROT_READ|PROT_WRITE) &&
          !mprotect(pages+2*page,page,PROT_READ|PROT_WRITE));
    for (unsigned round=0;round<2;round++) @autoreleasepool {
        auto view=[&](unsigned slot) {
            return [d newBufferWithBytesNoCopy:pages+slot*page length:page
                                      options:MTLResourceStorageModeShared deallocator:nil];
        };
        auto a=view(0), b=view(2), alias=view(0);
        CHECK(a && b && alias && a.gpuAddress && b.gpuAddress && a.gpuAddress!=b.gpuAddress);
        auto cmd=[q2 commandBuffer];
        auto blit=[cmd blitCommandEncoder];
        [blit fillBuffer:a range:NSMakeRange(0,page) value:0x31+round];
        [blit fillBuffer:b range:NSMakeRange(0,page) value:0x83+round];
        [blit endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
        CHECK(cmd.status==MTLCommandBufferStatusCompleted);
        auto read=[q2 commandBuffer];
        auto copy=[read blitCommandEncoder];
        [copy copyFromBuffer:alias sourceOffset:0 toBuffer:buf destinationOffset:0 size:page];
        [copy endEncoding]; [read commit]; [read waitUntilCompleted];
        CHECK(read.status==MTLCommandBufferStatusCompleted);
        for (size_t k=0;k<page;k++)
            CHECK(pages[k]==0x31+round && pages[2*page+k]==0x83+round &&
                  ((uint8_t *)buf.contents)[k]==0x31+round);
        printf("separate page imports round=%u alias_same_va=%d adjacent_va=%d PASS\n",
               round,a.gpuAddress==alias.gpuAddress,a.gpuAddress+page==b.gpuAddress);
    }
    // Buffers can be retained by a completed queue. Keep the mapping
    // alive until this short-lived test process exits.
    md.objectFunctionDescriptor=nil;
    md.payloadMemoryLength=0;
    md.meshFunctionDescriptor=function(@"standaloneMesh");
    auto standalone=[compiler newRenderPipelineStateWithDescriptor:md dynamicLinkingDescriptor:nil
                                              compilerTaskOptions:nil error:&error];
    if (!standalone) NSLog(@"standalone mesh pipeline %@",error);
    CHECK(standalone);
    md.meshFunctionDescriptor=function(@"gridDirect");
    md.maxTotalThreadgroupsPerMeshGrid=8;
    auto gridDirect=[compiler newRenderPipelineStateWithDescriptor:md dynamicLinkingDescriptor:nil
                                              compilerTaskOptions:nil error:&error];
    if (!gridDirect) NSLog(@"direct grid %@",error);
    CHECK(gridDirect);
    md.objectFunctionDescriptor=function(@"gridObject");
    md.meshFunctionDescriptor=function(@"gridMesh");
    md.fragmentFunctionDescriptor=function(@"gridColor");
    md.payloadMemoryLength=16;
    md.maxTotalThreadgroupsPerMeshGrid=2;
    auto gridPS=[compiler newRenderPipelineStateWithDescriptor:md dynamicLinkingDescriptor:nil
                                              compilerTaskOptions:nil error:&error];
    if (!gridPS) NSLog(@"grid pipeline %@",error);
    CHECK(gridPS);
    md.objectFunctionDescriptor=function(@"variableObject");
    md.maxTotalThreadgroupsPerMeshGrid=4;
    auto variable=[compiler newRenderPipelineStateWithDescriptor:md dynamicLinkingDescriptor:nil
                                              compilerTaskOptions:nil error:&error];
    CHECK(variable);
    md.objectFunctionDescriptor=nil;
    md.payloadMemoryLength=0;
    md.fragmentFunctionDescriptor=function(@"edgeColor");
    id<MTLRenderPipelineState> shapes[3]={};
    for (unsigned i=0;i<3;i++) {
        md.meshFunctionDescriptor=function(@[@"faces",@"edges",@"dots"][i]);
        shapes[i]=[compiler newRenderPipelineStateWithDescriptor:md dynamicLinkingDescriptor:nil
                                             compilerTaskOptions:nil error:&error];
        if (!shapes[i]) NSLog(@"shape %u %@",i,error);
        CHECK(shapes[i]);
    }
    auto tileFn=[MTL4LibraryFunctionDescriptor new];
    tileFn.library=lib; tileFn.name=@"tileAttachment";
    auto tileDesc=[MTL4TileRenderPipelineDescriptor new];
    tileDesc.tileFunctionDescriptor=tileFn;
    tileDesc.colorAttachments[0].pixelFormat=MTLPixelFormatRGBA8Unorm;
    tileDesc.requiredThreadsPerThreadgroup=MTLSizeMake(16,16,1);
    tileDesc.threadgroupSizeMatchesTileSize=YES;
    auto attachment=[compiler newRenderPipelineStateWithDescriptor:tileDesc dynamicLinkingDescriptor:nil
                                          compilerTaskOptions:nil error:&error];
    if (!attachment) NSLog(@"tile attachment %@",error);
    CHECK(attachment);
    tileFn.name=@"tileImplicit";
    tileDesc.tileFunctionDescriptor=tileFn;
    auto implicit=[compiler newRenderPipelineStateWithDescriptor:tileDesc dynamicLinkingDescriptor:nil
                                         compilerTaskOptions:nil error:&error];
    if (!implicit) NSLog(@"implicit tile %@",error);
    CHECK(implicit);
    // Exercise partial right and bottom tiles, including one valid
    // pixel in the final workgroup. Padding must survive the readback.
    for (auto dims : {MTLSizeMake(61,39,1), MTLSizeMake(17,17,1)}) {
        rtDesc.width=dims.width;
        rtDesc.height=dims.height;
        auto edge=[d newTextureWithDescriptor:rtDesc];
        CHECK(edge);
        auto pass=[MTL4RenderPassDescriptor new];
        pass.tileWidth=pass.tileHeight=16;
        pass.colorAttachments[0].texture=edge;
        pass.colorAttachments[0].loadAction=MTLLoadActionClear;
        pass.colorAttachments[0].clearColor=MTLClearColorMake(1,0,0,1);
        pass.colorAttachments[0].storeAction=MTLStoreActionStore;
        auto cb=[d newCommandBuffer];
        [cb beginCommandBufferWithAllocator:[d newCommandAllocator]];
        auto re=[cb renderCommandEncoderWithDescriptor:pass];
        CHECK(re);
        [re setRenderPipelineState:implicit];
        [re dispatchThreadsPerTile:MTLSizeMake(16,16,1)];
        [re endEncoding]; [cb endCommandBuffer];
        auto options=[MTL4CommitOptions new];
        failure=nil;
        [options addFeedbackHandler:^(id<MTL4CommitFeedback> f) {
            failure=f.error; dispatch_semaphore_signal(done);
        }];
        [q commit:&cb count:1 options:options];
        CHECK(!dispatch_semaphore_wait(done,dispatch_time(DISPATCH_TIME_NOW,10LL*NSEC_PER_SEC)));
        if (failure) NSLog(@"edge %@",failure);
        CHECK(!failure);
        auto dst=[d newBufferWithLength:256*64 options:MTLResourceStorageModeShared];
        CHECK(dst && dst.contents);
        memset(dst.contents,0x5a,dst.length);
        auto copy=[q2 commandBuffer]; auto blit=[copy blitCommandEncoder];
        [blit copyFromTexture:edge sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0)
                sourceSize:dims toBuffer:dst destinationOffset:0 destinationBytesPerRow:256
                destinationBytesPerImage:256*dims.height];
        [blit endEncoding]; [copy commit]; [copy waitUntilCompleted];
        CHECK(copy.status==MTLCommandBufferStatusCompleted);
        for (NSUInteger i=0;i<4096;++i) {
            uint32_t expected=i%64<dims.width && i/64<dims.height ? 0xffff0000 : 0x5a5a5a5a;
            if (((uint32_t*)dst.contents)[i]!=expected) {
                printf("edge mismatch at %lu got=%08x expected=%08x\n",i,((uint32_t*)dst.contents)[i],expected);
                return 1;
            }
        }
        printf("implicit edge %lux%lu with readback padding PASS\n",dims.width,dims.height);
    }
    auto textures=[MTL4ArgumentTableDescriptor new];
    textures.maxTextureBindCount=1;
    auto shared=[d newArgumentTableWithDescriptor:textures error:&error];
    CHECK(shared);
    [shared setTexture:rt.gpuResourceID atIndex:0];
    for (int variant : {-1,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}) {
        bool direct=variant>1;
        bool tilePass=variant==13 || variant==14;
        bool indirectDraw=(variant>=10 && variant<=12) || variant==15;
        bool culled=variant==3;
        int direction=direct?0:variant;
        float shift=direction*.5f;
        float control[]={shift,culled?0.f:1.f};
        auto offsets=[d newBufferWithBytes:control length:sizeof(control) options:MTLResourceStorageModeShared];
        auto args=[d newArgumentTableWithDescriptor:ad error:&error];
        CHECK(offsets && args);
        [args setAddress:offsets.gpuAddress atIndex:0];
        const uint32_t dimensions[]={variant==15?UINT32_MAX:variant==12?0u:2u,variant==10?2u:1u,variant==10?2u:1u};
        auto source=[d newBufferWithBytes:dimensions length:12 options:MTLResourceStorageModeShared];
        auto indirect=[d newBufferWithLength:32 options:MTLResourceStorageModePrivate];
        auto resources=[d newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&error];
        [resources addAllocation:indirect]; [resources addAllocation:source];
        [resources addAllocation:rt]; [resources addAllocation:offsets];
        [resources commit]; [q addResidencySet:resources];
        auto pass=[MTL4RenderPassDescriptor new];
        if (tilePass) { pass.tileWidth=16; pass.tileHeight=16; }
        pass.colorAttachments[0].texture=rt;
        pass.colorAttachments[0].loadAction=MTLLoadActionClear;
        pass.colorAttachments[0].storeAction=MTLStoreActionStore;
        pass.colorAttachments[0].clearColor=MTLClearColorMake(0,0,0,1);
        auto command=[d newCommandBuffer];
        auto arena=[d newCommandAllocator];
        [command beginCommandBufferWithAllocator:arena];
        if (indirectDraw) {
            auto copy=[command computeCommandEncoder];
            [copy copyFromBuffer:source sourceOffset:0 toBuffer:indirect destinationOffset:4 size:12];
            [copy endEncoding];
        }
        auto render=[command renderCommandEncoderWithDescriptor:pass];
        id<MTLRenderPipelineState> selected=direct?standalone:meshPS;
        if (tilePass) selected=shapes[0];
        else if (indirectDraw) selected=variant==11?variable:gridDirect;
        else if (variant>=7) selected=shapes[variant-7];
        else if (variant==6) selected=variable;
        else if (variant==5) selected=gridPS;
        else if (variant==4) selected=gridDirect;
        [render setRenderPipelineState:selected];
        [render setArgumentTable:args atStages:direct?MTLRenderStageMesh:MTLRenderStageObject];
        auto one=MTLSizeMake(1,1,1);
        if (indirectDraw) {
            [render drawMeshThreadgroupsWithIndirectBuffer:indirect.gpuAddress+4 threadsPerObjectThreadgroup:one
                              threadsPerMeshThreadgroup:variant==11?MTLSizeMake(4,1,1):one];
        } else if (variant>=7) {
            [render drawMeshThreadgroups:one threadsPerObjectThreadgroup:one threadsPerMeshThreadgroup:one];
        } else if (variant==6) {
            [render drawMeshThreadgroups:MTLSizeMake(2,1,1) threadsPerObjectThreadgroup:one
                threadsPerMeshThreadgroup:MTLSizeMake(4,1,1)];
        } else if (variant==5) {
            [render setObjectThreadgroupMemoryLength:16 atIndex:0];
            [render drawMeshThreads:MTLSizeMake(4,2,1) threadsPerObjectThreadgroup:MTLSizeMake(2,1,1)
                threadsPerMeshThreadgroup:MTLSizeMake(4,1,1)];
        }
        else if (variant==4)
            [render drawMeshThreadgroups:MTLSizeMake(2,2,2) threadsPerObjectThreadgroup:one
                threadsPerMeshThreadgroup:one];
        else if (direct)
            [render drawMeshThreadgroups:one threadsPerObjectThreadgroup:MTLSizeMake(0,0,0)
                threadsPerMeshThreadgroup:MTLSizeMake(3,1,1)];
        else if (direction<0)
            [render drawMeshThreadgroups:one threadsPerObjectThreadgroup:one threadsPerMeshThreadgroup:one];
        else
            [render drawMeshThreads:one threadsPerObjectThreadgroup:one threadsPerMeshThreadgroup:one];
        if (tilePass) {
            [render setRenderPipelineState:variant==13?attachment:implicit];
            if (variant==13) [render setArgumentTable:shared atStages:MTLRenderStageTile];
            [render dispatchThreadsPerTile:MTLSizeMake(16,16,1)];
            [render setRenderPipelineState:shapes[1]];
            [render drawMeshThreadgroups:one threadsPerObjectThreadgroup:one threadsPerMeshThreadgroup:one];
        }
        [render endEncoding]; [command endCommandBuffer];
        failure=nil;
        // The framework consumes the feedback dispatch when it runs.
        auto options=[MTL4CommitOptions new];
        [options addFeedbackHandler:^(id<MTL4CommitFeedback> f) {
            failure=f.error; dispatch_semaphore_signal(done);
        }];
        [q commit:&command count:1 options:options];
        CHECK(!dispatch_semaphore_wait(done,dispatch_time(DISPATCH_TIME_NOW,10LL*NSEC_PER_SEC)));
        if (failure) NSLog(@"mesh dispatch %@",failure);
        CHECK(!failure);
        [q removeResidencySet:resources];
        auto copy=[q2 commandBuffer]; auto blit=[copy blitCommandEncoder];
        [blit copyFromTexture:rt sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0)
                sourceSize:MTLSizeMake(64,64,1) toBuffer:buf destinationOffset:0
                destinationBytesPerRow:256 destinationBytesPerImage:16384];
        [blit endEncoding]; [copy commit]; [copy waitUntilCompleted];
        CHECK(copy.status==MTLCommandBufferStatusCompleted);
        unsigned errors=0,red=0;
        for (int y=0;y<64;y++) for (int x=0;x<64;x++) {
            float dx=fabsf((x+.5f)/32.f-1.f-shift);
            bool covered=!culled && dx<(y+.5f)/64.f;
            auto pixel=((uint32_t *)buf.contents)[64*y+x];
            red+=pixel==0xff0000ffu;
            uint32_t ref=covered?0xff0000ffu:0xff000000u;
            if (variant==4 || variant==10) ref=0xff000000u|(((x/32)^(y/16)^(y/32))&1)*255;
            if (variant>=5 && variant!=10) ref=0xff000000u|((x/32)^((x/16)&1))*255|((y/16)&1)*0xff00|(y/32)*0xff0000;
            if (((variant==6 || variant==11) && y>=48) || variant==12 || variant==15) ref=0xff000000u;
            if (variant==7) ref=x+y<63?0xff0000ffu:0xff00ff00u;
            if (variant==8) ref=x>=8 && x<56 && (y==16 || y==48)?
                (y==16?0xff0000ffu:0xff00ff00u):0xff000000u;
            if (variant==9) ref=abs(y-16)<=1 && (abs(x-16)<=1 || abs(x-48)<=1)?
                (x<32?0xff0000ffu:0xff00ff00u):0xff000000u;
            if (tilePass) {
                ref=x+y<63?0xffff0000u:0xff0000ffu;
                if (x>=8 && x<56 && (y==16 || y==48)) ref=y==16?0xff0000ffu:0xff00ff00u;
            }
            if (pixel!=ref && errors++<3) printf("variant=%d (%d,%d) got=%08x ref=%08x\n",variant,x,y,pixel,ref);
        }
        printf("variant=%d object=%d shift=%.1f culled=%d mesh red=%u pixel_errors=%u/4096\n",variant,!direct || variant==5 || variant==6 || variant==11,shift,culled,red,errors);
        CHECK(errors==0);
    }
    return 0;
  }
}
