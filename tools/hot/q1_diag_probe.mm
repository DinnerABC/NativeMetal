#include "hot_device.h"
#include <algorithm>
#include <cmath>
#include <vector>
#include <time.h>
#include <cstring>
#define CHECK(x) do { if (!(x)) { printf("FAIL line=%d %s\n",__LINE__,#x); return false; } } while(0)

static bool finish(id<MTLCommandBuffer> cb) {
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) NSLog(@"%@",cb.error);
    return cb.status==MTLCommandBufferStatusCompleted;
}
static id<MTLTexture> texture(id<MTLDevice> d, MTLPixelFormat fmt, unsigned w, unsigned h,
                              MTLTextureUsage usage, unsigned samples=1) {
    auto td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:w height:h mipmapped:NO];
    td.usage=usage;
    td.storageMode=MTLStorageModePrivate;
    if (samples>1) {
        td.textureType=MTLTextureType2DMultisample;
        td.sampleCount=samples;
    }
    return [d newTextureWithDescriptor:td];
}
static id<MTLBuffer> readback(id<MTLCommandQueue> q,id<MTLTexture> t,unsigned bpp,
                               MTLBlitOption opt=MTLBlitOptionNone) {
    NSUInteger row=(t.width*bpp+255)&~255ul;
    auto b=[q.device newBufferWithLength:row*t.height options:MTLResourceStorageModeShared];
    auto cb=[q commandBuffer];
    auto e=[cb blitCommandEncoder];
    if (!b || !e) return nil;
    [e copyFromTexture:t sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0)
        sourceSize:MTLSizeMake(t.width,t.height,1) toBuffer:b destinationOffset:0
        destinationBytesPerRow:row destinationBytesPerImage:b.length options:opt];
    [e endEncoding];
    return finish(cb) ? b : nil;
}
#import <mach/mach.h>
@interface NSObject (Q1)
- (NSDictionary *)nmTelemetrySnapshot;
- (NSDictionary *)nmBreadcrumbSnapshot;
@end
constexpr unsigned N=192;
constexpr auto fmt=MTLPixelFormatRGBA16Float;
static bool save(id<MTLCommandQueue> q,id<MTLTexture> tex,NSString *name) {
    auto b=readback(q,tex,8);
    CHECK(b && b.contents);
    auto data=[NSData dataWithBytes:b.contents length:N*N*8];
    CHECK([data writeToFile:[name stringByAppendingString:@".rgba16f"] atomically:YES]);
    auto h=(uint16_t*)b.contents;
    unsigned bad=0;
    for (unsigned i=0;i<N*N*4;i++) bad+=(h[i]&0x7c00)==0x7c00;
    printf("%s nonfinite=%u\n",name.UTF8String,bad);
    return bad==0;
}
static id<MTLRenderPipelineState> pipeline(id<MTLDevice> d,id<MTLLibrary> lib,NSString *fn,int count) {
    auto pd=[MTLRenderPipelineDescriptor new];
    pd.label=fn;
    pd.vertexFunction=[lib newFunctionWithName:@"screen"];
    pd.fragmentFunction=[lib newFunctionWithName:fn];
    for(int i=0;i<count;i++) pd.colorAttachments[i].pixelFormat=fmt;
    NSError *err=nil;
    auto p=[d newRenderPipelineStateWithDescriptor:pd error:&err];
    if (!p) NSLog(@"%@",err);
    return p;
}
static bool submit(id<MTL4CommandQueue> q,id<MTL4CommandBuffer> cb) {
    [cb endCommandBuffer];
    auto done=dispatch_semaphore_create(0);
    auto opts=[MTL4CommitOptions new];
    __block NSError *failure=nil;
    [opts addFeedbackHandler:^(id<MTL4CommitFeedback> fb){
        failure=fb.error;
        dispatch_semaphore_signal(done);
    }];
    [q commit:&cb count:1 options:opts];
    CHECK(!dispatch_semaphore_wait(done,dispatch_time(DISPATCH_TIME_NOW,15LL*NSEC_PER_SEC)));
    if(failure) NSLog(@"%@",failure);
    return !failure;
}

// Mode zero switches two non-identity permutations. Modes 1..3 share
// identical per-target shading so a mid-encoder swap only forces a split.
static bool mapped(id<MTLCommandQueue> q,id<MTLLibrary> lib,int mode) {
    auto d=q.device;
    bool inherited=mode==4;
    if(inherited) mode=0;
    int count=mode?2:4;
    auto p=pipeline(d,lib,mode?@"split":@"mrt",count);
    if(inherited){
        auto pd=[MTL4RenderPipelineDescriptor new];
        auto vs=[MTL4LibraryFunctionDescriptor new];
        auto fs=[MTL4LibraryFunctionDescriptor new];
        vs.library=fs.library=lib;
        vs.name=@"screen";
        fs.name=@"mrt";
        pd.vertexFunctionDescriptor=vs;
        pd.fragmentFunctionDescriptor=fs;
        pd.colorAttachmentMappingState=MTL4LogicalToPhysicalColorAttachmentMappingStateInherited;
        for(int j=0;j<4;j++) pd.colorAttachments[j].pixelFormat=fmt;
        auto compiler=[d newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:nil];
        p=[compiler newRenderPipelineStateWithDescriptor:pd dynamicLinkingDescriptor:nil
                                      compilerTaskOptions:nil error:nil];
    }
    auto pass=[MTL4RenderPassDescriptor new];
    pass.supportColorAttachmentMapping=YES;
    auto queue=[d newMTL4CommandQueue];
    auto rs=[d newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:nil];
    auto alloc=[d newCommandAllocator];
    auto cb=[d newCommandBuffer];
    CHECK(p && queue && rs && alloc && cb);
    for(int i=0;i<count;i++){
        auto a=pass.colorAttachments[i];
        a.texture=texture(d,fmt,N,N,MTLTextureUsageRenderTarget);
        CHECK(a.texture);
        a.loadAction=MTLLoadActionClear;
        a.storeAction=MTLStoreActionStore;
        [rs addAllocation:a.texture];
    }
    [rs commit];
    [queue addResidencySet:rs];
    [cb beginCommandBufferWithAllocator:alloc];
    auto enc=[cb renderCommandEncoderWithDescriptor:pass];
    for(unsigned half=0;half<2;half++){
        if(mode==3 && half){
            [enc endEncoding];
            for(int i=0;i<count;i++) pass.colorAttachments[i].loadAction=MTLLoadActionLoad;
            enc=[cb renderCommandEncoderWithDescriptor:pass];
        }
        CHECK(enc);
        if(!mode || (mode==2 && half)){
            auto map=[MTLLogicalToPhysicalColorAttachmentMap new];
            for(int i=0;i<count;i++) [map setPhysicalIndex:(i+(mode?1:half+1))%count forLogicalIndex:i];
            [enc setColorAttachmentMap:map];
        }
        [enc setRenderPipelineState:p];
        [enc setScissorRect:MTLScissorRect{half*N/2,0,N/2,N}];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    }
    [enc endEncoding];
    CHECK(submit(queue,cb));
    [queue removeResidencySet:rs];
    for(int i=0;i<count;i++){
        NSString *name=mode?[NSString stringWithFormat:@"split_%c_%d",'A'+mode-1,i]:
                            [NSString stringWithFormat:inherited?@"mrt_inherited_%d":@"mrt_remap_%d",i];
        CHECK(save(q,pass.colorAttachments[i].texture,name));
    }
    return true;
}
static id<MTLTexture> mipView(id<MTLDevice> d) {
    auto td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
            width:32 height:32 mipmapped:YES];
    td.usage=MTLTextureUsageShaderRead|MTLTextureUsagePixelFormatView;
    td.storageMode=MTLStorageModeShared;
    auto t=[d newTextureWithDescriptor:td];
    for(unsigned i=0;i<6;i++){
        unsigned w=32>>i;
        std::vector<uint32_t> color(w*w,0xff000000u|((20+35*i)<<16)|((200-23*i)<<8)|(15+7*i));
        [t replaceRegion:MTLRegionMake2D(0,0,w,w) mipmapLevel:i withBytes:color.data() bytesPerRow:w*4];
    }
    return [t newTextureViewWithPixelFormat:td.pixelFormat textureType:MTLTextureType2D
            levels:NSMakeRange(0,6) slices:NSMakeRange(0,1)
            swizzle:MTLTextureSwizzleChannels{MTLTextureSwizzleBlue,MTLTextureSwizzleRed,
                                               MTLTextureSwizzleGreen,MTLTextureSwizzleAlpha}];
}
static bool classic(id<MTLCommandQueue> q,id<MTLLibrary> lib,bool trace) {
    auto d=q.device;
    auto cb=[q commandBuffer];
    auto view=mipView(d);
    auto buf=[d newBufferWithLength:256 options:MTLResourceStorageModeShared];
    auto cs=[d newComputePipelineStateWithFunction:[lib newFunctionWithName:@"tick"] error:nil];
    id<MTLTexture> targets[2];
    CHECK(cb && view && cs && buf);
    for(int i=0;i<2;i++){
        auto rp=[MTLRenderPassDescriptor renderPassDescriptor];
        targets[i]=texture(d,fmt,N,N,MTLTextureUsageRenderTarget);
        rp.colorAttachments[0].texture=targets[i];
        rp.colorAttachments[0].loadAction=MTLLoadActionClear;
        rp.colorAttachments[0].storeAction=MTLStoreActionStore;
        auto ps=pipeline(d,lib,i?@"edge":@"mip",1);
        auto e=[cb renderCommandEncoderWithDescriptor:rp];
        CHECK(e && ps);
        [e setRenderPipelineState:ps];
        if(!i) [e setFragmentTexture:view atIndex:0];
        for(unsigned x=0;x<N;x+=N/2){
            [e setScissorRect:MTLScissorRect{x,0,N/2,N}];
            [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        }
        [e endEncoding];
        auto ce=[cb computeCommandEncoder];
        CHECK(ce);
        [ce setComputePipelineState:cs];
        [ce setBuffer:buf offset:i*128 atIndex:0];
        [ce dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        [ce endEncoding];
    }
    CHECK(finish(cb));
    if(trace){
        CHECK([cb respondsToSelector:@selector(nmBreadcrumbSnapshot)]);
        NSDictionary *s=[(NSObject*)cb nmBreadcrumbSnapshot];
        // Reading a completed CB must not touch its retired device state.
        CHECK([s isEqual:[(NSObject*)cb nmBreadcrumbSnapshot]]);
        NSLog(@"GPU breadcrumb %@",s);
        auto stats=[(NSObject*)d nmTelemetrySnapshot];
        bool sys=getenv("NATIVE_METAL_FORCE_SYSMEM") && !strcmp(getenv("NATIVE_METAL_FORCE_SYSMEM"),"1");
        CHECK([stats[sys?@"sysmem_pass_count":@"gmem_pass_count"] intValue]>=2);
        constexpr int expected=2*(2+2*2+2);
        CHECK([s[@"read_status"] isEqual:@0] && [s[@"last"] intValue]==expected &&
              [s[@"total"] intValue]==expected && [s[@"records"] count]==expected);
    }
    if(trace) puts("Q2 breadcrumb 16/16");
    for(int i=0;i<64;i++) CHECK(((uint32_t*)buf.contents)[i]==17u+(i%32));
    return save(q,targets[0],@"mip_swizzle") && save(q,targets[1],@"fp16_edge");
}

static bool fetchAccum(id<MTLCommandQueue> q,id<MTLLibrary> lib) {
    auto d=q.device;
    auto target=texture(d,fmt,N,N,MTLTextureUsageRenderTarget);
    auto p=pipeline(d,lib,@"accumulate",1);
    auto cb=[q commandBuffer];
    CHECK(target && p && cb);
    auto fused=[&]() -> long long {
        if (![d respondsToSelector:@selector(nmTelemetrySnapshot)]) return -1;
        return [[(NSObject*)d nmTelemetrySnapshot][@"gmem_fused_pass_count"] longLongValue];
    };
    auto start=fused();
    for(int i=0;i<4;i++){
        auto rp=[MTLRenderPassDescriptor renderPassDescriptor];
        auto a=rp.colorAttachments[0];
        a.texture=target;
        a.clearColor=MTLClearColorMake(0,0,0,0);
        a.loadAction=i ? MTLLoadActionLoad : MTLLoadActionClear;
        a.storeAction=MTLStoreActionStore;
        auto e=[cb renderCommandEncoderWithDescriptor:rp];
        CHECK(e);
        [e setRenderPipelineState:p];
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [e endEncoding];
    }
    CHECK(finish(cb));
    printf("fetch_fused_delta=%lld\n",fused()-start);
    return save(q,target,@"fetch_accum");
}

// A real store/load boundary. Red must survive on the left, green can
// replace red only where both depth and stencil survived the first pass.
static bool depthSplit(id<MTLCommandQueue> q,id<MTLLibrary> lib) {
    auto d=q.device;
    constexpr auto ds=MTLPixelFormatDepth32Float_Stencil8;
    auto color=texture(d,fmt,N,N,MTLTextureUsageRenderTarget,4);
    auto depth=texture(d,ds,N,N,MTLTextureUsageRenderTarget,4);
    auto out=texture(d,fmt,N,N,MTLTextureUsageRenderTarget);
    auto cb=[q commandBuffer];
    CHECK(color && depth && out && cb);
    for(int i=0;i<2;i++){
        auto pd=[MTLRenderPipelineDescriptor new];
        pd.vertexFunction=[lib newFunctionWithName:@"screen"];
        pd.fragmentFunction=[lib newFunctionWithName:i?@"verify_depth":@"mark_depth"];
        pd.rasterSampleCount=4;
        pd.colorAttachments[0].pixelFormat=fmt;
        pd.depthAttachmentPixelFormat=pd.stencilAttachmentPixelFormat=ds;
        NSError *err=nil;
        auto p=[d newRenderPipelineStateWithDescriptor:pd error:&err];
        if(err) NSLog(@"%@",err);
        auto desc=[MTLDepthStencilDescriptor new];
        desc.depthCompareFunction=i?MTLCompareFunctionEqual:MTLCompareFunctionLess;
        desc.depthWriteEnabled=!i;
        auto st=[MTLStencilDescriptor new];
        st.stencilCompareFunction=i?MTLCompareFunctionEqual:MTLCompareFunctionAlways;
        st.depthStencilPassOperation=i?MTLStencilOperationKeep:MTLStencilOperationReplace;
        desc.frontFaceStencil=desc.backFaceStencil=st;
        auto state=[d newDepthStencilStateWithDescriptor:desc];
        auto rp=[MTLRenderPassDescriptor renderPassDescriptor];
        auto a=rp.colorAttachments[0];
        a.texture=color;
        if(i) a.resolveTexture=out;
        a.storeAction=i?MTLStoreActionMultisampleResolve:MTLStoreActionStore;
        rp.depthAttachment.texture=rp.stencilAttachment.texture=depth;
        rp.depthAttachment.clearDepth=1;
        rp.stencilAttachment.clearStencil=0;
        a.loadAction=rp.depthAttachment.loadAction=rp.stencilAttachment.loadAction=
            i?MTLLoadActionLoad:MTLLoadActionClear;
        rp.depthAttachment.storeAction=rp.stencilAttachment.storeAction=
            i?MTLStoreActionDontCare:MTLStoreActionStore;
        auto e=[cb renderCommandEncoderWithDescriptor:rp];
        CHECK(p && state && e);
        [e setRenderPipelineState:p];
        [e setDepthStencilState:state];
        [e setStencilReferenceValue:7];
        if(i) [e setScissorRect:MTLScissorRect{N/2,0,N/2,N}];
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [e endEncoding];
    }
    return finish(cb) && save(q,out,@"depth_stencil_msaa_split");
}

static bool stress(id<MTLDevice> d,id<MTLLibrary> lib) {
    auto q=[d newMTL4CommandQueue];
    // Keep a fixed, pre-touched buffer during measurement. Do not retain
    // Foundation dictionaries and telemetry objects from previous rounds.
    constexpr size_t stride=8192;
    std::vector<char> rows(21*stride, ' ');
    size_t sizes[21]={};
    CHECK(q);
    for(unsigned i=0;i<=1000;i++){
        if(i) @autoreleasepool {
            auto hd=[MTLHeapDescriptor new];
            hd.size=1024*1024;
            hd.storageMode=MTLStorageModePrivate;
            auto heap=[d newHeapWithDescriptor:hd];
            auto buffer=[heap newBufferWithLength:4096 options:MTLResourceStorageModePrivate];
            auto target=texture(d,fmt,32,32,MTLTextureUsageRenderTarget);
            auto view=mipView(d);
            auto pso=pipeline(d,lib,@"mip",1);
            auto rs=[d newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:nil];
            auto alloc=[d newCommandAllocator];
            auto cb=[d newCommandBuffer];
            CHECK(heap && buffer && view && target && rs && cb && alloc && pso);
            [rs addAllocation:heap];
            [rs addAllocation:target];
            [rs addAllocation:view.parentTexture];
            [rs commit];
            [q addResidencySet:rs];
            [cb beginCommandBufferWithAllocator:alloc];
            auto tableDesc=[MTL4ArgumentTableDescriptor new];
            tableDesc.maxTextureBindCount=1;
            auto table=[d newArgumentTableWithDescriptor:tableDesc error:nil];
            CHECK(table);
            [table setTexture:view.gpuResourceID atIndex:0];
            auto pass=[MTL4RenderPassDescriptor new];
            pass.colorAttachments[0].texture=target;
            pass.colorAttachments[0].loadAction=MTLLoadActionClear;
            pass.colorAttachments[0].storeAction=MTLStoreActionStore;
            auto e=[cb renderCommandEncoderWithDescriptor:pass];
            CHECK(e);
            [e setRenderPipelineState:pso];
            [e setArgumentTable:table atStages:MTLRenderStageFragment];
            [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [e endEncoding];
            auto ce=[cb computeCommandEncoder];
            CHECK(ce);
            [ce fillBuffer:buffer range:NSMakeRange(0,4096) value:0x37];
            [ce endEncoding];
            CHECK(submit(q,cb));
            [q removeResidencySet:rs];
            [alloc reset];
        }
        if(i%50==0) @autoreleasepool {
            task_vm_info_data_t vm{};
            mach_msg_type_number_t count=TASK_VM_INFO_COUNT;
            CHECK(task_info(mach_task_self(),TASK_VM_INFO,(task_info_t)&vm,&count)==KERN_SUCCESS);
            NSDictionary *snap=[d respondsToSelector:@selector(nmTelemetrySnapshot)] ?
                [(NSObject*)d nmTelemetrySnapshot] : @{};
            auto row=[NSJSONSerialization dataWithJSONObject:@{@"round":@(i),@"currentAllocatedSize":@(d.currentAllocatedSize),
                @"phys_footprint":@(vm.phys_footprint),@"rss":@(vm.resident_size),@"telemetry":snap} options:0 error:nil];
            CHECK(row && row.length<=stride);
            sizes[i/50]=row.length;
            memcpy(rows.data()+(i/50)*stride,row.bytes,row.length);
            printf("round=%u allocated=%lu footprint=%llu\n",i,d.currentAllocatedSize,vm.phys_footprint);
        }
    }
    auto samples=[NSMutableArray new];
    for(unsigned i=0;i<21;i++){
        auto row=[NSData dataWithBytes:rows.data()+i*stride length:sizes[i]];
        [samples addObject:[NSJSONSerialization JSONObjectWithData:row options:0 error:nil]];
    }
    auto slopes=[NSMutableDictionary new];
    for(NSString *key in @[@"currentAllocatedSize",@"phys_footprint",@"rss",
                           @"telemetry.pending_bo_free_count",@"telemetry.timed_out_retained_count"]){
        double xy=0,xx=0;
        for(NSDictionary *row in samples){
            double x=[row[@"round"] doubleValue]-600;
            if(x < -400) continue;
            NSNumber *v=[row valueForKeyPath:key];
            if(!v) continue;
            xy+=x*v.doubleValue;
            xx+=x*x;
        }
        if(xx) slopes[key]=@(xy/xx);
    }
    NSLog(@"steady slopes per round %@",slopes);
    auto data=[NSJSONSerialization dataWithJSONObject:@{@"samples":samples,@"slopes":slopes,
        @"steady_start":@200,@"device":d.name} options:NSJSONWritingPrettyPrinted error:nil];
    return [data writeToFile:@"leak.json" atomically:YES];
}
int main(int argc,char **argv) {
    @autoreleasepool {
        if(argc!=3) return 2;
        NSString *mode=[NSString stringWithUTF8String:argv[2]];
        bool apple=[mode isEqual:@"apple"],trace=[mode isEqual:@"candidate"];
        bool diagnostic=[mode isEqual:@"breadcrumb"];
        if(!apple && !trace && !diagnostic && ![mode isEqual:@"installed"]) return 2;
        auto d=create_device(apple?nullptr:argv[1],nullptr);
        NSLog(@"Q1 device=%@ lane=%@",d.name,mode);
        if(!d || (apple && ![d.name hasPrefix:@"Apple M6"])) return 3;
        NSError *err=nil;
        auto lib=[d newLibraryWithURL:[NSURL fileURLWithPath:@"../q1.metallib"] error:&err];
        auto q=[d newCommandQueue];
        if(!lib || !q){NSLog(@"%@",err);return 4;}
        if(diagnostic) return classic(q,lib,true) ? 0 : 6;
        for(int modeIndex=0;modeIndex<4;modeIndex++) @autoreleasepool {
            if(!mapped(q,lib,modeIndex)) return 5;
        }
        if(!classic(q,lib,false)) return 6;
        if(trace && ![d respondsToSelector:@selector(nmTelemetrySnapshot)]) return 8;
        if(!stress(d,lib)) return 7;
        @autoreleasepool { if(!mapped(q,lib,4)) return 9; }
        @autoreleasepool { if(!fetchAccum(q,lib)) return 10; }
        @autoreleasepool { if(!depthSplit(q,lib)) return 11; }
        puts("Q1 PASS");
    }
    return 0;
}
