#include "hot_device.h"
#import <MetalFX/MetalFX.h>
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

static bool resolve(id<MTLDevice> d,id<MTLLibrary> lib,unsigned filter,bool store,bool combined) {
    auto fmt=combined ? MTLPixelFormatDepth32Float_Stencil8 : MTLPixelFormatDepth32Float;
    auto usage=MTLTextureUsageRenderTarget|MTLTextureUsageShaderRead|MTLTextureUsagePixelFormatView;
    auto ms=texture(d,fmt,128,64,usage,4), dst=texture(d,fmt,128,64,usage);
    CHECK(ms && dst);
    auto pd=[MTLRenderPipelineDescriptor new];
    pd.vertexFunction=[lib newFunctionWithName:@"triangle"];
    pd.fragmentFunction=[lib newFunctionWithName:@"samples"];
    pd.rasterSampleCount=4;
    pd.depthAttachmentPixelFormat=fmt;
    if (combined) pd.stencilAttachmentPixelFormat=fmt;
    NSError *err=nil;
    auto ps=[d newRenderPipelineStateWithDescriptor:pd error:&err];
    if (!ps) NSLog(@"%@",err);
    CHECK(ps);
    auto ds=[MTLDepthStencilDescriptor new];
    ds.depthWriteEnabled=YES;
    ds.depthCompareFunction=MTLCompareFunctionAlways;
    if (combined) {
        auto st=[MTLStencilDescriptor new];
        st.depthStencilPassOperation=MTLStencilOperationReplace;
        ds.frontFaceStencil=ds.backFaceStencil=st;
    }
    auto rp=[MTLRenderPassDescriptor renderPassDescriptor];
    auto z=rp.depthAttachment;
    z.texture=ms;
    z.resolveTexture=dst;
    z.loadAction=MTLLoadActionClear;
    z.storeAction=store ? MTLStoreActionStoreAndMultisampleResolve : MTLStoreActionMultisampleResolve;
    z.depthResolveFilter=(MTLMultisampleDepthResolveFilter)filter;
    if (combined) {
        auto s=rp.stencilAttachment;
        s.texture=ms;
        s.resolveTexture=dst;
        s.loadAction=MTLLoadActionClear;
        s.storeAction=z.storeAction;
        s.stencilResolveFilter=store ? MTLMultisampleStencilResolveFilterDepthResolvedSample :
                                       MTLMultisampleStencilResolveFilterSample0;
    }
    auto q=[d newCommandQueue];
    auto cb=[q commandBuffer];
    auto e=[cb renderCommandEncoderWithDescriptor:rp];
    CHECK(e);
    [e setRenderPipelineState:ps];
    [e setDepthStencilState:[d newDepthStencilStateWithDescriptor:ds]];
    for (unsigned k=0;k<4;k++) {
        if (combined) [e setStencilReferenceValue:11+k];
        [e setFragmentBytes:&k length:4 atIndex:0];
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    }
    [e endEncoding];
    CHECK(finish(cb));
    auto zb=readback(q,dst,4,combined ? MTLBlitOptionDepthFromDepthStencil : MTLBlitOptionNone);
    auto sb=combined ? readback(q,dst,1,MTLBlitOptionStencilFromDepthStencil) : nil;
    CHECK(zb && (!combined || sb));
    unsigned dz=0,ds8=0;
    for (unsigned y=0;y<64;y++) for (unsigned x=0;x<128;x++) {
        float want=filter==0 ? .5f : filter==1 ? .125f : .875f;
        unsigned winner=store && filter ? ((x&8) ? 3-filter : filter) : 0;
        dz+=((float *)zb.contents)[128*y+x]!=want;
        if (combined) ds8+=((uint8_t *)sb.contents)[256*y+x]!=11+winner;
    }
    printf("resolve=%u store=%d combined=%d depth_errors=%u stencil_errors=%u\n",filter,store,combined,dz,ds8);
    return !dz && !ds8;
}

static bool mapped(id<MTLDevice> d,id<MTLLibrary> lib,bool inherited) {
    float rates[]={.5f,1,.5f};
    auto layer=[[MTLRasterizationRateLayerDescriptor alloc] initWithSampleCount:MTLSizeMake(3,3,1)
        horizontal:rates vertical:rates];
    auto map=[d newRasterizationRateMapWithDescriptor:[MTLRasterizationRateMapDescriptor
        rasterizationRateMapDescriptorWithScreenSize:MTLSizeMake(256,128,1) layer:layer]];
    CHECK(map && map.layerCount==1);
    auto sz=[map physicalSizeForLayer:0];
    CHECK(sz.width && sz.height);
    auto pd=[MTLRenderPipelineDescriptor new];
    pd.vertexFunction=[lib newFunctionWithName:@"halves"];
    pd.fragmentFunction=[lib newFunctionWithName:@"shade"];
    auto pass=[MTL4RenderPassDescriptor new];
    pass.rasterizationRateMap=map;
    pass.supportColorAttachmentMapping=YES;
    for (int i=0;i<2;i++) {
        pd.colorAttachments[i].pixelFormat=MTLPixelFormatRGBA8Unorm;
        auto a=pass.colorAttachments[i];
        a.texture=texture(d,MTLPixelFormatRGBA8Unorm,sz.width,sz.height,MTLTextureUsageRenderTarget);
        a.loadAction=MTLLoadActionClear;
        a.storeAction=MTLStoreActionStore;
        a.clearColor=MTLClearColorMake(0,0,0,1);
        CHECK(a.texture);
    }
    pd.depthAttachmentPixelFormat=pd.stencilAttachmentPixelFormat=MTLPixelFormatDepth32Float_Stencil8;
    auto ds=texture(d,pd.depthAttachmentPixelFormat,sz.width,sz.height,MTLTextureUsageRenderTarget);
    pass.depthAttachment.texture=pass.stencilAttachment.texture=ds;
    pass.depthAttachment.loadAction=pass.stencilAttachment.loadAction=MTLLoadActionClear;
    pass.depthAttachment.clearDepth=1;
    pass.depthAttachment.storeAction=pass.stencilAttachment.storeAction=MTLStoreActionStore;
    uint16_t idx[]={0,1,2,2,1,3};
    auto ib=[d newBufferWithBytes:idx length:sizeof(idx) options:MTLResourceStorageModeShared];
    NSError *err=nil;
    // A legacy PSO uses identity mapping even when the pass allows remapping.
    // Only the inherited Metal 4 PSO routes the second draw to attachment 1.
    id<MTLRenderPipelineState> ps=nil;
    if (inherited) {
        auto desc=[MTL4RenderPipelineDescriptor new];
        auto vs=[MTL4LibraryFunctionDescriptor new];
        auto fs=[MTL4LibraryFunctionDescriptor new];
        vs.library=fs.library=lib;
        vs.name=@"halves";
        fs.name=@"shade";
        desc.vertexFunctionDescriptor=vs;
        desc.fragmentFunctionDescriptor=fs;
        desc.colorAttachmentMappingState=MTL4LogicalToPhysicalColorAttachmentMappingStateInherited;
        for (int i=0;i<2;i++) desc.colorAttachments[i].pixelFormat=pd.colorAttachments[i].pixelFormat;
        auto compiler=[d newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&err];
        CHECK(compiler);
        ps=[compiler newRenderPipelineStateWithDescriptor:desc dynamicLinkingDescriptor:nil
                                     compilerTaskOptions:nil error:&err];
    } else {
        ps=[d newRenderPipelineStateWithDescriptor:pd error:&err];
    }
    if (!ps) NSLog(@"%@",err);
    auto q=[d newMTL4CommandQueue];
    auto rs=[d newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&err];
    auto ev=[d newSharedEvent];
    auto cb=[d newCommandBuffer];
    auto alloc=[d newCommandAllocator];
    CHECK(q && cb && alloc && ev && ps && rs && ds && ib);
    [rs addAllocation:ib];
    [rs addAllocation:ds];
    for (int i=0;i<2;i++) [rs addAllocation:pass.colorAttachments[i].texture];
    [rs commit];
    [q addResidencySet:rs];
    [cb beginCommandBufferWithAllocator:alloc];
    auto e=[cb renderCommandEncoderWithDescriptor:pass];
    CHECK(e);
    [e setRenderPipelineState:ps];
    [e setViewport:MTLViewport{8,4,240,120,0,1}];
    [e setScissorRect:MTLScissorRect{16,12,224,104}];
    [e setStencilReferenceValue:23];
    for (int i=0;i<2;i++) {
        if (i) {
            auto swap=[MTLLogicalToPhysicalColorAttachmentMap new];
            [swap setPhysicalIndex:1 forLogicalIndex:0];
            [swap setPhysicalIndex:0 forLogicalIndex:1];
            [e setColorAttachmentMap:swap];
        }
        auto state=[MTLDepthStencilDescriptor new];
        state.depthWriteEnabled=!i;
        state.depthCompareFunction=i ? MTLCompareFunctionEqual : MTLCompareFunctionLess;
        auto st=[MTLStencilDescriptor new];
        st.stencilCompareFunction=i ? MTLCompareFunctionEqual : MTLCompareFunctionAlways;
        st.depthStencilPassOperation=i ? MTLStencilOperationKeep : MTLStencilOperationReplace;
        state.frontFaceStencil=state.backFaceStencil=st;
        [e setDepthStencilState:[d newDepthStencilStateWithDescriptor:state]];
        [e drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:6 indexType:MTLIndexTypeUInt16
                     indexBuffer:ib.gpuAddress indexBufferLength:ib.length instanceCount:2];
    }
    [e endEncoding];
    [cb endCommandBuffer];
    [q commit:&cb count:1];
    [q signalEvent:ev value:1];
    CHECK([ev waitUntilSignaledValue:1 timeoutMS:10000]);
    [q removeResidencySet:rs];
    unsigned bad=0;
    for (int i=0;i<2;i++) {
        auto b=readback([d newCommandQueue],pass.colorAttachments[i].texture,4);
        CHECK(b);
        for (unsigned y=0;y<sz.height;y++) for (unsigned x=0;x<sz.width;x++) {
            auto p=[map mapPhysicalToScreenCoordinates:MTLCoordinate2D{x+.5f,y+.5f} forLayer:0];
            bool inside=p.x>=16 && p.x<240 && p.y>=12 && p.y<116;
            uint32_t ref=(inside && (!i || inherited)) ? (p.x<128 ? 0xff0000ffu : 0xff00ff00u) : 0xff000000u;
            bad+=((uint32_t*)b.contents)[y*((sz.width+63)&~63ul)+x]!=ref;
        }
    }
    printf("rate=%lux%lu indexed=1 instances=2 mapping=%s errors=%u\n",sz.width,sz.height,inherited?"inherited":"identity",bad);
    return !bad;
}

@protocol NMFXBridge
- (BOOL)nm_encodeClassicFX:(id)effect;
@end
static bool fx(id<MTLDevice> d,bool temporal,unsigned w,unsigned h,bool bridge=false,bool shortRun=false) {
    auto q=[d newCommandQueue];
    auto s=[MTLFXSpatialScalerDescriptor new];
    auto t=[MTLFXTemporalScalerDescriptor new];
    s.inputWidth=w; s.inputHeight=h;
    s.outputWidth=t.outputWidth=t.inputWidth=1920;
    s.outputHeight=t.outputHeight=t.inputHeight=1080;
    s.colorTextureFormat=s.outputTextureFormat=t.colorTextureFormat=t.outputTextureFormat=MTLPixelFormatRGBA16Float;
    s.colorProcessingMode=MTLFXSpatialScalerColorProcessingModeLinear;
    t.motionTextureFormat=MTLPixelFormatRG16Float;
    t.depthTextureFormat=MTLPixelFormatDepth32Float;
    t.inputContentPropertiesEnabled=YES;
    t.inputContentMaxScale=1.5f;
    t.inputContentMinScale=1;
    t.autoExposureEnabled=NO;
    NSError *err=nil;
    id<MTLFXTemporalScaler> ts=nil;
    id<MTL4FXSpatialScaler> sp=nil;
    if (temporal) {
        ts=[t newTemporalScalerWithDevice:d];
        CHECK(ts);
        ts.inputContentWidth=w;
        ts.inputContentHeight=h;
        ts.motionVectorScaleX=w;
        ts.motionVectorScaleY=h;
        ts.depthReversed=NO;
    } else {
        auto compiler=[d newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&err];
        CHECK(compiler);
        sp=[s newSpatialScalerWithDevice:d compiler:compiler];
        CHECK(sp);
    }
    unsigned W=temporal?1920:w,H=temporal?1080:h;
    auto color=texture(d,s.colorTextureFormat,W,H,temporal?ts.colorTextureUsage:sp.colorTextureUsage);
    auto output=texture(d,s.outputTextureFormat,1920,1080,temporal?ts.outputTextureUsage:sp.outputTextureUsage);
    auto upload=[d newBufferWithLength:W*H*12 options:MTLResourceStorageModeShared];
    CHECK(q && color && output && upload);
    memset(upload.contents,0,upload.length);
    auto data=(_Float16 *)upload.contents;
    for (unsigned y=0;y<h;y++) for (unsigned x=0;x<w;x++) {
        auto p=data+4*(y*W+x);
        p[0]=((x/32+y/32)&1)?.75f:.25f;
        p[1]=float(x)/w;
        p[2]=float(y)/h;
        p[3]=1;
    }
    auto init=[q commandBuffer];
    auto b=[init blitCommandEncoder];
    CHECK(b);
    if (temporal) {
        ts.motionTexture=texture(d,t.motionTextureFormat,W,H,ts.motionTextureUsage);
        ts.depthTexture=texture(d,t.depthTextureFormat,W,H,ts.depthTextureUsage|MTLTextureUsageRenderTarget);
        CHECK(ts.motionTexture && ts.depthTexture);
    }
    for (int i=0;i<=int(temporal);i++) {
        unsigned row=W*(i?4:8);
        [b copyFromBuffer:upload sourceOffset:i*W*H*8 sourceBytesPerRow:row sourceBytesPerImage:row*H
           sourceSize:MTLSizeMake(W,H,1) toTexture:i?ts.motionTexture:color destinationSlice:0
           destinationLevel:0 destinationOrigin:MTLOriginMake(0,0,0)];
    }
    [b endEncoding];
    id<MTL4CommandQueue> q4=nil;
    id<MTLResidencySet> rs=nil;
    id<MTLSharedEvent> ev=nil;
    id<MTL4CommandAllocator> alloc=nil;
    if (temporal) {
        auto rp=[MTLRenderPassDescriptor renderPassDescriptor];
        rp.depthAttachment.texture=ts.depthTexture;
        rp.depthAttachment.loadAction=MTLLoadActionClear;
        rp.depthAttachment.storeAction=MTLStoreActionStore;
        rp.depthAttachment.clearDepth=.5;
        [[init renderCommandEncoderWithDescriptor:rp] endEncoding];
        ts.colorTexture=color; ts.outputTexture=output;
    }
    if (!temporal || bridge) {
        q4=[d newMTL4CommandQueue]; ev=[d newSharedEvent]; alloc=[d newCommandAllocator];
        rs=[d newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&err];
        CHECK(q4 && rs && ev && alloc);
        [rs addAllocation:color]; [rs addAllocation:output]; [rs commit];
        if (bridge) { [rs addAllocation:ts.depthTexture]; [rs addAllocation:ts.motionTexture]; [rs commit]; }
        [q4 addResidencySet:rs];
        sp.colorTexture=color; sp.outputTexture=output;
    }
    CHECK(finish(init));
    std::vector<double> ms;
    auto now=[](){return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);};
    for (unsigned i=0;i<(shortRun?4u:36u);i++) @autoreleasepool {
        uint64_t start;
        if (temporal) {
            ts.reset=i==0;
            ts.jitterOffsetX=i&1?.25f:-.25f;
            ts.jitterOffsetY=i&2?.25f:-.25f;
        }
        if (temporal && !bridge) {
            auto cb=[q commandBuffer];
            [ts encodeToCommandBuffer:cb];
            start=now();
            CHECK(finish(cb));
        } else {
            if (i) [alloc reset];
            auto cmd=[d newCommandBuffer];
            CHECK(cmd);
            [cmd beginCommandBufferWithAllocator:alloc];
            if (bridge) { CHECK([(id<NMFXBridge>)cmd nm_encodeClassicFX:ts]); }
            else [sp encodeToCommandBuffer:cmd];
            [cmd endCommandBuffer];
            start=now();
            [q4 commit:&cmd count:1];
            [q4 signalEvent:ev value:i+1];
            CHECK([ev waitUntilSignaledValue:i+1 timeoutMS:10000]);
        }
        if (i>=4) ms.push_back((now()-start)*1e-6);
    }
    if (rs) [q4 removeResidencySet:rs];
    std::sort(ms.begin(),ms.end());
    auto pixels=readback(q,output,8);
    CHECK(pixels);
    auto p=(_Float16*)pixels.contents;
    unsigned bad=0;
    for (unsigned i=0;i<1920*1080*4;i++) bad+=!std::isfinite(float(p[i]));
    char name[80];
    snprintf(name,sizeof(name),"%s-%u",bridge?"bridged":temporal?"temporal":"spatial4",h);
    if (!shortRun) printf("fx=%s n=32 p50=%.5f p95=%.5f nonfinite=%u\n",name,ms[15],ms[30],bad);
    CHECK(!bad);
    // Reject a constant frame, swapped axes or a stale viewport.
    for (unsigned y : {270u,540u,810u}) for (unsigned x : {480u,960u,1440u}) {
        auto rgb=p+4*(1920*y+x);
        CHECK(fabsf(float(rgb[1])-x/1920.f)<.1f);
        CHECK(fabsf(float(rgb[2])-y/1080.f)<.1f);
    }
    NSString *file=[@(name) stringByAppendingString:@".rgba16f"];
    return [[NSData dataWithBytesNoCopy:p length:pixels.length freeWhenDone:NO] writeToFile:file atomically:YES];
}

static int compare(const char *ref,const char *candidate) {
    auto a=[NSData dataWithContentsOfFile:@(ref)], b=[NSData dataWithContentsOfFile:@(candidate)];
    if (a.length!=1920*1080*8 || b.length!=a.length) return 2;
    double sum=0,peak=0;
    unsigned wrong=0;
    for (unsigned i=0;i<a.length/2;i++) {
        double diff=fabs(double(((const _Float16*)a.bytes)[i])-((const _Float16*)b.bytes)[i]);
        if (!std::isfinite(diff)) return 3;
        sum+=diff; peak=std::max(peak,diff); wrong+=diff!=0;
    }
    printf("%.10g %.10g %u\n",sum/(a.length/2),peak,wrong);
    return getenv("NM_COMPARE_TEMPORAL") && peak>1e-3 ? 6 : 0;
}

int main(int argc,char **argv) {
 @autoreleasepool {
    setbuf(stdout,nullptr);
    if (argc==4 && !strcmp(argv[1],"--compare")) return compare(argv[2],argv[3]);

    setenv("NATIVE_METAL_SINGLE_SAMPLE","0",1);
    void *dl=nullptr;
    auto d=create_device(argc>1?argv[1]:nullptr,&dl);
    if (!d) { puts("FAIL no Metal device"); return 2; }
    if (getenv("NM_COMPARE_TEMPORAL")) {
        if (!fx(d,true,1280,720,false,true) || !fx(d,true,1280,720,true,true)) return 5;
        return compare("temporal-720.rgba16f","bridged-720.rgba16f");
    }
    if (argc>1) {
        Dl_info info{};
        auto imp=class_getMethodImplementation(object_getClass(d),@selector(newCommandQueue));
        if (!dladdr((void*)imp,&info) || !info.dli_fname || strcmp(info.dli_fname,argv[1])) return 3;
    }
    printf("device=%s NATIVE_METAL_SINGLE_SAMPLE=0\n",d.name.UTF8String);
    NSError *err=nil;
    auto lib=[d newLibraryWithURL:[NSURL fileURLWithPath:@"p8.metallib"] error:&err];
    if (!lib) { NSLog(@"%@",err); return 4; }
    unsigned errors=0;
    for (bool temporal:{false,true}) for (unsigned w:{1280u,1920u}) @autoreleasepool {
        errors+=!fx(d,temporal,w,w*9/16);
    }
    for (bool combined:{false,true}) for (bool store:{false,true}) for (unsigned i=0;i<3;i++) @autoreleasepool {
        errors+=!resolve(d,lib,i,store,combined);
    }
    errors+=!mapped(d,lib,false);
    errors+=!mapped(d,lib,true);
    printf("p8 total_errors=%u\n",errors);
    return errors!=0;
 }
}
