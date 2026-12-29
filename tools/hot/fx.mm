#include "hot_device.h"
#include <string.h>
#import <MetalFX/MetalFX.h>

// Apple sample 22 formats. Check classic Metal and Metal 4 independently.
int main(int argc,char **argv) {
 @autoreleasepool {
    setbuf(stdout,nullptr);
    void *dl=nullptr;
    id<MTLDevice> d=create_device(argc>1?argv[1]:nullptr,&dl);
    if(!d) return 2;
    printf("device=%s\n",d.name.UTF8String);
#define CAP(K) printf(#K " classic=%d metal4=%d\n",[K supportsDevice:d],[K supportsMetal4FX:d])
    CAP(MTLFXSpatialScalerDescriptor);
    CAP(MTLFXTemporalScalerDescriptor);
    CAP(MTLFXTemporalDenoisedScalerDescriptor);
    CAP(MTLFXFrameInterpolatorDescriptor);
    auto s=[MTLFXSpatialScalerDescriptor new];
    auto t=[MTLFXTemporalScalerDescriptor new];
    s.inputWidth=t.inputWidth=640;
    s.inputHeight=t.inputHeight=360;
    s.outputWidth=t.outputWidth=1280;
    s.outputHeight=t.outputHeight=720;
    s.colorTextureFormat=t.colorTextureFormat=s.outputTextureFormat=t.outputTextureFormat=MTLPixelFormatBGRA8Unorm_sRGB;
    s.colorProcessingMode=MTLFXSpatialScalerColorProcessingModePerceptual;
    t.motionTextureFormat=MTLPixelFormatRG16Float;
    t.depthTextureFormat=MTLPixelFormatDepth32Float;
    id<MTLFXSpatialScaler> spatial=[MTLFXSpatialScalerDescriptor supportsDevice:d]?[s newSpatialScalerWithDevice:d]:nil;
    printf("spatial=%d\n",!!spatial);
    id<MTLFXTemporalScaler> temporal=[MTLFXTemporalScalerDescriptor supportsDevice:d]?[t newTemporalScalerWithDevice:d]:nil;
    printf("temporal=%d\n",!!temporal);
    const char *mode=argc>2?argv[2]:"spatial";
    const bool moving=!strcmp(mode,"motion");
    const bool useT=moving || !strcmp(mode,"temporal");
    const bool modern=!strcmp(mode,"spatial4");
    if (useT ? !temporal : (!modern && !spatial)) return 3;
    if(!modern && !useT && strcmp(mode,"spatial")) return 1;
    NSError *error=nil;
    id<MTL4FXSpatialScaler> spatial4=nil;
    if(modern){
        if(![MTLFXSpatialScalerDescriptor supportsMetal4FX:d]) return 8;
        auto compiler=[d newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&error];
        if(!compiler) return 9;
        spatial4=[s newSpatialScalerWithDevice:d compiler:compiler];
        if(!spatial4) return 10;
    }
    id<MTLFXSpatialScalerBase> base=spatial;
    if(modern) base=spatial4;
    auto tex=[&](MTLPixelFormat fmt,MTLTextureUsage usage,bool out=false){
        auto desc=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:out?1280:640 height:out?720:360 mipmapped:NO];
        desc.storageMode=MTLStorageModePrivate;
        desc.usage=usage;
        return [d newTextureWithDescriptor:desc];
    };
    auto color=tex(s.colorTextureFormat,useT?temporal.colorTextureUsage:base.colorTextureUsage);
    auto output=tex(s.outputTextureFormat,useT?temporal.outputTextureUsage:base.outputTextureUsage,true);
    id<MTLTexture> motion=nil,depth=nil;
    if(useT){
        motion=tex(t.motionTextureFormat,temporal.motionTextureUsage);
        depth=tex(t.depthTextureFormat,temporal.depthTextureUsage|MTLTextureUsageRenderTarget);
        temporal.motionVectorScaleX=640;
        temporal.motionVectorScaleY=360;
        temporal.depthReversed=NO;
        if(!motion || !depth) return 4;
    }
    auto q=[d newCommandQueue];
    auto upload=[d newBufferWithLength:640*360*8 options:MTLResourceStorageModeShared];
    auto readback=[d newBufferWithLength:1280*720*4 options:MTLResourceStorageModeShared];
    if(!color || !output || !q || !upload || !readback) return 5;
    memset(upload.contents,0,upload.length);
    for(int i=0;i<(useT?4:1);i++) @autoreleasepool {
        for(int y=0;y<360;y++) for(int x=0;x<640;x++){
            // Sample 22 uses prevUV - uv. Translate by four input pixels per frame.
            int shift=moving && i<3?4*i:0;
            unsigned v=(((x+640-shift)%640)/32+y/32)%2?192:64;
            if(moving){
                auto *mv=(_Float16*)(((uint8_t*)upload.contents)+640*360*4);
                mv[(y*640+x)*2]=shift?-4.f/640.f:0.f;
            }
            if(i==3) v=256-v;
            ((uint32_t*)upload.contents)[y*640+x]=0xff000000u|v*0x010101u;
        }
        auto cb=[q commandBuffer];
        auto b=[cb blitCommandEncoder];
        for(int n=0;n<1+useT;n++)
            [b copyFromBuffer:upload sourceOffset:n*640*360*4 sourceBytesPerRow:640*4 sourceBytesPerImage:640*360*4 sourceSize:MTLSizeMake(640,360,1) toTexture:n?motion:color destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0,0,0)];
        [b endEncoding];
        printf("frame=%d encode=%s\n",i,mode);
        if(useT){
            auto rp=[MTLRenderPassDescriptor renderPassDescriptor];
            rp.depthAttachment.texture=depth;
            rp.depthAttachment.clearDepth=0.5;
            rp.depthAttachment.loadAction=MTLLoadActionClear;
            rp.depthAttachment.storeAction=MTLStoreActionStore;
            [[cb renderCommandEncoderWithDescriptor:rp] endEncoding];
            temporal.reset=i==0 || i==3;
            temporal.depthTexture=depth;
            temporal.motionTexture=motion;
            temporal.colorTexture=color;
            temporal.outputTexture=output;
            [temporal encodeToCommandBuffer:cb];
        }else if(modern){
            [cb commit]; [cb waitUntilCompleted];
            if(cb.status!=MTLCommandBufferStatusCompleted) return 11;
            auto q4=[d newMTL4CommandQueue];
            auto alloc=[d newCommandAllocator];
            auto ev=[d newSharedEvent];
            auto rs=[d newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&error];
            id<MTL4CommandBuffer> cmd=[d newCommandBuffer];
            if(!rs || !q4 || !alloc || !ev || !cmd) return 12;
            [rs addAllocation:color];
            [rs addAllocation:output];
            [rs commit];
            [q4 addResidencySet:rs];
            [cmd beginCommandBufferWithAllocator:alloc];
            spatial4.colorTexture=color;
            spatial4.outputTexture=output;
            [spatial4 encodeToCommandBuffer:cmd];
            [cmd endCommandBuffer];
            [q4 commit:&cmd count:1];
            [q4 signalEvent:ev value:1];
            if(![ev waitUntilSignaledValue:1 timeoutMS:5000]) return 13;
            [q4 removeResidencySet:rs];
            cb=[q commandBuffer];
        }else{
            spatial.colorTexture=color;
            spatial.outputTexture=output;
            [spatial encodeToCommandBuffer:cb];
        }
        b=[cb blitCommandEncoder];
        [b copyFromTexture:output sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0) sourceSize:MTLSizeMake(1280,720,1) toBuffer:readback destinationOffset:0 destinationBytesPerRow:1280*4 destinationBytesPerImage:readback.length];
        [b endEncoding];
        [cb commit]; [cb waitUntilCompleted];
        if(cb.status!=MTLCommandBufferStatusCompleted){
            fprintf(stderr,"failed %s\n",cb.error.description.UTF8String);
            return 6;
        }
        char name[64];
        snprintf(name,sizeof(name),"%s-%d.bgra",mode,i);
        FILE *f=fopen(name,"wb");
        if(!f || fwrite(readback.contents,1,readback.length,f)!=readback.length || fclose(f)) return 7;
        auto p=(uint32_t*)readback.contents;
        printf("%s centers=%08x %08x\n",name,p[32*1280+32],p[32*1280+96]);
    }
    return 0;
 }
}
