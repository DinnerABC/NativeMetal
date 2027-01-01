#include "hot_device.h"
#include <initializer_list>
#import <MetalFX/MetalFX.h>

// Edge at x=8.5. Moving all four sample X offsets across the edge must flip the resolved pixel.
int main(int argc,char **argv) { @autoreleasepool {
    auto d=create_device(argc>1?argv[1]:nullptr,nullptr);
    if (!d) return 1;
    printf("MetalFX4 temporal=%d denoise=%d interpolate=%d\n",
        [MTLFXTemporalScalerDescriptor supportsMetal4FX:d],
        [MTLFXTemporalDenoisedScalerDescriptor supportsMetal4FX:d],
        [MTLFXFrameInterpolatorDescriptor supportsMetal4FX:d]);
    NSError *err=nil;
    auto lib=[d newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal; vertex float4 v(uint i [[vertex_id]]) {float2 a[3]={float2(-2,-2),float2(0.0625,-2),float2(0.0625,2)};return float4(a[i],0,1);} fragment float4 f(){return float4(1);}" options:nil error:&err];
    MTLRenderPipelineDescriptor *p=[MTLRenderPipelineDescriptor new];
    p.vertexFunction=[lib newFunctionWithName:@"v"];p.fragmentFunction=[lib newFunctionWithName:@"f"];
    p.rasterSampleCount=4;p.colorAttachments[0].pixelFormat=MTLPixelFormatRGBA8Unorm;
    auto ps=[d newRenderPipelineStateWithDescriptor:p error:&err];
    if (!ps) {NSLog(@"%@",err);return 2;}
    auto q=[d newCommandQueue];
    auto t=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:16 height:16 mipmapped:NO];
    t.usage=MTLTextureUsageRenderTarget;t.storageMode=MTLStorageModeShared;
    auto out=[d newTextureWithDescriptor:t];
    t.textureType=MTLTextureType2DMultisample;t.storageMode=MTLStorageModePrivate;t.sampleCount=4;
    auto ms=[d newTextureWithDescriptor:t];
    if (!ms||!out||!q) return 3;
    int bad=0;
    for(int side : {0,1,2}) {
        auto pass=[MTLRenderPassDescriptor renderPassDescriptor];auto att=pass.colorAttachments[0];
        att.texture=ms;att.resolveTexture=out;att.loadAction=MTLLoadActionClear;att.storeAction=MTLStoreActionMultisampleResolve;
        MTLSamplePosition pts[4];
        for(int k=0;k<4;k++) pts[k]={side*.5f+.25f,k*.25f+.125f};
        if(side!=2)[pass setSamplePositions:pts count:4];
        auto cb=[q commandBuffer];auto e=[cb renderCommandEncoderWithDescriptor:pass];
        [e setRenderPipelineState:ps];[e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];[e endEncoding];
        [cb commit];[cb waitUntilCompleted];if(cb.status!=MTLCommandBufferStatusCompleted)return 4;
        unsigned char pixels[1024]={};
        [out getBytes:pixels bytesPerRow:64 fromRegion:MTLRegionMake2D(0,0,16,16) mipmapLevel:0];
        int red=pixels[4*(8*16+8)];
        printf("pattern=%d edge=%d\n",side,red);
        bad+=abs(red-(side==0?255:side==1?0:128))>1;
    }
    return bad?5:0;
}}
