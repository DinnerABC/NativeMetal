// Apple's 42 full-screen rate decoder and a physical attachment draw.
// Run without an argument on the Mac. Pass a hot plugin on the device.
#define main oldmain
#include "ml_order.mm"
#undef main
#ifdef COMPARE_RATE
#include "../../objc/NativeAdrenoMetalV2/RateAndDraw.inc"
#endif
int main(int argc,char **argv) { @autoreleasepool {
    void *dl=nullptr;
    auto d=create_device(argc>1?argv[1]:nullptr,&dl);
    if(!d) return 1;
    auto queue=[d newCommandQueue];
    NSError *err=nil;
    auto lib=[d newLibraryWithURL:[NSURL fileURLWithPath:@"libs/42-9.metallib"] error:&err];
    auto pd=[MTLRenderPipelineDescriptor new];
    pd.vertexFunction=[lib newFunctionWithName:@"rrVertexSimpleShader"];
    pd.fragmentFunction=[lib newFunctionWithName:@"rrFragmentSimpleShader"];
    pd.colorAttachments[0].pixelFormat=MTLPixelFormatRGBA8Unorm;
    auto pipeline=[d newRenderPipelineStateWithDescriptor:pd error:&err];
    if(!pipeline){NSLog(@"%@",err);return 2;}
    for(int width:{512,768,1024,1920}) @autoreleasepool {
        float quality[]={.3,.6,1,.6,.3};
        auto layer=[[MTLRasterizationRateLayerDescriptor alloc] initWithSampleCount:MTLSizeMake(5,5,1)
            horizontal:quality vertical:quality];
        auto desc=[MTLRasterizationRateMapDescriptor rasterizationRateMapDescriptorWithScreenSize:
            MTLSizeMake(width,width,1) layer:layer];
        auto map=[d newRasterizationRateMapWithDescriptor:desc];
        if(!map)return 3;
        auto size=[map physicalSizeForLayer:0];
        float maxRound=0,maxDelta=0;
#ifdef COMPARE_RATE
        auto other=[[NMRateMap alloc] initWithDevice:d descriptor:desc];
        if(!other)return 4;
        printf("grid %d native=%lu plugin=%lu ",width,size.width,[other physicalSizeForLayer:0].width);
#endif
        for(int i=0;i<width;i++) {
            MTLCoordinate2D pt={i+.5f,width-i-.5f};
            auto coord=[map mapScreenToPhysicalCoordinates:pt forLayer:0];
            auto back=[map mapPhysicalToScreenCoordinates:coord forLayer:0];
            maxRound=fmaxf(maxRound,fmaxf(fabsf(back.x-pt.x),fabsf(back.y-pt.y)));
#ifdef COMPARE_RATE
            auto q=[other mapScreenToPhysicalCoordinates:pt forLayer:0];
            maxDelta=fmaxf(maxDelta,fmaxf(fabsf(coord.x-q.x),fabsf(coord.y-q.y)));
#endif
        }
        printf("extent=%d physical=%lu roundtrip=%g delta=%g\n",width,size.width,maxRound,maxDelta);
        if(maxRound>0.1f||size.width!=size.height)return 5;
        if(width!=512)continue;
        auto params=[d newBufferWithLength:map.parameterBufferSizeAndAlign.size options:0];
        [map copyParameterDataToBuffer:params offset:0];
        auto frame=[d newBufferWithLength:2288 options:0];
        if(!params||!frame)return 6;
        float *sz=(float *)frame.contents+2112/4;
        sz[0]=sz[1]=width;
        float id4[16]={1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1};
        float red[]={1,0,0,1};
        auto texture=[&](MTLPixelFormat fmt,NSUInteger side,MTLTextureUsage usage){
            auto td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:side height:side mipmapped:NO];
            td.storageMode=MTLStorageModeShared;td.usage=usage;
            return [d newTextureWithDescriptor:td];
        };
        auto depth=texture(MTLPixelFormatR32Float,size.width,MTLTextureUsageShaderRead);
        if(!depth)return 7;
        for(int attach=0;attach<=1;attach++) @autoreleasepool {
            NSUInteger side=attach?size.width:width;
            NSUInteger cut=size.width/3;
            std::vector<float> z(size.width*size.height);
            for(size_t i=0;i<z.size();i++) z[i]=!attach && i%size.width>=cut ? 1.f : 0.f;
            [depth replaceRegion:MTLRegionMake2D(0,0,size.width,size.height) mipmapLevel:0 withBytes:z.data() bytesPerRow:4*size.width];
            auto tex=texture(MTLPixelFormatRGBA8Unorm,side,MTLTextureUsageRenderTarget);
            if(!tex)return 8;
            auto rp=[MTLRenderPassDescriptor renderPassDescriptor];
            rp.colorAttachments[0].texture=tex;
            rp.colorAttachments[0].loadAction=MTLLoadActionClear;
            rp.colorAttachments[0].storeAction=MTLStoreActionStore;
            rp.colorAttachments[0].clearColor=MTLClearColorMake(0,0,0,1);
            if(attach)rp.rasterizationRateMap=map;
            auto cb=[queue commandBuffer];auto re=[cb renderCommandEncoderWithDescriptor:rp];
            if(!re)return 9;
            [re setRenderPipelineState:pipeline];
            float edge=attach?-.25f:1.f;
            float pos[][4]={{-1,-1,.5,1},{edge,-1,.5,1},{-1,1,.5,1},{edge,1,.5,1}};
            [re setVertexBuffer:frame offset:0 atIndex:0];
            [re setVertexBytes:id4 length:sizeof(id4) atIndex:1];
            [re setVertexBytes:pos length:sizeof(pos) atIndex:3];
            [re setFragmentBuffer:params offset:0 atIndex:2];
            [re setFragmentBytes:red length:sizeof(red) atIndex:3];
            [re setFragmentTexture:depth atIndex:0];
            [re drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
            [re endEncoding];[cb commit];[cb waitUntilCompleted];
            if(cb.status!=MTLCommandBufferStatusCompleted){NSLog(@"%@",cb.error);return 10;}
            std::vector<uint32_t> pixels(side*side);
            [tex getBytes:pixels.data() bytesPerRow:side*4 fromRegion:MTLRegionMake2D(0,0,side,side) mipmapLevel:0];
            float boundary=attach?[map mapScreenToPhysicalCoordinates:MTLCoordinate2D{192,0} forLayer:0].x:
                                  [map mapPhysicalToScreenCoordinates:MTLCoordinate2D{(float)cut,0} forLayer:0].x;
            unsigned colored=0,bad=0;
            for(size_t i=0;i<pixels.size();i++){
                float x=(float)(i%side)+.5f;
                colored+=pixels[i]==0xff0000ff;
                if(fabsf(x-boundary)>.01f && pixels[i]!=(x<boundary?0xff0000ff:0xff000000))bad++;
            }
            printf("attachment=%d side=%lu edge=%.5f red=%u bad=%u\n",attach,side,boundary,colored,bad);
            if(!colored||colored==pixels.size()||bad)return 11;
        }
    }
    return 0;
}}
