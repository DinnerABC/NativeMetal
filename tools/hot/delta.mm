#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <IOKit/IOKitLib.h>
#import <objc/runtime.h>
#include <dlfcn.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
@interface NSObject (DeltaDevice)
- (instancetype)initWithAcceleratorPort:(io_service_t)port;
- (void)_storeCachedSpecializedFunction:(id)fn forKey:(NSString *)key;
@end
#define REQUIRE(x) do { if (!(x)) { NSLog(@"failed %d %s %@", __LINE__, #x, err); return 2; } } while(0)
int main(int argc, char **argv) { @autoreleasepool {
    NSError *err=nil;
    id<MTLDevice> d=nil;
    if(argc==2){
        REQUIRE(!objc_lookUpClass("NativeAdrenoMetalDevice"));
        if(!dlopen(argv[1],RTLD_NOW|RTLD_LOCAL)){fprintf(stderr,"%s\n",dlerror());return 2;}
        Class c=objc_lookUpClass("NativeAdrenoMetalDevice");
        REQUIRE(c && !strcmp(class_getImageName(c),argv[1]));
        auto port=IOServiceGetMatchingService(kIOMainPortDefault,IOServiceMatching("NativeAdrenoGpuPublished"));
        REQUIRE(port);
        d=[[c alloc] initWithAcceleratorPort:port];
        IOObjectRelease(port);
    } else d=MTLCreateSystemDefaultDevice();
    REQUIRE(d && [d supportsFamily:MTLGPUFamilyMetal4]);
    auto q=[d newCommandQueue];
    auto lib=[d newLibraryWithURL:[NSURL fileURLWithPath:@"delta.metallib"] error:&err]; REQUIRE(lib);
    auto pd=[MTLRenderPipelineDescriptor new];
    pd.vertexFunction=[lib newFunctionWithName:@"vertexShader"];
    pd.fragmentFunction=[lib newFunctionWithName:@"biasProbe"];
    pd.colorAttachments[0].pixelFormat=MTLPixelFormatRGBA16Float;
    auto ps=[d newRenderPipelineStateWithDescriptor:pd error:&err]; REQUIRE(ps);
    auto tex=[&](int n, MTLPixelFormat fmt,bool mip) {
        auto td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:n height:n mipmapped:mip];
        td.storageMode=MTLStorageModePrivate; td.usage=MTLTextureUsageShaderRead|MTLTextureUsageRenderTarget;
        return [d newTextureWithDescriptor:td];
    };
    auto src=tex(16,MTLPixelFormatRGBA8Unorm,true), dst=tex(4,MTLPixelFormatRGBA16Float,false);
    auto buf=[d newBufferWithLength:1024 options:MTLResourceStorageModeShared];
    REQUIRE(src && dst && buf);
    auto pass=[MTLRenderPassDescriptor renderPassDescriptor];
    auto col=pass.colorAttachments[0];col.loadAction=MTLLoadActionClear;col.storeAction=MTLStoreActionStore;
    col.texture=src;
    auto init=[q commandBuffer];
    for(int i=0;i<5;i++){
        col.level=i; col.clearColor=MTLClearColorMake((32+40*i)/255.,0,0,1);
        [[init renderCommandEncoderWithDescriptor:pass] endEncoding];
    }
    [init commit];[init waitUntilCompleted]; REQUIRE(init.status==MTLCommandBufferStatusCompleted);
    col.texture=dst;col.level=0;col.clearColor=MTLClearColorMake(0,0,0,0);
    auto sd=[MTLSamplerDescriptor new];sd.mipFilter=MTLSamplerMipFilterLinear;
    sd.minFilter=sd.magFilter=MTLSamplerMinMagFilterLinear;
    float verts[]={-2,-2,0,0,6,-2,2,0,-2,6,0,2};uint32_t wh[]={4,4};
    auto vb=[d newBufferWithBytes:verts length:sizeof(verts) options:MTLResourceStorageModeShared];
    auto vp=[d newBufferWithBytes:wh length:sizeof(wh) options:MTLResourceStorageModeShared];
    for(int mode=0;mode<2;mode++) for(float bias:{-1.f,-.5f,0.f,.5f,1.f}) @autoreleasepool {
        sd.lodBias=bias;auto sm=[d newSamplerStateWithDescriptor:sd];REQUIRE(sm);
        auto cb=[q commandBuffer];auto e=[cb renderCommandEncoderWithDescriptor:pass];
        [e setRenderPipelineState:ps];[e setVertexBuffer:vb offset:0 atIndex:0];[e setVertexBuffer:vp offset:0 atIndex:1];
        [e setFragmentTexture:src atIndex:0];
        if(mode) [e setFragmentSamplerState:sm lodMinClamp:.5f lodMaxClamp:3.5f atIndex:0];
        else [e setFragmentSamplerState:sm atIndex:0];
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];[e endEncoding];
        auto b=[cb blitCommandEncoder];
        [b copyFromTexture:dst sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0)
          sourceSize:MTLSizeMake(4,4,1) toBuffer:buf destinationOffset:0 destinationBytesPerRow:256 destinationBytesPerImage:1024];
        [b endEncoding];[cb commit];[cb waitUntilCompleted];REQUIRE(cb.status==MTLCommandBufferStatusCompleted);
        float worst=0;
        for(int y=0;y<4;y++)for(int x=0;x<4;x++){
            float v=((__fp16*)buf.contents)[128*y+4*x];REQUIRE(std::isfinite(v));
            worst=std::max(worst,fabsf(v-(112+40*bias)/255.f));
        }
        printf("bias %d %.1f %.6f %.6f\n",mode,bias,(float)*(__fp16*)buf.contents,worst);
    }
    if(argc==1)return 0;
    sd.lodBias=.5f;auto sm=[d newSamplerStateWithDescriptor:sd];REQUIRE(sm);
    // Rotate order between passes to spread clock changes across all working sets.
    const int sizes[]={1,4,6,8,10};
    double ns[5][13];
    for(int r=-2;r<13;r++) @autoreleasepool {
        auto cb=[q commandBuffer];auto e=[cb renderCommandEncoderWithDescriptor:pass];REQUIRE(e);
        for(int j=0;j<5;j++){
            int k=(j+5+r)%5, count=sizes[k];
            auto start=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
            for(int i=0;i<1200;i++)
                [e setFragmentSamplerState:sm lodMinClamp:(i%count)*.25f lodMaxClamp:4 atIndex:0];
            if(r>=0)ns[k][r]=(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)-start)/1200.;
        }
        [e endEncoding];[cb commit];[cb waitUntilCompleted];REQUIRE(cb.status==MTLCommandBufferStatusCompleted);
    }
    for(int k=0;k<5;k++){
        std::sort(ns[k],ns[k]+13);printf("bind %d %.2f %.2f\n",sizes[k],ns[k][6],ns[k][12]);
    }
    // Isolated NativeMetal probe only. Fill a fresh cache with synthetic keys referencing
    // a real compiled stage. Never pass these keys to pipeline creation.
    pd.rasterSampleCount=4;
    REQUIRE([d newRenderPipelineStateWithDescriptor:pd error:&err]);
    Ivar iv=class_getInstanceVariable(object_getClass(lib),"_specializedFuncCache");
    REQUIRE(iv && [lib respondsToSelector:@selector(_storeCachedSpecializedFunction:forKey:)]);
    NSDictionary *before=object_getIvar(lib,iv);
    REQUIRE(before.count==2);
    id stage=before.allValues.firstObject;
    for(int i=0;i<511;i++)
        [(id)lib _storeCachedSpecializedFunction:stage forKey:[NSString stringWithFormat:@"probe/%d",i]];
    NSDictionary *after=object_getIvar(lib,iv);
    REQUIRE(after[@"probe/510"]==stage);
    int survived=0;
    for(int i=0;i<510;i++) survived+=after[[NSString stringWithFormat:@"probe/%d",i]]==stage;
    printf("overflow %lu %d\n",(unsigned long)after.count,survived);
    return 0;
}}
