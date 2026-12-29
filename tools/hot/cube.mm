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
    setbuf(stdout,nullptr);
    auto q=[d newMTL4CommandQueue]; auto cb=[d newCommandBuffer]; auto a=[d newCommandAllocator];
    auto rs=[d newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&err];
    auto td=[MTL4ArgumentTableDescriptor new];td.maxBufferBindCount=4;td.maxTextureBindCount=4;td.maxSamplerStateBindCount=2;
    auto tab=[d newArgumentTableWithDescriptor:td error:&err];
    auto cfg=[d newBufferWithLength:8192 options:MTLResourceStorageModeShared];
    auto out=[d newBufferWithLength:32768 options:MTLResourceStorageModeShared];
    auto lib=[d newLibraryWithURL:[NSURL fileURLWithPath:@"delta.metallib"] error:&err];
    auto compiler=[d newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&err];
    REQUIRE(q&&cb&&a&&rs&&cfg&&out&&tab&&lib&&compiler);
    auto fn=[&](NSString *name){auto f=[MTL4LibraryFunctionDescriptor new];f.library=lib;f.name=name;return f;};
    auto pd=[MTL4RenderPipelineDescriptor new];pd.inputPrimitiveTopology=MTLPrimitiveTopologyClassTriangle;pd.vertexFunctionDescriptor=fn(@"cubeVertex");
    pd.colorAttachments[0].pixelFormat=MTLPixelFormatRGBA16Float;
    pd.fragmentFunctionDescriptor=fn(@"cubeImplicit");
    auto ps=[compiler newRenderPipelineStateWithDescriptor:pd compilerTaskOptions:nil error:&err];REQUIRE(ps);
    pd.fragmentFunctionDescriptor=fn(@"fragmentChromeLighting");
    auto chrome=[compiler newRenderPipelineStateWithDescriptor:pd compilerTaskOptions:nil error:&err];REQUIRE(chrome);
    auto tex=[MTLTextureDescriptor textureCubeDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm size:16 mipmapped:YES];
    tex.storageMode=MTLStorageModePrivate;tex.usage=MTLTextureUsageRenderTarget|MTLTextureUsageShaderRead;
    id<MTLTexture> cubes[]={[d newTextureWithDescriptor:tex],[d newTextureWithDescriptor:tex]};
    auto rt=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:4 height:4 mipmapped:NO];
    rt.storageMode=MTLStorageModePrivate;rt.usage=MTLTextureUsageRenderTarget;
    auto dst=[d newTextureWithDescriptor:rt];REQUIRE(cubes[0]&&cubes[1]&&dst);
    auto sd=[MTLSamplerDescriptor new];sd.mipFilter=MTLSamplerMipFilterLinear;
    sd.minFilter=sd.magFilter=MTLSamplerMinMagFilterLinear;
    auto s0=[d newSamplerStateWithDescriptor:sd];sd.lodBias=1;auto s1=[d newSamplerStateWithDescriptor:sd];
    REQUIRE(s0&&s1);
    MTLResourceID ids[]={cubes[0].gpuResourceID,cubes[1].gpuResourceID}, sm[]={s0.gpuResourceID,s1.gpuResourceID};
    for(id<MTLAllocation> x in @[cfg,out,dst,cubes[0],cubes[1]]) [rs addAllocation:x];
    [rs commit];[q addResidencySet:rs];
    auto ev=[d newSharedEvent]; REQUIRE(ev);
    double feedbackUs=0,eventUs=0;
    auto finish=[&](int serial){
        [cb endCommandBuffer];auto opts=[MTL4CommitOptions new];
        auto done=dispatch_semaphore_create(0); __block NSError *failure=nil;
        [opts addFeedbackHandler:^(id<MTL4CommitFeedback> f){failure=f.error;dispatch_semaphore_signal(done);}];
        auto start=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        [q commit:&cb count:1 options:opts];
        [q signalEvent:ev value:serial];
        if(dispatch_semaphore_wait(done,dispatch_time(DISPATCH_TIME_NOW,5000000000LL)) || failure){
            NSLog(@"feedback %@",failure);return false;}
        auto feedback=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        feedbackUs=(feedback-start)/1000.;
        bool success=[ev waitUntilSignaledValue:serial timeoutMS:5000];
        eventUs=(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)-feedback)/1000.;
        return success;
    };
    [cb beginCommandBufferWithAllocator:a];
    for(int t=0;t<2;t++)for(int face=0;face<6;face++)for(int m=0;m<5;m++){
        auto p=[MTL4RenderPassDescriptor new];auto att=p.colorAttachments[0];
        att.texture=cubes[t];att.slice=face;att.level=m;
        att.clearColor=MTLClearColorMake((24+face*32)/255.,(32+m*40)/255.,(48+t*128)/255.,1);
        att.loadAction=MTLLoadActionClear;att.storeAction=MTLStoreActionStore;
        auto e=[cb renderCommandEncoderWithDescriptor:p];REQUIRE(e);[e endEncoding];
    }
    REQUIRE(finish(1));
    for(int r=0;r<9;r++){
        auto start=clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID);
        for(int j=0;j<2048;j++){
            int t=j&1;
            [tab setTexture:ids[t] atIndex:2];[tab setTexture:ids[t] atIndex:3];
            [tab setSamplerState:sm[t] atIndex:0];[tab setSamplerState:sm[t] atIndex:1];
        }
        printf("table %.2f\n",(clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID)-start)/8192.);
    }
    [a reset];[cb beginCommandBufferWithAllocator:a];
    for(int k=0;k<25;k++){
        int face=k%6, mode=k/6,t=k%2;
        auto params=(float*)((char*)cfg.contents+k*256);
        memset(params,0,256);params[face/2]=face%2?-1.f:1.f;
        params[3]=(mode==0?.25f:mode==1?.5f:1.f);
        if(k==24){params[0]=0;params[2]=1;}
        [tab setAddress:cfg.gpuAddress+k*256 atIndex:3];
        [tab setTexture:ids[t] atIndex:2];[tab setTexture:ids[t] atIndex:3];
        [tab setSamplerState:sm[mode==3] atIndex:0];[tab setSamplerState:sm[mode==3] atIndex:1];
        auto p=[MTL4RenderPassDescriptor new];auto att=p.colorAttachments[0];att.texture=dst;
        att.loadAction=MTLLoadActionClear;att.storeAction=MTLStoreActionStore;
        auto e=[cb renderCommandEncoderWithDescriptor:p];REQUIRE(e);
        if(k) [e barrierAfterQueueStages:MTLStageBlit beforeStages:MTLStageFragment visibilityOptions:MTL4VisibilityOptionDevice];
        [e setRenderPipelineState:k==24?chrome:ps];[e setArgumentTable:tab atStages:MTLRenderStageFragment];
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];[e endEncoding];
        auto b=[cb computeCommandEncoder];REQUIRE(b);
        [b barrierAfterQueueStages:MTLStageFragment beforeStages:MTLStageBlit visibilityOptions:MTL4VisibilityOptionDevice];
        [b copyFromTexture:dst sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0) sourceSize:MTLSizeMake(4,4,1)
          toBuffer:out destinationOffset:k*1024 destinationBytesPerRow:256 destinationBytesPerImage:1024];
        [b endEncoding];
    }
    for(int i=0;i<32;i++) [q waitForEvent:ev value:1];
    REQUIRE(finish(2));
    for(int k=0;k<25;k++){
        auto v=(__fp16*)((char*)out.contents+k*1024);
        printf("cube %d",k);
        for(int y=0;y<4;y++)for(int x=0;x<4;x++)for(int c=0;c<4;c++){
            float val=v[128*y+4*x+c];REQUIRE(std::isfinite(val));
            printf(" %.6f",val);
        }
        printf("\n");
    }
    for(int j=0;j<16;j++){
        int count=(j%4==0||j%4==3)?1:64;
        [a reset];[cb beginCommandBufferWithAllocator:a];
        auto start=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        auto cpu=clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID);
        for(int i=0;i<count;i++) [q waitForEvent:ev value:j+2];
        double ns=(clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID)-cpu)/count;
        REQUIRE(finish(j+3));
        double total=(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)-start)/1000.;
        printf("phase %d %.2f %.2f %.2f\n",count,feedbackUs,eventUs,total);
        if(count==64) printf("wait %.2f\nsync %.2f\n",ns,total);
    }
    // A duplicate must not consume a later, distinct dependency.
    auto gate=[d newSharedEvent], done=[d newSharedEvent]; REQUIRE(gate&&done);
    auto producer=[d newMTL4CommandQueue];REQUIRE(producer);
    [q waitForEvent:gate value:1];[q waitForEvent:gate value:1];[q waitForEvent:gate value:2];
    [q signalEvent:done value:1];
    [producer signalEvent:gate value:1];
    REQUIRE([gate waitUntilSignaledValue:1 timeoutMS:5000]);
    bool early=[done waitUntilSignaledValue:1 timeoutMS:20];
    [producer signalEvent:gate value:2];
    REQUIRE([done waitUntilSignaledValue:1 timeoutMS:5000] && !early);
    return 0;
}}
