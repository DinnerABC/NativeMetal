#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <IOKit/IOKitLib.h>
#import <objc/runtime.h>
#include <dlfcn.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <pthread/qos.h>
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
    auto tabd=[MTL4ArgumentTableDescriptor new];tabd.maxTextureBindCount=5;
    auto tab=[d newArgumentTableWithDescriptor:tabd error:&err];
    auto out=[d newBufferWithLength:8192 options:MTLResourceStorageModeShared];
    auto lib=[d newLibraryWithURL:[NSURL fileURLWithPath:@"delta.metallib"] error:&err];
    auto compiler=[d newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&err];
    REQUIRE(q&&cb&&a&&rs&&out&&tab&&lib&&compiler);
    auto fn=[&](NSString *name){auto f=[MTL4LibraryFunctionDescriptor new];f.library=lib;f.name=name;return f;};
    auto pd=[MTL4RenderPipelineDescriptor new];pd.vertexFunctionDescriptor=fn(@"surfaceVertex");
    pd.fragmentFunctionDescriptor=fn(@"surfaceFragment");
    auto tex=[&](MTLPixelFormat fmt, bool shared){
        auto td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:16 height:4 mipmapped:NO];
        td.storageMode=shared?MTLStorageModeShared:MTLStorageModePrivate;
        td.usage=shared?MTLTextureUsageShaderRead:(MTLTextureUsageRenderTarget|MTLTextureUsageShaderRead);
        return [d newTextureWithDescriptor:td];
    };
    auto cube=[MTLTextureDescriptor textureCubeDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm size:256 mipmapped:YES];
    cube.storageMode=MTLStorageModeShared;cube.usage=MTLTextureUsageShaderRead;
    id<MTLTexture> maps[]={tex(MTLPixelFormatRGBA8Unorm,true),tex(MTLPixelFormatRGBA8Unorm_sRGB,true),
        [d newTextureWithDescriptor:cube],tex(MTLPixelFormatRGBA8Unorm,true),tex(MTLPixelFormatDepth32Float,false)};
    for(int i=0;i<5;i++){REQUIRE(maps[i]);[rs addAllocation:maps[i]];[tab setTexture:maps[i].gpuResourceID atIndex:i];}
    auto rect=MTLRegionMake2D(0,0,16,4);
    uint8_t bytes[64][4];
    for(int idx:{0,1,3}){
        for(int k=0;k<64;k++){
            int j=k/16,i=k%16;
            bytes[k][0]=idx==0?128+j*8:idx==1?180:40+i*8;
            bytes[k][1]=idx==0?110+j*9:idx==1?96:2+j*3;
            bytes[k][2]=idx==0?245:56;bytes[k][3]=255;
        }
        [maps[idx] replaceRegion:rect mipmapLevel:0 withBytes:bytes bytesPerRow:64];
    }
    for(int face=0;face<6;face++)for(int m=0;m<9;m++){
        int size=256>>m;auto data=[NSMutableData dataWithLength:size*size*4];
        auto p=(uint8_t*)data.mutableBytes;
        for(int k=0;k<size*size;k++){p[4*k]=24+face*28;p[4*k+1]=24+m*20;p[4*k+2]=40;p[4*k+3]=128;}
        [maps[2] replaceRegion:MTLRegionMake2D(0,0,size,size) mipmapLevel:m slice:face
                  withBytes:p bytesPerRow:size*4 bytesPerImage:size*size*4];
    }
    auto pass=[MTL4RenderPassDescriptor new];id<MTLTexture> targets[4];
    for(int i=0;i<4;i++){
        pd.colorAttachments[i].pixelFormat=MTLPixelFormatRGBA16Float;
        targets[i]=tex(MTLPixelFormatRGBA16Float,false);REQUIRE(targets[i]);[rs addAllocation:targets[i]];
        auto att=pass.colorAttachments[i];att.texture=targets[i];att.loadAction=MTLLoadActionClear;att.storeAction=MTLStoreActionStore;
    }
    [rs addAllocation:out];[rs commit];[q addResidencySet:rs];
    auto ps=[compiler newRenderPipelineStateWithDescriptor:pd compilerTaskOptions:nil error:&err];REQUIRE(ps);
    auto ev=[d newSharedEvent];REQUIRE(ev);
    auto now=[](){return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);};
    auto finish=[&](int serial,int kind){
        [cb endCommandBuffer]; auto opt=[MTL4CommitOptions new];
        auto sem=dispatch_semaphore_create(0);
        __block uint64_t handler=0,begin=0,retired=0;__block NSError *failure=nil;
        [opt addFeedbackHandler:^(id<MTL4CommitFeedback> f){
            handler=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);begin=llround(f.GPUStartTime*1e9);retired=llround(f.GPUEndTime*1e9);failure=f.error;dispatch_semaphore_signal(sem);
        }];
        auto threadStart=clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID);
        auto start=now();[q commit:&cb count:1 options:opt];auto ret=now(); auto committed=clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID);
        [q signalEvent:ev value:serial];auto sig=now(); auto sent=clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID);
        if(dispatch_semaphore_wait(sem,dispatch_time(DISPATCH_TIME_NOW,5000000000LL))||failure){NSLog(@"%@",failure);return false;}
        auto wake=now();if(![ev waitUntilSignaledValue:serial timeoutMS:5000])return false;
        auto end=now();
        if(argc==2){
            if(!(begin>=start && retired>=begin && retired<=handler+1))return false;
            printf("driver %d %llu %llu %llu\n",kind,begin-start,retired-begin,handler>=retired?handler-retired:0);
        }
        printf("work %d %llu %llu\n",kind,committed-threadStart,sent-committed);
        printf("lat %d %llu %llu %llu %llu %llu %llu\n",kind,start,ret,sig,handler,wake,end);
        return true;
    };
    [cb beginCommandBufferWithAllocator:a];
    auto dp=[MTL4RenderPassDescriptor new];dp.depthAttachment.texture=maps[4];dp.depthAttachment.clearDepth=.5;
    dp.depthAttachment.loadAction=MTLLoadActionClear;dp.depthAttachment.storeAction=MTLStoreActionStore;
    auto de=[cb renderCommandEncoderWithDescriptor:dp];REQUIRE(de);[de endEncoding];
    auto e=[cb renderCommandEncoderWithDescriptor:pass];REQUIRE(e);
    [e barrierAfterQueueStages:MTLStageFragment beforeStages:MTLStageFragment visibilityOptions:MTL4VisibilityOptionDevice];
    [e setRenderPipelineState:ps];[e setArgumentTable:tab atStages:MTLRenderStageFragment];
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];[e endEncoding];
    auto b=[cb computeCommandEncoder];REQUIRE(b);
    [b barrierAfterQueueStages:MTLStageFragment beforeStages:MTLStageBlit visibilityOptions:MTL4VisibilityOptionDevice];
    for(int i=0;i<4;i++) [b copyFromTexture:targets[i] sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0)
        sourceSize:MTLSizeMake(16,4,1) toBuffer:out destinationOffset:i*1024 destinationBytesPerRow:256 destinationBytesPerImage:1024];
    [b endEncoding];REQUIRE(finish(1,2));
    for(int i=0;i<4;i++)for(int j=0;j<4;j++){
        printf("pbr %d %d",i,j);
        auto p=(__fp16*)((char*)out.contents+1024*i+256*j);
        for(int k=0;k<64;k++)printf(" %.8g",(float)p[k]);
        printf("\n");
    }
    if(getenv("NM_PBR_RENDER_ONLY")) return 0;
    auto control=dispatch_queue_create("nm.pbr.control",dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL,QOS_CLASS_USER_INTERACTIVE,0));
    // Change only the probe caller, never the driver, system or game policy.
    auto initial=qos_class_self();
    for(int k=0;k<32;k++)@autoreleasepool{
        if(k%8==0){
            auto requested=(k==8||k==16)?QOS_CLASS_USER_INTERACTIVE:initial;
            int rc=pthread_set_qos_class_self_np(requested,0);
            printf("qos %d %u %u %d\n",k,(unsigned)requested,(unsigned)qos_class_self(),rc);
        }
        auto sem=dispatch_semaphore_create(0);__block uint64_t enter=0;
        auto start=now();dispatch_async(control,^{enter=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);dispatch_semaphore_signal(sem);});
        REQUIRE(!dispatch_semaphore_wait(sem,dispatch_time(DISPATCH_TIME_NOW,5000000000LL)));
        printf("cpu %llu %llu\n",enter-start,now()-enter);
        [a reset];[cb beginCommandBufferWithAllocator:a];
        int kind=(k^(k>>1))&1;
        if(kind){auto ce=[cb computeCommandEncoder];REQUIRE(ce);[ce fillBuffer:out range:NSMakeRange(0,256) value:k+1];[ce endEncoding];}
        [q waitForEvent:ev value:k+1];REQUIRE(finish(k+2,kind));
        if(kind)for(int n=0;n<256;n++)REQUIRE(((uint8_t*)out.contents)[n]==k+1);
    }
    return 0;
}}
