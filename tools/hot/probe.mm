#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <IOKit/IOKitLib.h>
#import <objc/runtime.h>
#include <dlfcn.h>
#include <mach-o/dyld.h>
#include <cstdio>
#include "ShaderTypes.h"
#include "sun/AAPLShaderTypes.h"
#include <cmath>
#include <algorithm>
#import <IOSurface/IOSurface.h>
@interface ProbeDrawable : NSObject<MTLDrawable>
@property(nonatomic,strong) id<MTLTexture> texture;
@property(nonatomic) int presents;
@end
@implementation ProbeDrawable
- (void)present { self.presents++; }
- (void)presentAtTime:(CFTimeInterval)t { [self present]; }
- (void)presentAfterMinimumDuration:(CFTimeInterval)t { [self present]; }
- (void)addPresentedHandler:(MTLDrawablePresentedHandler)h { }
- (CFTimeInterval)presentedTime { return 0; }
- (NSUInteger)drawableID { return 1; }
@end
// One outstanding request per slot. The original ProbeDrawable remains the
// opaque baseline. A deferred presenter publishes only after both inputs arrive.
@interface DeferredProbeDrawable : ProbeDrawable {
@public
    dispatch_group_t ready;
    dispatch_semaphore_t published;
    dispatch_queue_t presenter;
    NSError *failure;
    int tickets;
}
@end
@implementation DeferredProbeDrawable
- (void (^)(NSError *))nmv2BeginPresentationDependency {
    ++tickets;
    dispatch_group_enter(ready);
    return ^(NSError *error) {
        self->failure = error;
        dispatch_group_leave(self->ready);
    };
}
- (void)present {
    dispatch_group_notify(ready, presenter, ^{
        if (!self->failure) [super present];
        dispatch_semaphore_signal(self->published);
    });
}
@end
#include <cstring>
@interface NSObject (HotPlugin)
- (instancetype)initWithAcceleratorPort:(io_service_t)port;
@end
#define CHECK(x) do {if(!(x)){fprintf(stderr,"FAIL line %d %s %s\n",__LINE__,#x,err.description.UTF8String?:"");return 1;}}while(0)
int main(int argc,char**argv){@autoreleasepool{
 NSError *err=nil;
 setbuf(stdout,nullptr);
 int faults=0;bool mac=argc==2&&!strcmp(argv[1],"mac");bool hot=argc==2&&!mac;
 id<MTLDevice>d=nil;
 if(hot){
  CHECK(!objc_lookUpClass("NativeAdrenoMetalDevice"));
  auto h=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);
  if(!h){fprintf(stderr,"dlopen: %s\n",dlerror());return 3;}
  Class c=objc_lookUpClass("NativeAdrenoMetalDevice");
  CHECK(c && !strcmp(class_getImageName(c),argv[1]));
  auto port=IOServiceGetMatchingService(kIOMainPortDefault,IOServiceMatching("NativeAdrenoGpuPublished"));
  CHECK(port);
  d=[[c alloc] initWithAcceleratorPort:port];
  IOObjectRelease(port);
 }else d=MTLCreateSystemDefaultDevice();
 CHECK(d && [d supportsFamily:MTLGPUFamilyMetal4]);
 printf("device=%s\n",d.name.UTF8String);
 if(!mac){
 auto s=[d newPipelineDataSetSerializerWithDescriptor:[MTL4PipelineDataSetSerializerDescriptor new]];
 CHECK(s);
 BOOL ok=[s serializeAsArchiveAndFlushToURL:[NSURL fileURLWithPath:@"probe.mtl4a"] error:&err];
 printf("archive=%d error=%ld %s\n",ok,(long)err.code,err.localizedDescription.UTF8String?:"");
 CHECK(hot?(!ok && err.code==NSFeatureUnsupportedError):(ok && !err));
 }
 err=nil;
 auto lib=[d newLibraryWithURL:[NSURL fileURLWithPath:@"probe.metallib"] error:&err]; CHECK(lib);
 auto cd=[MTL4CompilerDescriptor new];
 bool replay=hot&&getenv("NM_REPLAY");
 NSURL *url=[NSURL fileURLWithPath:@"roundtrip.mtl4a"];
 id<MTL4Archive> archive=nil;
 if(replay){
  archive=[d newArchiveWithURL:url error:&err];CHECK(archive);
 }else if(hot){
  auto config=[MTL4PipelineDataSetSerializerDescriptor new];
  config.configuration=MTL4PipelineDataSetSerializerConfigurationCaptureBinaries;
  cd.pipelineDataSetSerializer=[d newPipelineDataSetSerializerWithDescriptor:config];
  CHECK(cd.pipelineDataSetSerializer);
 }
 MTL4CompilerTaskOptions *lookup=nil;
 if(replay && getenv("NM_TASK_LOOKUP")){
  lookup=[MTL4CompilerTaskOptions new];lookup.lookupArchives=@[archive,archive];
 }
 auto compiler=[d newCompilerWithDescriptor:cd error:&err]; CHECK(compiler);
 auto fn=[MTL4LibraryFunctionDescriptor new];fn.library=lib;fn.name=@"hotProbe";
 auto pd=[MTL4ComputePipelineDescriptor new];pd.computeFunctionDescriptor=fn;
 auto pso=replay&&!lookup?[archive newComputePipelineStateWithDescriptor:pd error:&err]:[compiler newComputePipelineStateWithDescriptor:pd compilerTaskOptions:lookup error:&err];CHECK(pso);
 auto q=[d newMTL4CommandQueue];auto cb=[d newCommandBuffer];auto a=[d newCommandAllocator];
 auto buf=[d newBufferWithLength:4096 options:MTLResourceStorageModeShared];
 auto td=[MTL4ArgumentTableDescriptor new];td.maxBufferBindCount=1;
 auto table=[d newArgumentTableWithDescriptor:td error:&err];CHECK(table&&q&&cb&&a&&buf);
 auto rs=[d newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&err];CHECK(rs);
 [rs addAllocation:buf];[rs commit];[q addResidencySet:rs];
 [table setAddress:buf.gpuAddress atIndex:0];
 for(unsigned j=0;j<8;j++){
  auto data=(unsigned*)buf.contents;
  for(unsigned i=0;i<1024;i++)data[i]=i+j;
  [a reset];[cb beginCommandBufferWithAllocator:a];
  auto e=[cb computeCommandEncoder];CHECK(e);
  [e setComputePipelineState:pso];[e setArgumentTable:table];
  [e dispatchThreadgroups:MTLSizeMake(16,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
  [e endEncoding];[cb endCommandBuffer];
  auto sem=dispatch_semaphore_create(0);auto opts=[MTL4CommitOptions new];
  __block NSError *failure=nil;
  [opts addFeedbackHandler:^(id<MTL4CommitFeedback> f){failure=f.error;dispatch_semaphore_signal(sem);}];
  [q commit:&cb count:1 options:opts];
  CHECK(dispatch_semaphore_wait(sem,dispatch_time(DISPATCH_TIME_NOW,3000000000LL))==0);
  err=failure;CHECK(!err);
  for(unsigned i=0;i<1024;i++)CHECK(data[i]==((i+j)*17u+i+1u));
 }
#include "apple.inc"
 if(hot && !replay){
  auto ser=cd.pipelineDataSetSerializer;
  CHECK(![ser serializeAsArchiveAndFlushToURL:[NSURL fileURLWithPath:@"nonexistent/test"] error:&err]);
  err=nil;
  CHECK([ser serializeAsArchiveAndFlushToURL:url error:&err]);
  NSMutableData *bytes=[NSMutableData dataWithContentsOfURL:url];CHECK(bytes.length>128);
  printf("PASS saved archive bytes=%lu\n",(unsigned long)bytes.length);
  ((uint8_t*)bytes.mutableBytes)[50]^=1;
  NSURL *bad=[NSURL fileURLWithPath:@"bad.mtl4a"];
  CHECK([bytes writeToURL:bad atomically:YES]);
  CHECK(![d newArchiveWithURL:bad error:&err] && err);err=nil;
  CHECK(![ser serializeAsArchiveAndFlushToURL:url error:&err]);err=nil;
 }else if(replay){
  rp.colorAttachments[0].pixelFormat=MTLPixelFormatRGBA16Float;
  CHECK(![archive newRenderPipelineStateWithDescriptor:rp error:&err] && err);err=nil;
  puts("PASS archive cross-process compute + render, format miss");
 }
#include "stages.inc"
#include "gb.inc"
#include "stress.inc"
#include "handoff.inc"
 if(hot){
  // A deliberately unrecorded first entry must not be hidden by a valid last one.
  [a reset]; [cb beginCommandBufferWithAllocator:a]; [cb endCommandBuffer];
  const id<MTL4CommandBuffer> batch[] = {[d newCommandBuffer],cb};
  auto done=dispatch_semaphore_create(0); auto op=[MTL4CommitOptions new];
  __block NSError *fault=nil;
  [op addFeedbackHandler:^(id<MTL4CommitFeedback> f){fault=f.error;dispatch_semaphore_signal(done);}];
  [q commit:batch count:2 options:op];
  CHECK(dispatch_semaphore_wait(done,dispatch_time(DISPATCH_TIME_NOW,3000000000LL))==0);
  CHECK([fault.domain isEqual:MTL4CommandQueueErrorDomain] && fault.code==MTL4CommandQueueErrorInternal);
  printf("PASS rejected batch feedback: %s\n",fault.localizedDescription.UTF8String);
 }
 if(hot && !replay && getenv("NM_GAME_PSO")){
  for(NSString *name in @[@"large.metallib",@"small1.metallib",@"small2.metallib"]){
   @autoreleasepool {
    uint64_t start=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    auto game=makePSO(name,@"main0");
    printf("game compile only %s ok=%d time_ms=%.2f\n",name.UTF8String,game!=nil,
        (clock_gettime_nsec_np(CLOCK_UPTIME_RAW)-start)*1e-6);
    if(!game)faults++;
   }
  }
 }
 int n=0;
 for(unsigned i=0;i<_dyld_image_count();i++){
  const char *p=_dyld_get_image_name(i);
  if(strstr(p,"/NativeAdrenoMetal.bundle/Contents/MacOS/NativeAdrenoMetal")){
   printf("driver=%s\n",p);n++;CHECK(!hot||!strcmp(p,argv[1]));
  }
 }
 CHECK(n==(mac?0:1));puts("PASS Metal4 compute 8192/8192");
 return faults?5:0;
}}
