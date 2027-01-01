// SPDX-License-Identifier: BSD-2-Clause-Patent
#include "hot_device.h"
#define CHECK(expr) do { if (!(expr)) { NSLog(@"Apple add failure %d %@",__LINE__,err); return 1; } } while (0)
int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc!=2) return 2;
    NSError *err=nil;
    auto d=create_device(argv[1],nullptr);
    auto lib=[d newLibraryWithURL:[NSURL fileURLWithPath:@"apple-add.metallib"] error:&err];
    auto compiler=[d newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&err];
    auto desc=[MTL4ComputePipelineDescriptor new];
    auto fn=[MTL4LibraryFunctionDescriptor new];
    fn.library=lib; fn.name=@"add_arrays";
    desc.computeFunctionDescriptor=fn;
    desc.options=[MTL4PipelineOptions new];
    desc.options.shaderReflection=MTL4ShaderReflectionBindingInfo|MTL4ShaderReflectionBufferTypeInfo;
    auto pso=[compiler newComputePipelineStateWithDescriptor:desc compilerTaskOptions:nil error:&err];
    CHECK(pso);
    unsigned mask=0;
    for (id<MTLBinding> item in pso.reflection.bindings) {
        if (item.type!=MTLBindingTypeBuffer) continue;
        id<MTLBufferBinding> b=(id<MTLBufferBinding>)item;
        printf("binding=%lu type=%lu element=%lu alignment=%lu\n",b.index,b.bufferDataType,b.bufferPointerType.elementType,b.bufferAlignment);
        CHECK(b.index<3 && b.bufferAlignment>=4 &&
              (b.bufferDataType==MTLDataTypeFloat || b.bufferPointerType.elementType==MTLDataTypeFloat));
        mask|=1u<<b.index;
    }
    CHECK(mask==7);
    constexpr unsigned n=65536;
    auto q=[d newMTL4CommandQueue];
    auto cb=[d newCommandBuffer];
    auto ad=[MTL4ArgumentTableDescriptor new]; ad.maxBufferBindCount=3;
    auto table=[d newArgumentTableWithDescriptor:ad error:&err];
    auto rs=[d newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&err];
    CHECK(q && cb && table && rs);
    float *v[3];
    for (unsigned k=0;k<3;k++) {
        auto buf=[d newBufferWithLength:n*sizeof(float) options:MTLResourceStorageModeShared];
        CHECK(buf.contents);
        [rs addAllocation:buf];
        [table setAddress:buf.gpuAddress atIndex:k];
        v[k]=(float*)buf.contents;
        for(unsigned i=0;i<n;i++) v[k][i]=k==0?float(i):k==1?float(i%37)*0.25f:-1.f;
    }
    [rs commit];
    [cb beginCommandBufferWithAllocator:[d newCommandAllocator]];
    [cb useResidencySet:rs];
    auto e=[cb computeCommandEncoder];
    [e setComputePipelineState:pso]; [e setArgumentTable:table];
    [e dispatchThreadgroups:MTLSizeMake(n/64,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
    [e endEncoding]; [cb endCommandBuffer];
    auto opts=[MTL4CommitOptions new];
    auto sem=dispatch_semaphore_create(0);
    __block BOOL ok=NO;
    [opts addFeedbackHandler:^(id<MTL4CommitFeedback> fb){ok=!fb.error; dispatch_semaphore_signal(sem);}];
    [q commit:&cb count:1 options:opts];
    CHECK(!dispatch_semaphore_wait(sem,dispatch_time(DISPATCH_TIME_NOW,10LL*NSEC_PER_SEC)) && ok);
    for(unsigned i=0;i<n;i++) CHECK(v[2][i]==float(i)+float(i%37)*0.25f);
    puts("PASS Apple add_arrays 65536 elements and three typed bindings");
  }
}
