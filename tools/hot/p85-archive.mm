#include "hot_device.h"
#define REQUIRE(x) do { if (!(x)) { NSLog(@"Failed line %d %@",__LINE__,e);return 1; } } while(0)
int main(int argc,char **argv){ @autoreleasepool {
 NSError *e=nil;
 auto dev=create_device(argc>1?argv[1]:nullptr,nullptr);
 REQUIRE(dev);
 NSString *src=@"#include <metal_stdlib>\n#include <metal_simdgroup_matrix>\nusing namespace metal;\n"
 "kernel void dot8(device float* a [[buffer(0)]],device float* b [[buffer(1)]],device float* c [[buffer(2)]]) {"
 "simdgroup_float8x8 x,y,z;simdgroup_load(x,a,8);simdgroup_load(y,b,8);z=simdgroup_float8x8(0.0f);"
 "simdgroup_multiply_accumulate(z,x,y,z);simdgroup_store(z,c,8);}"
 "kernel void other(device float* c [[buffer(0)]]) { c[0]=0.0f; }";
 auto lib=[dev newLibraryWithSource:src options:nil error:&e]; REQUIRE(lib);
 auto pd=[MTLComputePipelineDescriptor new]; pd.computeFunction=[lib newFunctionWithName:@"dot8"];
 auto ad=[MTLBinaryArchiveDescriptor new];
 auto archive=[dev newBinaryArchiveWithDescriptor:ad error:&e]; REQUIRE(archive);
 REQUIRE([archive addComputePipelineFunctionsWithDescriptor:pd error:&e]);
 ad.url=[NSURL fileURLWithPath:@"matrix.bin"];
 REQUIRE([archive serializeToURL:ad.url error:&e]);
 auto reload=[dev newBinaryArchiveWithDescriptor:ad error:&e]; REQUIRE(reload);
 pd.binaryArchives=@[reload];
 auto pso=[dev newComputePipelineStateWithDescriptor:pd options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:&e];
 REQUIRE(pso);
 pd.computeFunction=[lib newFunctionWithName:@"other"];
 REQUIRE(![dev newComputePipelineStateWithDescriptor:pd options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:&e] && e);
 e=nil; puts("Strict archive reload hit and missing kernel rejection PASS");
 auto q=[dev newCommandQueue];auto cb=[q commandBuffer];auto enc=[cb computeCommandEncoder];
 [enc setComputePipelineState:pso];
 id<MTLBuffer> bufs[3];
 for(int i=0;i<3;i++){
  bufs[i]=[dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
  REQUIRE(bufs[i]); auto f=(float*)bufs[i].contents;
  for(int k=0;k<64;k++) f[k]=i==0?k+1:i==1?(k%9==0?2:0):-1;
  [enc setBuffer:bufs[i] offset:0 atIndex:i];
 }
 [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
 [enc endEncoding];[cb commit];[cb waitUntilCompleted]; REQUIRE(!cb.error);
 for(int k=0;k<64;k++)REQUIRE(((float*)bufs[2].contents)[k]==2*(k+1));
 puts("8x8 SIMD float matrix x diagonal, 64/64 PASS");
}}
