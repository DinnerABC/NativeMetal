 auto src=[d newBufferWithLength:4096 options:MTLResourceStorageModeShared];
 auto rhs=[d newBufferWithLength:4096 options:MTLResourceStorageModeShared];CHECK(src&&rhs);
 [rs addAllocation:src];[rs addAllocation:rhs];[rs commit];
 td.maxBufferBindCount=3;
 auto args=[d newArgumentTableWithDescriptor:td error:&err]; CHECK(args);
 [args setAddress:src.gpuAddress atIndex:0];[args setAddress:rhs.gpuAddress atIndex:1];
 [args setAddress:buf.gpuAddress atIndex:2];
 fn.name=@"add_arrays";pd.computeFunctionDescriptor=fn;
 auto sum=replay&&!lookup?[archive newComputePipelineStateWithDescriptor:pd error:&err]:[compiler newComputePipelineStateWithDescriptor:pd compilerTaskOptions:lookup error:&err];CHECK(sum);
 auto finish=[&](){
  [cb endCommandBuffer];
  auto sem=dispatch_semaphore_create(0); auto opts=[MTL4CommitOptions new];
  __block NSError *failure=nil;
  [opts addFeedbackHandler:^(id<MTL4CommitFeedback> f){failure=f.error;dispatch_semaphore_signal(sem);}];
  [q commit:&cb count:1 options:opts];
  if(dispatch_semaphore_wait(sem,dispatch_time(DISPATCH_TIME_NOW,3000000000LL)))return false;
  if(failure){NSLog(@"GPU error %@",failure);return false;}
  return true;
 };
 for(int i=0;i<1024;i++){((float*)src.contents)[i]=i*.25f;((float*)rhs.contents)[i]=i-512.f;}
 [a reset];[cb beginCommandBufferWithAllocator:a];
 auto add=[cb computeCommandEncoder];CHECK(add);
 [add setComputePipelineState:sum];[add setArgumentTable:args];
 [add dispatchThreadgroups:MTLSizeMake(16,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
 [add endEncoding];CHECK(finish());
 for(int i=0;i<1024;i++) CHECK(((float*)buf.contents)[i]==i*1.25f-512.f);
 puts("PASS Apple add_arrays 1024/1024");
 auto vs=[MTL4LibraryFunctionDescriptor new],fs=[MTL4LibraryFunctionDescriptor new];
 vs.library=lib;vs.name=@"vertexShader";fs.library=lib;fs.name=@"fragmentShader";
 auto rp=[MTL4RenderPipelineDescriptor new];rp.vertexFunctionDescriptor=vs;rp.fragmentFunctionDescriptor=fs;
 rp.colorAttachments[0].pixelFormat=MTLPixelFormatBGRA8Unorm;
 auto pipeline=replay&&!lookup?[archive newRenderPipelineStateWithDescriptor:rp error:&err]:[compiler newRenderPipelineStateWithDescriptor:rp compilerTaskOptions:lookup error:&err];CHECK(pipeline);
 auto desc=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:256 height:256 mipmapped:NO];
 desc.storageMode=MTLStorageModePrivate;desc.usage=MTLTextureUsageRenderTarget;
 auto dst=[d newTextureWithDescriptor:desc];CHECK(dst);
 [rs addAllocation:dst];[rs commit];
 VertexData v[]={{{-90,-90},{1,0,0,1}},{{90,-90},{0,1,0,1}},{{0,90},{0,0,1,1}}};
 memcpy(src.contents,v,sizeof(v));simd_uint2 size={256,256};memcpy(rhs.contents,&size,sizeof(size));
 auto pass=[MTL4RenderPassDescriptor new];pass.colorAttachments[0].texture=dst;
 pass.colorAttachments[0].loadAction=MTLLoadActionClear;pass.colorAttachments[0].storeAction=MTLStoreActionStore;
 for(int i=0;i<4;i++){
  [a reset];[cb beginCommandBufferWithAllocator:a];
  auto render=[cb renderCommandEncoderWithDescriptor:pass];CHECK(render);
  [render setRenderPipelineState:pipeline];[render setArgumentTable:args atStages:MTLRenderStageVertex];
  if(!i){
   uint64_t ns[9];
   for(auto &sample:ns){
    auto start=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    for(int j=0;j<8192;j++)[render setArgumentTable:args atStages:MTLRenderStageVertex];
    sample=clock_gettime_nsec_np(CLOCK_UPTIME_RAW)-start;
   }
   std::sort(ns,ns+9);printf("render rebind ns=%.3f\n",ns[4]/8192.);
  }
  [render drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
  [render endEncoding];CHECK(finish());
 }
 puts("PASS Apple Triangle 4 offscreen commits");

// Alternate three distinct rings, including wraparound and nonzero offsets.
{
 const MTLGPUAddress bases[]={src.gpuAddress,rhs.gpuAddress,buf.gpuAddress};
 uint64_t samples[11];
 for(auto &ns:samples){
  auto begin=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
  for(unsigned i=0;i<16384;i++)
   for(unsigned k=0;k<3;k++)[args setAddress:bases[k]+256*((i+k)%16) atIndex:k];
  ns=clock_gettime_nsec_np(CLOCK_UPTIME_RAW)-begin;
 }
 std::sort(samples,samples+11);
 printf("ring ns_per_bind=%.3f\n",samples[5]/49152.);
 for(int i=0;i<1024;i++){((float*)src.contents)[i]=i;((float*)rhs.contents)[i]=2*i;((float*)buf.contents)[i]=-1;}
 [a reset];[cb beginCommandBufferWithAllocator:a];
 auto ring=[cb computeCommandEncoder];CHECK(ring);
 [ring setComputePipelineState:sum];[ring setArgumentTable:args];
 for(unsigned i=0;i<16;i++){
  for(unsigned k=0;k<3;k++)[args setAddress:bases[k]+256*((i+k)%16) atIndex:k];
  [ring dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
 }
 [ring endEncoding];CHECK(finish());
 for(int i=0;i<16;i++)for(int j=0;j<64;j++)
  CHECK(((float*)buf.contents)[64*((i+2)%16)+j]==64*i+128*((i+1)%16)+3*j);
 for(unsigned k=0;k<3;k++)[args setAddress:bases[k] atIndex:k];
 puts("PASS Apple ring 1024/1024");
}
