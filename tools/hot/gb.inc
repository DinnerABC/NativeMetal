// SPDX-License-Identifier: BSD-2-Clause-Patent
if(mac||hot){
 auto library=[d newLibraryWithURL:[NSURL fileURLWithPath:@"gb.metallib"] error:&err];CHECK(library);
 auto shader=[&](NSString *name){
  auto f=[MTL4LibraryFunctionDescriptor new];f.name=name;f.library=library;return f;
 };
 auto tex=[&](MTLPixelFormat fmt,int count=1){
  auto t=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:4 height:4 mipmapped:NO];
  t.storageMode=MTLStorageModePrivate;t.usage=MTLTextureUsageRenderTarget|MTLTextureUsageShaderRead;
  if(count>1){t.textureType=MTLTextureType2DMultisample;t.sampleCount=count;}
  auto r=[d newTextureWithDescriptor:t];if(r)[rs addAllocation:r];return r;
 };
 const auto fp=MTLPixelFormatRGBA16Float;
 id<MTLTexture> rt[]={tex(fp),tex(fp),tex(fp),tex(MTLPixelFormatR32Float)};
 id<MTLTexture> maps[]={tex(fp),tex(fp),tex(fp),tex(MTLPixelFormatDepth32Float)};
 auto argsDesc=[MTL4ArgumentTableDescriptor new];argsDesc.maxBufferBindCount=3;argsDesc.maxTextureBindCount=4;
 auto inputs=[d newArgumentTableWithDescriptor:argsDesc error:&err];
 auto lighting=[d newArgumentTableWithDescriptor:argsDesc error:&err];CHECK(inputs&&lighting);
 memcpy(src.contents,&frame,sizeof(frame));
 for(id<MTL4ArgumentTable> t in @[inputs,lighting])[t setAddress:src.gpuAddress atIndex:2];
 auto geometry=[MTL4RenderPipelineDescriptor new],sunPS=[MTL4RenderPipelineDescriptor new];
 geometry.vertexFunctionDescriptor=shader(@"gbVertex");geometry.fragmentFunctionDescriptor=shader(@"gbuffer_fragment");
 sunPS.vertexFunctionDescriptor=shader(@"sunVertex");sunPS.fragmentFunctionDescriptor=shader(@"deferred_directional_lighting_fragment_traditional");
 sunPS.colorAttachments[0].pixelFormat=fp;
 for(int i=0;i<4;i++){
  CHECK(rt[i]&&maps[i]);[inputs setTexture:maps[i].gpuResourceID atIndex:i];
  if(i)[lighting setTexture:rt[i].gpuResourceID atIndex:i];
  geometry.colorAttachments[i].pixelFormat=rt[i].pixelFormat;
 }
 auto geo=[compiler newRenderPipelineStateWithDescriptor:geometry compilerTaskOptions:nil error:&err];CHECK(geo);
 auto lit=[compiler newRenderPipelineStateWithDescriptor:sunPS compilerTaskOptions:nil error:&err];CHECK(lit);
 auto color=[](MTL4RenderPassDescriptor *p,int i,id<MTLTexture> t,MTLClearColor c){
  auto att=p.colorAttachments[i];att.texture=t;att.loadAction=MTLLoadActionClear;att.storeAction=MTLStoreActionStore;att.clearColor=c;
 };
 auto read=[&](id<MTLTexture> t,int slot){
  auto e=[cb computeCommandEncoder];
  [e barrierAfterQueueStages:MTLStageFragment beforeStages:MTLStageBlit visibilityOptions:MTL4VisibilityOptionDevice];
  [e copyFromTexture:t sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0) sourceSize:MTLSizeMake(4,4,1)
    toBuffer:rhs destinationOffset:slot*1024 destinationBytesPerRow:256 destinationBytesPerImage:1024];
  [e endEncoding];
 };
 [rs commit];
 auto same=[MTL4RenderPipelineDescriptor new];same.vertexFunctionDescriptor=shader(@"sunVertex");
 same.fragmentFunctionDescriptor=shader(@"deferred_directional_lighting_fragment_single_pass");
 for(int i=0;i<4;i++)same.colorAttachments[i].pixelFormat=rt[i].pixelFormat;
 auto fetch=[compiler newRenderPipelineStateWithDescriptor:same compilerTaskOptions:nil error:&err];CHECK(fetch);
 auto frameArgs=[d newArgumentTableWithDescriptor:argsDesc error:&err];CHECK(frameArgs);
 [frameArgs setAddress:src.gpuAddress atIndex:2];
 for(int single=0;single<2;single++)for(int tilt=0;tilt<2;tilt++){
  memset(rhs.contents,0xff,4096);
  [a reset];[cb beginCommandBufferWithAllocator:a];
  auto init=[MTL4RenderPassDescriptor new];
  color(init,0,maps[0],MTLClearColorMake(.25,.5,.75,1));
  color(init,1,maps[1],MTLClearColorMake(.5,0,0,1));
  color(init,2,maps[2],MTLClearColorMake(.5,tilt?.875:.5,1,1));
  init.depthAttachment.texture=maps[3];init.depthAttachment.clearDepth=.5;
  init.depthAttachment.loadAction=MTLLoadActionClear;init.depthAttachment.storeAction=MTLStoreActionStore;
  auto clear=[cb renderCommandEncoderWithDescriptor:init];CHECK(clear);[clear endEncoding];
  for(int j=0;j<(single?1:2);j++){
   auto passGB=[MTL4RenderPassDescriptor new];
   for(int i=0;i<(j?1:4);i++)color(passGB,i,rt[i],MTLClearColorMake(0,0,0,0));
   auto e=[cb renderCommandEncoderWithDescriptor:passGB];CHECK(e);
   [e barrierAfterQueueStages:MTLStageFragment beforeStages:MTLStageFragment visibilityOptions:MTL4VisibilityOptionDevice];
   [e setRenderPipelineState:j?lit:geo];[e setArgumentTable:j?lighting:inputs atStages:MTLRenderStageFragment];
   [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
   if(single){
    [e barrierAfterEncoderStages:MTLStageFragment beforeEncoderStages:MTLStageFragment visibilityOptions:MTL4VisibilityOptionDevice];
    [e setRenderPipelineState:fetch];[e setArgumentTable:frameArgs atStages:MTLRenderStageFragment];
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
   }
   [e endEncoding];
  }
  for(int i=0;i<4;i++)read(rt[i],i);
  CHECK(finish());
  for(int i=1;i<=4;i++){
   int n=i%4,m=0;
   for(int y=0;y<4;y++)for(int x=0;x<4;x++){
    auto base=(unsigned char*)rhs.contents+1024*n+256*y;
    float z=tilt?.8f:1,shadow=x<2?1:0,k=(z+.25f*z*z*z*z)*(shadow?1:.1f);
    float ref[][4]={{.25f*k,.5f*k,.75f*k,1},{.25f,.5f,.75f,.5f},{0,tilt?-.6f:0,z,shadow},{2}};
    for(int c=0;c<(n==3?1:4);c++){
     float got=n==3?((float*)base)[x]:((__fp16*)base)[4*x+c];
     if(!(fabsf(got-ref[n][c])<.001f)){
      if(m++<4)printf("GB tilt=%d slot=%d x=%d c=%d got=%g want=%g\n",tilt,n,x,c,got,ref[n][c]);
     }
    }
   }
   printf(single?"Apple fetch tilt=%d slot=%d bad=%d\n":"Apple GBuffer tilt=%d slot=%d bad=%d\n",tilt,n,m);faults+=m;
  }
 }
 for(int samples:{2,4}){
  CHECK([d supportsTextureSampleCount:samples]);
  auto ms=tex(fp,samples);CHECK(ms);[rs commit];
  auto draw=[MTL4RenderPipelineDescriptor new];draw.rasterSampleCount=samples;
  draw.vertexFunctionDescriptor=shader(@"sunVertex");draw.fragmentFunctionDescriptor=shader(@"edge");
  auto col=draw.colorAttachments[0];col.pixelFormat=fp;col.blendingState=MTL4BlendStateEnabled;
  col.sourceRGBBlendFactor=MTLBlendFactorSourceAlpha;col.destinationRGBBlendFactor=MTLBlendFactorOneMinusSourceAlpha;
  col.sourceAlphaBlendFactor=MTLBlendFactorOne;col.destinationAlphaBlendFactor=MTLBlendFactorZero;
  auto p=[compiler newRenderPipelineStateWithDescriptor:draw compilerTaskOptions:nil error:&err];CHECK(p);
  if(hot&&!replay){
   uint64_t us[15];
   for(auto &t:us)@autoreleasepool{
    auto start=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    auto state=[compiler newRenderPipelineStateWithDescriptor:draw compilerTaskOptions:nil error:&err];CHECK(state);
    t=clock_gettime_nsec_np(CLOCK_UPTIME_RAW)-start;
    p=state; // Validate output of the reused pipeline too.
   }
   std::sort(us,us+15);printf("MSAA cached samples=%d p50_us=%.2f p93_us=%.2f\n",samples,us[7]/1e3,us[13]/1e3);
  }
  auto passMS=[MTL4RenderPassDescriptor new];color(passMS,0,ms,MTLClearColorMake(.25,.5,0,1));
  passMS.colorAttachments[0].resolveTexture=rt[0];passMS.colorAttachments[0].storeAction=MTLStoreActionMultisampleResolve;
  [a reset];[cb beginCommandBufferWithAllocator:a];
  auto e=[cb renderCommandEncoderWithDescriptor:passMS];CHECK(e);[e setRenderPipelineState:p];
  [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];[e endEncoding];
  read(rt[0],0);CHECK(finish());
  float expected[]={.125f+(samples-1)*.0625f,.75f,.25f,.5f};
  int m=0;
  for(int y=0;y<4;y++)for(int i=0;i<16;i++){
   float got=((__fp16*)rhs.contents)[y*128+i];
   if(!(fabsf(got-expected[i%4])<.001f)){
    if(m++<4)printf("MSAA i=%d got=%g want=%g\n",i,got,expected[i%4]);
   }
  }
  printf("MSAA samples=%d blend resolve bad=%d/64\n",samples,m);faults+=m;
 }
#include "tier.inc"
#include "mip.inc"
 auto indirect=[d newBufferWithLength:256 options:MTLResourceStorageModeShared];CHECK(indirect);
 [rs addAllocation:indirect];[rs commit];
 auto write=makePSO(@"gb.metallib",@"writeGroups");CHECK(write);
 auto producer=[d newArgumentTableWithDescriptor:argsDesc error:&err];CHECK(producer);
 [producer setAddress:indirect.gpuAddress atIndex:0];
 for(int gpu=0;gpu<2;gpu++){
 MTLDispatchThreadgroupsIndirectArguments groups={{gpu?1u:16u,1,1}};
 memcpy((char*)indirect.contents+16,&groups,sizeof(groups));
 for(int i=0;i<1024;i++){((float*)src.contents)[i]=i;((float*)rhs.contents)[i]=i*.5f;((float*)buf.contents)[i]=-1;}
 [a reset];[cb beginCommandBufferWithAllocator:a];
 auto ind=[cb computeCommandEncoder];CHECK(ind);
 if(gpu){
  [ind setComputePipelineState:write];[ind setArgumentTable:producer];
  [ind dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
  [ind barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
 }
 [ind setComputePipelineState:sum];[ind setArgumentTable:args];
 [ind dispatchThreadgroupsWithIndirectBuffer:indirect.gpuAddress+16 threadsPerThreadgroup:MTLSizeMake(64,1,1)];
 [ind endEncoding];CHECK(finish());
 int badIndirect=0;
 for(int i=0;i<1024;i++)if(((float*)buf.contents)[i]!=i*1.5f)badIndirect++;
 printf("Apple indirect groups gpu=%d bad=%d/1024\n",gpu,badIndirect);faults+=badIndirect;
 }
 auto grid=makePSO(@"gb.metallib",@"gridCheck"),writeGrid=makePSO(@"gb.metallib",@"writeGrid");CHECK(grid&&writeGrid);
 auto output=[d newArgumentTableWithDescriptor:argsDesc error:&err];CHECK(output);
 auto priv=[d newBufferWithLength:256 options:MTLResourceStorageModePrivate];CHECK(priv);
 [rs addAllocation:priv];[rs commit];
 for(int gpu=0;gpu<3;gpu++){
  auto param=gpu==2?priv:indirect;
  [producer setAddress:param.gpuAddress atIndex:0];
  MTLDispatchThreadsIndirectArguments shape={{gpu?1u:17u,5,3},{4,2,1}};
  memcpy((char*)indirect.contents+16,&shape,sizeof(shape));
  memset(buf.contents,0xff,4096);
  [a reset];[cb beginCommandBufferWithAllocator:a];
  auto e=[cb computeCommandEncoder];CHECK(e);
  if(gpu){
   [e setComputePipelineState:writeGrid];[e setArgumentTable:producer];
   [e dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
   [e barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
  }
  [output setAddress:buf.gpuAddress atIndex:0];
  [e setComputePipelineState:grid];[e setArgumentTable:output];
  [e dispatchThreadsWithIndirectBuffer:param.gpuAddress+16];
  [output setAddress:rhs.gpuAddress atIndex:0];
  if(gpu==2){
   [e barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageBlit visibilityOptions:MTL4VisibilityOptionDevice];
   [e copyFromBuffer:buf sourceOffset:0 toBuffer:rhs destinationOffset:0 size:4096];
  }
  [e endEncoding];CHECK(finish());
  int wrong=0;
  for(unsigned i=0;i<1024;i++){
   unsigned x=i%24,y=i/24%6,z=i/144;
   unsigned want=(x<17&&y<5&&z<3)?1+x+100*y+10000*z:~0u;
   if(((unsigned*)buf.contents)[i]!=want || (gpu==2 && ((unsigned*)rhs.contents)[i]!=want)){
    if(wrong++<4)printf("grid i=%u got=%u want=%u\n",i,((unsigned*)buf.contents)[i],want);
   }
  }
  printf("grid gpu=%d bad=%d/1024\n",gpu,wrong);faults+=wrong;
 }
}
