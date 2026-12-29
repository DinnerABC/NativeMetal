// SPDX-License-Identifier: BSD-2-Clause-Patent
{
 auto l=[d newLibraryWithURL:[NSURL fileURLWithPath:@"sample.metallib"] error:&err];CHECK(l);
 auto v=shader(@"vertexShader"),f=shader(@"samplingShader");v.library=l;f.library=l;
 auto pd=[MTL4RenderPipelineDescriptor new];pd.vertexFunctionDescriptor=v;pd.fragmentFunctionDescriptor=f;
 pd.colorAttachments[0].pixelFormat=fp;
 auto ps=[compiler newRenderPipelineStateWithDescriptor:pd compilerTaskOptions:nil error:&err];CHECK(ps);
 auto map=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:16 height:16 mipmapped:YES];
 map.storageMode=MTLStorageModePrivate;map.usage=MTLTextureUsageRenderTarget|MTLTextureUsageShaderRead|MTLTextureUsagePixelFormatView;
 auto texture=[d newTextureWithDescriptor:map];CHECK(texture);
 [rs addAllocation:texture];[rs commit];
 auto vt=[d newArgumentTableWithDescriptor:argsDesc error:&err],ft=[d newArgumentTableWithDescriptor:argsDesc error:&err];CHECK(vt&&ft);
 [vt setAddress:src.gpuAddress atIndex:0];[vt setAddress:src.gpuAddress+256 atIndex:1];
 simd_float4 verts[]={{-2,-2,.5,.5},{6,-2,.5,.5},{-2,6,.5,.5}};
 memcpy(src.contents,verts,sizeof(verts));simd_uint2 wh={4,4};memcpy((char*)src.contents+256,&wh,sizeof(wh));
 [a reset];[cb beginCommandBufferWithAllocator:a];
 for(unsigned level=0;level<5;level++){
  auto p=[MTL4RenderPassDescriptor new];
  color(p,0,texture,MTLClearColorMake((32+level*40)/255.,.2,.6,1));
  p.colorAttachments[0].level=level;
  auto e=[cb renderCommandEncoderWithDescriptor:p];CHECK(e);[e endEncoding];
 }
 CHECK(finish());
 auto checkLod=makePSO(@"gb.metallib",@"lodCheck");CHECK(checkLod);
 if(mac||hot){
  auto g=[d newLibraryWithURL:[NSURL fileURLWithPath:@"gb.metallib"] error:&err];CHECK(g);
  auto rp=[MTLRenderPipelineDescriptor new];rp.vertexFunction=[g newFunctionWithName:@"sunVertex"];
  rp.fragmentFunction=[g newFunctionWithName:@"clampFragment"];rp.colorAttachments[0].pixelFormat=fp;
  auto pso=[d newRenderPipelineStateWithDescriptor:rp error:&err];CHECK(pso);
  auto s=[MTLSamplerDescriptor new];s.mipFilter=MTLSamplerMipFilterLinear;
  auto sm=[d newSamplerStateWithDescriptor:s];CHECK(sm);
  auto queue=[d newCommandQueue];CHECK(queue);
  for(int parallel=0;parallel<3;parallel++){
   auto batch=[queue commandBuffer];
   auto p=[MTLRenderPassDescriptor renderPassDescriptor];p.colorAttachments[0].texture=rt[0];
   p.colorAttachments[0].loadAction=MTLLoadActionClear;p.colorAttachments[0].storeAction=MTLStoreActionStore;
   id<MTLParallelRenderCommandEncoder> pe=parallel?[batch parallelRenderCommandEncoderWithDescriptor:p]:nil;
   id<MTLRenderCommandEncoder> e=parallel?[pe renderCommandEncoder]:[batch renderCommandEncoderWithDescriptor:p];CHECK(e);
   [e setRenderPipelineState:pso];[e setFragmentTexture:texture atIndex:0];
   if(parallel==2){
    id<MTLSamplerState> states[]={sm};float lo[]={2},hi[]={2};
    [e setFragmentSamplerStates:states lodMinClamps:lo lodMaxClamps:hi withRange:NSMakeRange(0,1)];
   }else [e setFragmentSamplerState:sm lodMinClamp:2 lodMaxClamp:2 atIndex:0];
   [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];[e endEncoding];[pe endEncoding];
   auto blit=[batch blitCommandEncoder];[blit copyFromTexture:rt[0] sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0) sourceSize:MTLSizeMake(4,4,1) toBuffer:rhs destinationOffset:0 destinationBytesPerRow:256 destinationBytesPerImage:1024];[blit endEncoding];
   [batch commit];[batch waitUntilCompleted];CHECK(batch.status==MTLCommandBufferStatusCompleted);
   float got=*(const __fp16*)rhs.contents;
   int m=!(fabsf(got-112.f/255)<.002f);
   printf("parallel clamp mode=%d bad=%d got=%g\n",parallel,m,got);faults+=m;
  }
 }
 auto sc=[MTL4ArgumentTableDescriptor new];sc.maxBufferBindCount=1;sc.maxTextureBindCount=1;sc.maxSamplerStateBindCount=1;
 auto tab=[d newArgumentTableWithDescriptor:sc error:&err];CHECK(tab);
 [tab setAddress:rhs.gpuAddress atIndex:0];
 for(int base=0;base<3;base++)for(int clamp=0;clamp<2;clamp++){
  auto view=[texture newTextureViewWithPixelFormat:MTLPixelFormatRGBA8Unorm textureType:MTLTextureType2D
    levels:NSMakeRange(base,3) slices:NSMakeRange(0,1)];CHECK(view);
  auto sd=[MTLSamplerDescriptor new];sd.supportArgumentBuffers=YES;
  sd.minFilter=sd.magFilter=MTLSamplerMinMagFilterLinear;sd.mipFilter=MTLSamplerMipFilterLinear;
  sd.lodMinClamp=clamp?.5f:0;sd.lodMaxClamp=clamp?1.5f:10;
  auto sm=[d newSamplerStateWithDescriptor:sd];CHECK(sm);
  [tab setTexture:view.gpuResourceID atIndex:0];[tab setSamplerState:sm.gpuResourceID atIndex:0];
  memset(rhs.contents,0xff,4096);[a reset];[cb beginCommandBufferWithAllocator:a];
  auto enc=[cb computeCommandEncoder];CHECK(enc);
  [enc setComputePipelineState:checkLod];[enc setArgumentTable:tab];
  [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(7,1,1)];[enc endEncoding];CHECK(finish());
  int m=0;
  for(int i=0;i<7;i++){
   float lod=std::clamp(.5f*i,clamp?.5f:0.f,clamp?1.5f:2.f);
   float want=(32+40*(base+lod))/255.f,got=((float*)rhs.contents)[4*i];
   if(!(fabsf(got-want)<.002f)){printf("LOD i=%d got=%g want=%g\n",i,got,want);m++;}
  }
  printf("LOD base=%d clamp=%d bad=%d/7\n",base,clamp,m);faults+=m;
 }
 for(int srgb=0;srgb<2;srgb++)for(int level:{0,1,2,3}){
  auto view=[texture newTextureViewWithPixelFormat:srgb?MTLPixelFormatRGBA8Unorm_sRGB:MTLPixelFormatRGBA8Unorm
    textureType:MTLTextureType2D levels:NSMakeRange(level,2) slices:NSMakeRange(0,1)];CHECK(view);
  [ft setTexture:view.gpuResourceID atIndex:0];
  [a reset];[cb beginCommandBufferWithAllocator:a];
  auto p=[MTL4RenderPassDescriptor new];color(p,0,rt[0],MTLClearColorMake(0,0,0,0));
  auto e=[cb renderCommandEncoderWithDescriptor:p];CHECK(e);
  [e setRenderPipelineState:ps];[e setArgumentTable:vt atStages:MTLRenderStageVertex];
  [e setArgumentTable:ft atStages:MTLRenderStageFragment];
  [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];[e endEncoding];
  read(rt[0],0);CHECK(finish());
  float c[]={(32+level*40)/255.f,.2f,.6f,1};int errors=0;
  for(int y=0;y<4;y++)for(int i=0;i<16;i++){
   float want=c[i%4];if(srgb&&i%4!=3)want=powf((want+.055f)/1.055f,2.4f);
   float got=((__fp16*)rhs.contents)[128*y+i];
   if(!(fabsf(got-want)<.002f)){if(errors++<2)printf("sample channel=%d got=%g want=%g\n",i,got,want);}
  }
  printf("Apple view srgb=%d mip=%d bad=%d/64\n",srgb,level,errors);faults+=errors;
 }
}
{
 // Same allocation, sample only level 0 while writing level 1, then feed level 1 into 2.
 auto map=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fp width:16 height:16 mipmapped:YES];
 map.storageMode=MTLStorageModePrivate;map.usage=MTLTextureUsageRenderTarget|MTLTextureUsageShaderRead|MTLTextureUsagePixelFormatView;
 auto texM=[d newTextureWithDescriptor:map];CHECK(texM);[rs addAllocation:texM];[rs commit];
 auto argsM=[d newArgumentTableWithDescriptor:argsDesc error:&err];CHECK(argsM);
 auto pipe=[MTL4RenderPipelineDescriptor new];pipe.vertexFunctionDescriptor=shader(@"sunVertex");pipe.fragmentFunctionDescriptor=shader(@"mipFeedback");
 pipe.colorAttachments[0].pixelFormat=fp;
 auto ps=[compiler newRenderPipelineStateWithDescriptor:pipe compilerTaskOptions:nil error:&err];CHECK(ps);
 for(int r=0;r<2;r++){
  [a reset];[cb beginCommandBufferWithAllocator:a];
  auto clear=[MTL4RenderPassDescriptor new];color(clear,0,texM,MTLClearColorMake(.25+.25*r,.5,.75,1));
  auto init=[cb renderCommandEncoderWithDescriptor:clear];CHECK(init);[init endEncoding];
  for(int level=1;level<=2;level++){
   auto view=[texM newTextureViewWithPixelFormat:fp textureType:MTLTextureType2D levels:NSMakeRange(level-1,3) slices:NSMakeRange(0,1)];CHECK(view);
   [argsM setTexture:view.gpuResourceID atIndex:0];
   auto p=[MTL4RenderPassDescriptor new];color(p,0,texM,MTLClearColorMake(0,0,0,0));p.colorAttachments[0].level=level;
   auto e=[cb renderCommandEncoderWithDescriptor:p];CHECK(e);
   [e barrierAfterQueueStages:MTLStageFragment beforeStages:MTLStageFragment visibilityOptions:MTL4VisibilityOptionDevice];
   [e setArgumentTable:argsM atStages:MTLRenderStageFragment];[e setRenderPipelineState:ps];
   [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];[e endEncoding];
  }
  auto copy=[cb computeCommandEncoder];CHECK(copy);
  [copy barrierAfterQueueStages:MTLStageFragment beforeStages:MTLStageBlit visibilityOptions:MTL4VisibilityOptionDevice];
  [copy copyFromTexture:texM sourceSlice:0 sourceLevel:2 sourceOrigin:MTLOriginMake(0,0,0) sourceSize:MTLSizeMake(4,4,1)
   toBuffer:rhs destinationOffset:0 destinationBytesPerRow:256 destinationBytesPerImage:1024];
  [copy endEncoding];CHECK(finish());
  float ref[]={.5f+.25f*r,.5f,.75f,1};int m=0;
  for(int y=0;y<4;y++)for(int i=0;i<16;i++){
   float got=((__fp16*)rhs.contents)[y*128+i];
   if(!(fabsf(got-ref[i%4])<.001f)){if(m++<4)printf("feedback c=%d got=%g want=%g\n",i,got,ref[i%4]);}
  }
  printf("mip feedback round=%d bad=%d/64\n",r,m);faults+=m;
 }
}
{
 auto binding=[d newArgumentTableWithDescriptor:argsDesc error:&err];CHECK(binding);
 [binding setAddress:rhs.gpuAddress atIndex:0];
 for(int bc=0;bc<2;bc++){
  auto bd=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBC5_RGUnorm width:4 height:4 mipmapped:NO];bd.storageMode=MTLStorageModePrivate;bd.usage=MTLTextureUsageShaderRead;
  auto image=bc?[d newTextureWithDescriptor:bd]:maps[3];if(image&&bc)[rs addAllocation:image];
  CHECK(image);[rs commit];
  auto state=makePSO(@"gb.metallib",bc?@"normalCheck":@"pcfCheck");CHECK(state);
  [binding setTexture:image.gpuResourceID atIndex:0];
  memset(src.contents,0,4096);memset(rhs.contents,0xff,4096);
  if(bc){auto bytes=(unsigned char*)src.contents;bytes[0]=192;bytes[8]=96;}
  else for(int y=0;y<4;y++)for(int x=0;x<4;x++)((float*)src.contents)[64*y+x]=x<2?.25f:.75f;
  [a reset];[cb beginCommandBufferWithAllocator:a];auto enc=[cb computeCommandEncoder];CHECK(enc);
  [enc copyFromBuffer:src sourceOffset:0 sourceBytesPerRow:256 sourceBytesPerImage:1024 sourceSize:MTLSizeMake(4,4,1)
    toTexture:image destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0,0,0)];
  [enc barrierAfterEncoderStages:MTLStageBlit beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
  [enc setComputePipelineState:state];[enc setArgumentTable:binding];
  [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(bc?4:8,1,1)];
  [enc endEncoding];CHECK(finish());
  int m=0;
  for(int i=0;i<(bc?4:8);i++){
   float t=i<3?0:i==3?.25f:i==4?.75f:1;
   float x=384.f/255-1,y=192.f/255-1;
   float ref[2][4]={{t,1-t,t,1-t},{x,y,sqrtf(1-x*x-y*y),1}};
   for(int k=0;k<4;k++){
    float got=((float*)rhs.contents)[4*i+k];
    if(!(fabsf(got-ref[bc][k])<.001f)){if(m++<5)printf("pcf/bc=%d i=%d k=%d got=%g want=%g\n",bc,i,k,got,ref[bc][k]);}
   }
  }
  printf("shadow-normal bc=%d bad=%d\n",bc,m);faults+=m;
 }
}
{
 auto pipe=[MTL4RenderPipelineDescriptor new];pipe.vertexFunctionDescriptor=shader(@"sunVertex");
 pipe.fragmentFunctionDescriptor=shader(@"blendFeedback");pipe.colorAttachments[0].pixelFormat=fp;
 auto ps=[compiler newRenderPipelineStateWithDescriptor:pipe compilerTaskOptions:nil error:&err];CHECK(ps);
 for(int n:{1,3,7}){
  [a reset];[cb beginCommandBufferWithAllocator:a];
  auto pass=[MTL4RenderPassDescriptor new];color(pass,0,rt[0],MTLClearColorMake(.25,.5,.75,1));
  auto e=[cb renderCommandEncoderWithDescriptor:pass];CHECK(e);[e setRenderPipelineState:ps];
  float ref[]={.25f,.5f,.75f,1.f};
  for(int i=0;i<n;i++){
   if(i)[e barrierAfterEncoderStages:MTLStageFragment beforeEncoderStages:MTLStageFragment visibilityOptions:MTL4VisibilityOptionDevice];
   [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
   auto red=ref[0];ref[0]=ref[1]*.5f+.125f;ref[1]=ref[2]*.5f+.25f;ref[2]=red*.5f+.375f;
  }
  [e endEncoding];read(rt[0],0);CHECK(finish());
  int m=0;
  for(int y=0;y<4;y++)for(int i=0;i<16;i++){
   float got=((__fp16*)rhs.contents)[128*y+i];
   if(!(fabsf(got-ref[i%4])<.001f)){if(m++<4)printf("fetch got=%g expected=%g\n",got,ref[i%4]);}
  }
  printf("feedback chain n=%d bad=%d/64\n",n,m);faults+=m;
 }
}
