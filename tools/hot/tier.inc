// SPDX-License-Identifier: BSD-2-Clause-Patent
{
 auto tier=[d newLibraryWithURL:[NSURL fileURLWithPath:@"tier.metallib"] error:&err];CHECK(tier);
 auto vert=shader(@"vertexShader"),frag=shader(@"fragmentShader");vert.library=tier;frag.library=tier;
 auto pipe=[MTL4RenderPipelineDescriptor new];pipe.vertexFunctionDescriptor=vert;pipe.fragmentFunctionDescriptor=frag;
 pipe.colorAttachments[0].pixelFormat=fp;
 auto ps=[compiler newRenderPipelineStateWithDescriptor:pipe compilerTaskOptions:nil error:&err];CHECK(ps);
 auto sd=[MTLSamplerDescriptor new];sd.supportArgumentBuffers=YES;
 auto smp=[d newSamplerStateWithDescriptor:sd];CHECK(smp);
 auto va=[d newArgumentTableWithDescriptor:argsDesc error:&err];
 auto fa=[d newArgumentTableWithDescriptor:argsDesc error:&err];CHECK(va&&fa);
 [va setAddress:src.gpuAddress atIndex:0];[fa setAddress:buf.gpuAddress atIndex:0];
 struct VertexIn{simd_float2 pos,uv;simd_float4 color;};
 struct Tier{MTLResourceID texture,sampler;MTLGPUAddress address;uint32_t count;};
 static_assert(sizeof(VertexIn)==32 && sizeof(Tier)==32);
 auto verts=(VertexIn*)src.contents;
 for(int i=0;i<3;i++)verts[i]={{i==1?3.f:-1.f,i==2?3.f:-1.f},{.5f,.5f},{1,.5f,.25f,1}};
 auto data=(float*)((char*)buf.contents+256);
 for(int i=0;i<4;i++)data[i]=i*.25f;
 for(int r=0;r<2;r++){
  *(Tier*)buf.contents={maps[r].gpuResourceID,smp.gpuResourceID,buf.gpuAddress+256,4};
  [a reset];[cb beginCommandBufferWithAllocator:a];
  auto clearPass=[MTL4RenderPassDescriptor new];
  color(clearPass,0,maps[r],MTLClearColorMake(.125*(1+r),.25,.5,.5));
  auto init=[cb renderCommandEncoderWithDescriptor:clearPass];CHECK(init);[init endEncoding];
  auto dest=[MTL4RenderPassDescriptor new];color(dest,0,rt[0],MTLClearColorMake(0,0,0,0));
  auto draw=[cb renderCommandEncoderWithDescriptor:dest];CHECK(draw);
  [draw barrierAfterQueueStages:MTLStageFragment beforeStages:MTLStageFragment visibilityOptions:MTL4VisibilityOptionDevice];
  [draw setRenderPipelineState:ps];[draw setArgumentTable:va atStages:MTLRenderStageVertex];
  [draw setArgumentTable:fa atStages:MTLRenderStageFragment];
  [draw drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];[draw endEncoding];
  read(rt[0],0);CHECK(finish());
  int bad=0;
  for(int y=0;y<4;y++)for(int x=0;x<4;x++){
   float v=x*.125f,ref[]={.125f*(1+r)+v,.25f+.5f*v,.5f+.25f*v,.5f+v};
   for(int k=0;k<4;k++){
    float got=((__fp16*)rhs.contents)[128*y+x*4+k];
    if(!(fabsf(got-ref[k])<.001f)){
     if(bad++<6)printf("tier x=%d k=%d got=%g want=%g\n",x,k,got,ref[k]);
    }
   }
  }
  printf("Apple tier2 round=%d bad=%d/64\n",r,bad);faults+=bad;
 }
}
