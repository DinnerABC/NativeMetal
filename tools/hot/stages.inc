// SPDX-License-Identifier: BSD-2-Clause-Patent
auto makePSO=[&](NSString *file,NSString *name){
 NSError *error=nil;
 auto l=[d newLibraryWithURL:[NSURL fileURLWithPath:file] error:&error];
 auto f=[MTL4LibraryFunctionDescriptor new];f.name=name;f.library=l;
 auto desc=[MTL4ComputePipelineDescriptor new];desc.computeFunctionDescriptor=f;
 auto ps=l?[compiler newComputePipelineStateWithDescriptor:desc compilerTaskOptions:lookup error:&error]:nil;
 if(!ps)NSLog(@"%@ %@",name,error);
 return ps;
};
auto gray=makePSO(@"blit.metallib",@"convertToGrayscale");CHECK(gray);
for(int side: {1,8}) {
auto makeTexture=[&](id<MTLBuffer> b){
 auto t=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:side height:side mipmapped:NO];
 t.usage=MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite;
 if(b){t.storageMode=MTLStorageModeShared;return [b newTextureWithDescriptor:t offset:0 bytesPerRow:128];}
 t.storageMode=MTLStorageModePrivate;return [d newTextureWithDescriptor:t];
};
NSUInteger alignment=[d minimumLinearTextureAlignmentForPixelFormat:MTLPixelFormatRGBA8Unorm];
printf("linear RGBA8 minimum=%lu\n",(unsigned long)alignment);
if(hot)CHECK(alignment<=128 && alignment>0 && 128%alignment==0);
auto tmp=makeTexture(nil);
auto outTex=makeTexture(nil);
CHECK(tmp && outTex);
auto config=[MTL4ArgumentTableDescriptor new];config.maxTextureBindCount=2;
auto textures=[d newArgumentTableWithDescriptor:config error:&err];CHECK(textures);
[rs addAllocation:tmp];[rs addAllocation:outTex];
[textures setTexture:tmp.gpuResourceID atIndex:0];
[textures setTexture:outTex.gpuResourceID atIndex:1];
if(alignment<=128 || !mac){
 auto linear=makeTexture(src);CHECK(linear);
 [rs addAllocation:linear];[rs commit];
 for(int round=0;round<3;round++){
  memset(src.contents,0x5a,4096);
  memset(rhs.contents,0xcd,4096);
  for(int y=0;y<side;y++)for(int x=0;x<side;x++){
   auto p=(unsigned char*)src.contents+y*128+x*4;
   memset(p,0,4);p[(x+y+round)%3]=255;p[3]=255;
  }
  [a reset];[cb beginCommandBufferWithAllocator:a];
  auto enc=[cb computeCommandEncoder];CHECK(enc);
  [enc setComputePipelineState:gray];[enc setArgumentTable:textures];
  for(int y=0;y<side;y+=4)
   [enc copyFromTexture:linear sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,y,0)
    sourceSize:MTLSizeMake(side,side==1?1:4,1) toTexture:tmp destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0,y,0)];
  [enc barrierAfterEncoderStages:MTLStageBlit beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
  [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(8,8,1)];
  [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageBlit visibilityOptions:MTL4VisibilityOptionDevice];
  [enc copyFromTexture:outTex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0)
   sourceSize:MTLSizeMake(side,side,1) toBuffer:rhs destinationOffset:0 destinationBytesPerRow:256 destinationBytesPerImage:2048];
  [enc endEncoding];CHECK(finish());
  int mismatch=0; const int expected[]={54,182,18};
  for(int y=0;y<side;y++)for(int x=0;x<side;x++){
   auto p=(unsigned char*)rhs.contents+y*256+x*4;
   if(p[0]!=expected[(x+y+round)%3]||p[1]!=p[0]||p[2]!=p[0]||p[3]!=255)mismatch++;
  }
  printf("Apple mixed side=%d round=%d mismatch=%d/%d first=%d\n",side,round,mismatch,side*side,*(unsigned char*)rhs.contents);
  faults+=mismatch;
 }
}
}
auto light=makePSO(@"sun.metallib",@"checkSun");CHECK(light);
AAPLFrameData frame={};
frame.sun_eye_direction={0,0,1,0};frame.sun_color={1,1,1,1};
frame.shininess_factor=0.5f;frame.sun_specular_intensity=4.0f;
memcpy(src.contents,&frame,sizeof(frame));memset(rhs.contents,0xff,4096);
[rs commit];[a reset];[cb beginCommandBufferWithAllocator:a];
auto sun=[cb computeCommandEncoder];CHECK(sun);
[sun setComputePipelineState:light];[sun setArgumentTable:args];
[sun dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(16,1,1)];
[sun endEncoding];CHECK(finish());
int bad=0;
for(int i=0;i<16;i++){
 float *p=(float*)rhs.contents+4*i;
 float k=(i%2)?0.0f:1.25f*(float(i/2)/8.0f+0.1f);
 for(int j=0;j<4;j++){
  float expected=j==3?1.0f:k*0.25f*(j+1);
  if(!(fabsf(p[j]-expected)<0.001f))bad++;
 }
}
printf("Apple deferred sun bad=%d/64 first=%f\n",bad,*(float*)rhs.contents);faults+=bad;

{
 auto tone=makePSO(@"tone.metallib",@"checkTone");CHECK(tone);
 auto input=(float*)src.contents,output=(float*)rhs.contents;
 for(int i=0;i<64;i++){
  float l=ldexpf(1.f,i%16-9);
  input[4*i]=i<16?0:l; input[4*i+1]=(i&16)?l*.5f:0;
  input[4*i+2]=(i&32)?l*.25f:0;input[4*i+3]=i%9-4;
 }
 memset(output,0xff,4096);
 [a reset];[cb beginCommandBufferWithAllocator:a];
 auto enc=[cb computeCommandEncoder];CHECK(enc);
 [enc setComputePipelineState:tone];[enc setArgumentTable:args];
 [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
 [enc endEncoding];CHECK(finish());
 int misses=0;
 for(int i=0;i<64;i++){
  auto v=input+4*i;
  float y=v[0]*.2126f+v[1]*.7152f+v[2]*.0722f;
  for(int t=0;t<3;t++)for(int k=0;k<4;k++){
   float expected=k==3?(t==0?exp2f(v[3]):t==1?.5f/expf(v[3]):1.f):
     v[k]*(t==2?1+(y+.001f)/16:1)/(1+y+(t?.001f:0));
   float actual=output[i*12+t*4+k];
   if(!(fabsf(actual-expected)<=.002f*fabsf(expected)+.000002f)){
    if(misses++<4)printf("tone i=%d t=%d k=%d got=%g expected=%g\n",i,t,k,actual,expected);
   }
  }
 }
 printf("Apple HDR + MSAA tonemap bad=%d/768\n",misses);faults+=misses;
}

// Installed metal5 ignores linkage. Exercise the two real library implementations
// only on the native Mac and in the isolated candidate process.
if(mac || hot){
 auto l=[d newLibraryWithURL:[NSURL fileURLWithPath:@"link.metallib"] error:&err];CHECK(l);
 auto f=[MTL4LibraryFunctionDescriptor new];f.name=@"checkLink";f.library=l;
 auto config=[MTL4ComputePipelineDescriptor new];config.computeFunctionDescriptor=f;
 for(int mode=0;mode<2;mode++){
  NSString *file=mode?@"libOverride.metallib":@"libUserDylib.metallib";
  auto library=[compiler newDynamicLibraryWithURL:[NSURL fileURLWithPath:file] error:&err];CHECK(library);
  auto stage=[MTL4PipelineStageDynamicLinkingDescriptor new];stage.preloadedLibraries=@[library];
  auto ps=[compiler newComputePipelineStateWithDescriptor:config dynamicLinkingDescriptor:stage compilerTaskOptions:lookup error:&err];CHECK(ps);
  float *in=(float*)src.contents,*out=(float*)rhs.contents;
  for(int i=0;i<64;i++){in[4*i]=i/64.f;in[4*i+1]=.25f;in[4*i+2]=.5f;in[4*i+3]=.25f;}
  memset(out,0xff,1024);
  [a reset];[cb beginCommandBufferWithAllocator:a];
  auto enc=[cb computeCommandEncoder];CHECK(enc);
  [enc setComputePipelineState:ps];[enc setArgumentTable:args];
  [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
  [enc endEncoding];CHECK(finish());
  int missed=0;
  for(int i=0;i<64;i++)for(int k=0;k<4;k++){
   float y=in[4*i]*.2126f+.25f*.7152f+.5f*.0722f;
   float want=k==3?mode:mode?y:in[4*i+k];
   if(!(fabsf(out[4*i+k]-want)<.0005f))missed++;
  }
  printf("Apple dynamic mode=%d bad=%d/256 first=%g\n",mode,missed,out[0]);faults+=missed;
  auto vertex=[MTL4LibraryFunctionDescriptor new],fragment=[MTL4LibraryFunctionDescriptor new];
  vertex.library=l;vertex.name=@"linkVertex";
  fragment.library=l;fragment.name=@"linkFragment";
  auto draw=[MTL4RenderPipelineDescriptor new];
  draw.vertexFunctionDescriptor=vertex;draw.fragmentFunctionDescriptor=fragment;
  draw.colorAttachments[0].pixelFormat=MTLPixelFormatRGBA16Float;
  auto deps=[MTL4RenderPipelineDynamicLinkingDescriptor new];
  deps.fragmentLinkingDescriptor.preloadedLibraries=@[library];
  auto renderPS=[compiler newRenderPipelineStateWithDescriptor:draw dynamicLinkingDescriptor:deps compilerTaskOptions:lookup error:&err];CHECK(renderPS);
  auto format=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:4 height:4 mipmapped:NO];
  format.usage=MTLTextureUsageRenderTarget;format.storageMode=MTLStorageModePrivate;
  auto target=[d newTextureWithDescriptor:format];CHECK(target);
  [rs addAllocation:target];[rs commit];
  auto renderPass=[MTL4RenderPassDescriptor new];renderPass.colorAttachments[0].texture=target;
  renderPass.colorAttachments[0].loadAction=MTLLoadActionClear;renderPass.colorAttachments[0].storeAction=MTLStoreActionStore;
  memset(out,0xff,1024);
  [a reset];[cb beginCommandBufferWithAllocator:a];
  auto render=[cb renderCommandEncoderWithDescriptor:renderPass];CHECK(render);
  [render setRenderPipelineState:renderPS];
  [render drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];[render endEncoding];
  auto copy=[cb computeCommandEncoder];CHECK(copy);
  [copy barrierAfterQueueStages:MTLStageFragment beforeStages:MTLStageBlit visibilityOptions:MTL4VisibilityOptionDevice];
  [copy copyFromTexture:target sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0)
   sourceSize:MTLSizeMake(4,4,1) toBuffer:rhs destinationOffset:0 destinationBytesPerRow:256 destinationBytesPerImage:1024];
  [copy endEncoding];CHECK(finish());
  int errors=0;
  for(int y=0;y<4;y++)for(int i=0;i<16;i++){
   float actual=((__fp16*)rhs.contents)[128*y+i];
   float expected=i%4==3?mode:mode?.4649f:(1+i%4)*.25f;
   if(!(fabsf(actual-expected)<.0005f))errors++;
  }
  printf("Apple fragment mode=%d bad=%d/64 first=%g\n",mode,errors,(float)*(__fp16*)rhs.contents);faults+=errors;
 }
}
