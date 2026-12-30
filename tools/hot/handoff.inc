// SPDX-License-Identifier: BSD-2-Clause-Patent
// Offscreen IOSurface. Check handoff ordering only, without publishing to a display.
if(!mac){
 memcpy(src.contents,v,sizeof(v));memcpy(rhs.contents,&size,sizeof(size));
 NSDictionary *props=@{(id)kIOSurfaceWidth:@256,(id)kIOSurfaceHeight:@256,
  (id)kIOSurfaceBytesPerRow:@1024,(id)kIOSurfaceBytesPerElement:@4,
  (id)kIOSurfacePixelFormat:@((uint32_t)'BGRA')};
 IOSurfaceRef surface=IOSurfaceCreate((__bridge CFDictionaryRef)props);CHECK(surface);
 desc.storageMode=MTLStorageModeShared;
 auto target=[d newTextureWithDescriptor:desc iosurface:surface plane:0];
 CFRelease(surface);CHECK(target);
 [rs addAllocation:target];[rs commit];
 for(bool deferred : {false,true}){
 auto slot=deferred ? [DeferredProbeDrawable new] : nil;
 if(slot){
  slot->ready=dispatch_group_create();
  slot->published=dispatch_semaphore_create(0);
  slot->presenter=dispatch_queue_create("nmv2.probe.presentation",DISPATCH_QUEUE_SERIAL);
 }
 ProbeDrawable *drawable=slot ?: [ProbeDrawable new];drawable.texture=target;
 pass.colorAttachments[0].texture=target;
 double timing[96],wall[96],retired[96];
 for(int i=-8;i<96;i++)@autoreleasepool{
  [a reset];[cb beginCommandBufferWithAllocator:a];
  auto enc=[cb renderCommandEncoderWithDescriptor:pass];CHECK(enc);
  [enc setRenderPipelineState:pipeline];[enc setArgumentTable:args atStages:MTLRenderStageVertex];
  [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
  [enc endEncoding];[cb endCommandBuffer];
  uint64_t t0=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
  [q waitForDrawable:drawable];[q commit:&cb count:1];
  uint64_t t1=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
  [q signalDrawable:drawable];
  uint64_t t2=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
  CHECK(drawable.presents==i+8);[drawable present];
  // Do not reset the allocator or reuse this IOSurface until publication.
  if(slot){
   CHECK(!dispatch_semaphore_wait(slot->published,dispatch_time(DISPATCH_TIME_NOW,5LL*NSEC_PER_SEC)));
   CHECK(!slot->failure);
  }
  CHECK(drawable.presents==i+9);
  if(i>=0) retired[i]=(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)-t0)/1e3;
  if(i>=0){timing[i]=(t2-t1)/1e3;wall[i]=(t2-t0)/1e3;}
 }
 std::sort(timing,timing+96);std::sort(wall,wall+96);
 CHECK(drawable.presents==104);
 if(slot){
  std::sort(retired,retired+96);
  printf("deferred handoff us signal50=%.1f signal95=%.1f total50=%.1f total95=%.1f presents=%d tickets=%d published50=%.1f published95=%.1f\n",
         timing[47],timing[91],wall[47],wall[91],drawable.presents,slot->tickets,retired[47],retired[91]);
  CHECK(slot->tickets==0 || slot->tickets==104);
 }else printf("handoff us signal50=%.1f signal95=%.1f total50=%.1f total95=%.1f presents=%d\n",
        timing[47],timing[91],wall[47],wall[91],drawable.presents);
}
}
