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
 auto drawable=[ProbeDrawable new];drawable.texture=target;
 pass.colorAttachments[0].texture=target;
 double timing[96],wall[96];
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
  if(i>=0){timing[i]=(t2-t1)/1e3;wall[i]=(t2-t0)/1e3;}
 }
 std::sort(timing,timing+96);std::sort(wall,wall+96);
 printf("handoff us signal50=%.1f signal95=%.1f total50=%.1f total95=%.1f presents=%d\n",
        timing[47],timing[91],wall[47],wall[91],drawable.presents);
}
