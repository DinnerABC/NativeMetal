// SPDX-License-Identifier: BSD-2-Clause-Patent
if(mac || (hot && !replay)){
 auto largePS=makePSO(@"stress.metallib",@"largeStores");CHECK(largePS);
 const int N=6144;
 auto srcN=[d newBufferWithLength:4*N options:MTLResourceStorageModeShared];
 auto dstN=[d newBufferWithLength:4*N options:MTLResourceStorageModeShared];CHECK(srcN&&dstN);
 [rs addAllocation:srcN];[rs addAllocation:dstN];[rs commit];
 auto big=[d newArgumentTableWithDescriptor:td error:&err];CHECK(big);
 [big setAddress:srcN.gpuAddress atIndex:0];[big setAddress:dstN.gpuAddress atIndex:1];
 auto in=(uint32_t*)srcN.contents,out=(uint32_t*)dstN.contents;
 for(int r=0;r<2;r++){
  for(unsigned i=0;i<N;i++){in[i]=i*0x9e3779b9u+r;out[i]=0xabcdef12u;}
  [a reset];[cb beginCommandBufferWithAllocator:a];
  auto e=[cb computeCommandEncoder];CHECK(e);
  [e setComputePipelineState:largePS];[e setArgumentTable:big];
  [e dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
  [e endEncoding];CHECK(finish());
  int errors=0;
  for(unsigned i=0;i<N;i++){
   unsigned v=in[i],want=(v&1)?((v*17u+i)^(v>>3)):0xabcdef12u;
   if(out[i]!=want){if(errors++<3)printf("store i=%u got=%u want=%u\n",i,out[i],want);}
  }
  printf("large stores round=%d bad=%d/6144\n",r,errors);faults+=errors;
 }
}
