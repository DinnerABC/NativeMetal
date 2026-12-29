#define main oldmain
#include "ml_order.mm"
#undef main
static int rgb(id<MTLDevice>d, id<MTLLibrary>lib) {
 NSError *err=nil;
 auto fn=[lib newFunctionWithName:@"textureToTensorKernel"];
 auto p=[d newComputePipelineStateWithFunction:fn error:&err];
 if (!p)return 7;
 const int w=32,h=16;
 __fp16 pixels[w*h*4],out[w*h*3]={};
 for (int i=0;i<w*h*4;i++) pixels[i]=(float)((i*7)%257-128)/128.f;
 auto desc=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:w height:h mipmapped:NO];
 desc.usage=MTLTextureUsageShaderRead;desc.storageMode=MTLStorageModeShared;
 auto tex=[d newTextureWithDescriptor:desc];
 [tex replaceRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:0 withBytes:pixels bytesPerRow:w*8];
 NSInteger dims[]={3,w,h},zero[]={0,0,0},stride[]={1,3,3*w};
 auto td=[MTLTensorDescriptor new];td.dataType=MTLTensorDataTypeFloat16;td.usage=MTLTensorUsageCompute;td.resourceOptions=MTLResourceStorageModeShared;
 td.dimensions=[[MTLTensorExtents alloc]initWithRank:3 values:dims];
 auto t=[d newTensorWithDescriptor:td error:&err];if(!t||!tex)return 8;
 auto ad=[MTL4ArgumentTableDescriptor new];ad.maxBufferBindCount=5;ad.maxTextureBindCount=3;
 auto at=[d newArgumentTableWithDescriptor:ad error:&err];
 [at setResource:t.gpuResourceID atBufferIndex:4];[at setTexture:tex.gpuResourceID atIndex:2];
 auto rs=[d newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&err];
 [rs addAllocation:t];[rs addAllocation:tex];[rs commit];
 auto q=[d newMTL4CommandQueue];auto cb=[d newCommandBuffer];auto ca=[d newCommandAllocator];auto ev=[d newSharedEvent];
 [cb beginCommandBufferWithAllocator:ca];[cb useResidencySet:rs];
 auto ce=[cb computeCommandEncoder];[ce setComputePipelineState:p];[ce setArgumentTable:at];
 [ce dispatchThreads:MTLSizeMake(w,h,1) threadsPerThreadgroup:MTLSizeMake(8,8,1)];[ce endEncoding];[cb endCommandBuffer];
 [q commit:&cb count:1];[q signalEvent:ev value:1];if(![ev waitUntilSignaledValue:1 timeoutMS:5000])return 9;
 [t getBytes:out strides:[[MTLTensorExtents alloc]initWithRank:3 values:stride] fromSliceOrigin:[[MTLTensorExtents alloc]initWithRank:3 values:zero] sliceDimensions:t.dimensions];
 int bad=0;for(int i=0;i<w*h*3;i++)bad+=out[i]!=pixels[i/3*4+i%3];
 printf("RGB bad=%d/1536\n",bad);
 FILE *file=fopen("rgb.bin","wb");if(!file)return 10; size_t written=fwrite(out,1,sizeof(out),file);if(fclose(file)||written!=sizeof(out))return 11;
 return bad?11:0;
}

int main(int argc,char**argv){@autoreleasepool{
 void *dl=nullptr; id<MTLDevice>d=create_device(argc>1?argv[1]:nullptr,&dl);
 if(!d)return 1;
 NSError *err=nil;
 id<MTLLibrary>lib=[d newLibraryWithURL:[NSURL fileURLWithPath:@"libs/06-2.metallib"] error:&err];
 id<MTLFunction>fn=[lib newFunctionWithName:@"kaimingInitKernel"];
 if(!fn)return 2;
 id<MTLComputePipelineState>pso=[d newComputePipelineStateWithFunction:fn error:&err];
 if(!pso){fprintf(stderr,"%s\n",err.description.UTF8String);return 3;}
 id<MTL4CommandQueue>q=[d newMTL4CommandQueue];id<MTL4CommandBuffer>cb=[d newCommandBuffer];
 id<MTL4CommandAllocator>ca=[d newCommandAllocator];id<MTLSharedEvent>ev=[d newSharedEvent];
 for(unsigned round=1;round<=2;++round){
 NSInteger dims[]={32,16},zero[]={0,0},stride[]={1,32};
 MTLTensorDescriptor*td=[MTLTensorDescriptor new];td.dataType=MTLTensorDataTypeFloat16;
 td.dimensions=[[MTLTensorExtents alloc] initWithRank:2 values:dims];td.usage=MTLTensorUsageCompute;
 td.resourceOptions=MTLResourceStorageModeShared;
 id<MTLBuffer>backing=[d newBufferWithLength:4096 options:0];
 if(round==2){NSInteger pad[]={1,64};td.strides=[[MTLTensorExtents alloc]initWithRank:2 values:pad];}
 id<MTLTensor>t=round==1?[d newTensorWithDescriptor:td error:&err]:[backing newTensorWithDescriptor:td offset:256 error:&err];
 if(!t){fprintf(stderr,"%s\n",err.description.UTF8String);return 4;}
 uint32_t params[]={32,16,16,13217};
 id<MTLBuffer>a=[d newBufferWithLength:2048 options:0],b=[d newBufferWithBytes:params length:16 options:0];
 auto desc=[MTL4ArgumentTableDescriptor new];desc.maxBufferBindCount=3;
 id<MTL4ArgumentTable>at=[d newArgumentTableWithDescriptor:desc error:&err];
 [at setAddress:a.gpuAddress atIndex:0];[at setResource:t.gpuResourceID atBufferIndex:1];[at setAddress:b.gpuAddress atIndex:2];
 id<MTLResidencySet>rs=[d newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&err];
 [rs addAllocation:a];[rs addAllocation:b];[rs addAllocation:t];[rs addAllocation:backing];[rs commit];
 [ca reset];[cb beginCommandBufferWithAllocator:ca];[cb useResidencySet:rs];
 auto ce=[cb computeCommandEncoder];[ce setComputePipelineState:pso];[ce setArgumentTable:at];
 [ce dispatchThreads:MTLSizeMake(32,16,1) threadsPerThreadgroup:MTLSizeMake(16,2,1)];[ce endEncoding];[cb endCommandBuffer];
 [q commit:&cb count:1];[q signalEvent:ev value:round];if(![ev waitUntilSignaledValue:round timeoutMS:5000])return 5;
 __fp16 out[512]={};
 [t getBytes:out strides:[[MTLTensorExtents alloc]initWithRank:2 values:stride] fromSliceOrigin:[[MTLTensorExtents alloc]initWithRank:2 values:zero] sliceDimensions:t.dimensions];
 float *ref=(float*)a.contents;int bad=0;
 for(int i=0;i<512;i++){if(!isfinite(ref[i])||ref[i]==0||out[i]!=(__fp16)ref[i])bad++;}
 printf("ROUND %u bad=%d first=%g master=%g\n",round,bad,(double)out[0],ref[0]);fflush(stdout);
 FILE *file=fopen(round==1?"dense.bin":"view.bin","wb");if(!file)return 10; size_t written=fwrite(out,1,sizeof(out),file);if(fclose(file)||written!=sizeof(out))return 11;
 if(bad)return 6;
 }
 return rgb(d,lib);
}}
