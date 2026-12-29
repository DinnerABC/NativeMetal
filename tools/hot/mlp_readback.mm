#define main oldmain
#include "ml_order.mm"
#undef main
// Compare Apple 06 inference or one training step on deterministic dyadic inputs.
int main(int argc,char **argv) { @autoreleasepool {
    bool train=getenv("TRAIN")!=nullptr;
    void *dl=nullptr;
    auto d=create_device(argc>1?argv[1]:nullptr,&dl);
    NSError *err=nil;
    auto lib=[d newLibraryWithURL:[NSURL fileURLWithPath:@"libs/06-2.metallib"] error:&err];
    if (!lib) { NSLog(@"%@",err); return 1; }
    auto fn=[lib newFunctionWithName:train?@"mlpTrainStepKernel":@"irradianceMLPComputeShader"];
    auto ps=[d newComputePipelineStateWithFunction:fn error:&err];
    if (!ps) { NSLog(@"%@",err); return 2; }
    auto ad=[MTL4ArgumentTableDescriptor new];ad.maxBufferBindCount=20;ad.maxTextureBindCount=3;
    auto at=[d newArgumentTableWithDescriptor:ad error:&err];
    auto rs=[d newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&err];
    NSInteger zero[]={0,0,0};
    auto ext=[](int rank,NSInteger *v) { return [[MTLTensorExtents alloc]initWithRank:rank values:v]; };
    auto make=[&](int idx,int w,int h) {
        int rank=idx==5?3:2;
        NSInteger dims[]={w,h,1},strides[]={1,w,w*h};
        auto td=[MTLTensorDescriptor new];
        td.dataType=MTLTensorDataTypeFloat16;
        td.dimensions=ext(rank,dims);
        td.usage=MTLTensorUsageCompute;
        td.resourceOptions=MTLResourceStorageModeShared;
        NSError *e=nil;
        auto t=[d newTensorWithDescriptor:td error:&e];
        if (!t) { NSLog(@"%@",e); exit(3); }
        __fp16 weights[256]={};
        if(idx!=5)for(int y=0;y<h;y++) {
            int col=getenv("VARIED")?((y+idx-6)%3):(3*y+idx)%w;
            weights[y*w+col]=0.5f;
        }
        [t replaceSliceOrigin:ext(rank,zero) sliceDimensions:t.dimensions withBytes:weights strides:ext(rank,strides)];
        [at setResource:t.gpuResourceID atBufferIndex:idx];[rs addAllocation:t];
        return t;
    };
    auto output=make(5,3,32);
    make(6,16,16);make(7,16,16);make(8,16,8);
    id<MTLBuffer> b[20]={};
    for(int i=9;i<20;i++) {
        b[i]=[d newBufferWithLength:4096 options:MTLResourceStorageModeShared];
        memset(b[i].contents,0,4096);
        [at setAddress:b[i].gpuAddress atIndex:i];[rs addAllocation:b[i]];
        if(i<=11)for(int j=0;j<16;j++)((__fp16*)b[i].contents)[j]=(j+1)/64.f;
    }
    auto dims=(uint32_t*)b[19].contents; dims[0]=3;dims[1]=32;
    auto td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:32 height:1 mipmapped:NO];
    td.usage=MTLTextureUsageShaderRead;td.storageMode=MTLStorageModeShared;
    auto tex=[d newTextureWithDescriptor:td];
    __fp16 pixels[128];
    for(int i=0;i<32;i++) {
        for(int j=0;j<3;j++) {
            float x=((i+3*j)%13+1)/32.f;
            pixels[4*i+j]=x;
            ((__fp16*)b[18].contents)[6*i+j]=x;
        }
        pixels[4*i+3]=1;
    }
    [tex replaceRegion:MTLRegionMake2D(0,0,32,1) mipmapLevel:0 withBytes:pixels bytesPerRow:256];
    [at setTexture:tex.gpuResourceID atIndex:2]; [rs addAllocation:tex];[rs commit];
    auto q=[d newMTL4CommandQueue];auto cb=[d newCommandBuffer];auto ca=[d newCommandAllocator];auto ev=[d newSharedEvent];
    [cb beginCommandBufferWithAllocator:ca];[cb useResidencySet:rs];
    auto ce=[cb computeCommandEncoder];[ce setComputePipelineState:ps];[ce setArgumentTable:at];
    [ce dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    [ce endEncoding];[cb endCommandBuffer];[q commit:&cb count:1];[q signalEvent:ev value:1];
    if(![ev waitUntilSignaledValue:1 timeoutMS:5000])return 4;
    std::vector<float> values;
    if (train) {
        int sizes[]={256,256,128,16,16,8};
        for(int i=0;i<6;i++) {
            auto p=(float*)b[12+i].contents;
            values.insert(values.end(),p,p+sizes[i]);
        }
    } else {
        __fp16 y[96]={};NSInteger strides[]={1,3,96};
        [output getBytes:y strides:ext(3,strides) fromSliceOrigin:ext(3,zero) sliceDimensions:output.dimensions];
        for(auto v:y)values.push_back(v);
    }
    int nonzero=0;
    for(auto f:values) { printf("%.9g\n",f);nonzero+=f!=0&&isfinite(f); }
    return nonzero?0:5;
}}
