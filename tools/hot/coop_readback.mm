#define main oldmain
#include "ml_order.mm"
#undef main

int main(int argc,char **argv) { @autoreleasepool {
    void *dl=nullptr;
    auto d=create_device(argc>1?argv[1]:nullptr,&dl);
    NSError *err=nil;
    auto lib=[d newLibraryWithURL:[NSURL fileURLWithPath:@"libs/07-0.metallib"] error:&err];
    if (!lib) { NSLog(@"%@",err); return 1; }
    auto fn=[lib newFunctionWithName:@"matrix_multiplication_kernel"];
    auto ps=[d newComputePipelineStateWithFunction:fn error:&err];
    if (!ps) { NSLog(@"%@",err); return 2; }
    #ifdef MULTITILE
    constexpr int m=128,n=128,k=32;
#else
    constexpr int m=64,n=64,k=64;
#endif
    __fp16 A[m*k],B[k*n],C[m*n]={};
    for(int i=0;i<m*k;++i) A[i]=(i*7%13-6)*0.125f;
    for(int i=0;i<k*n;++i) B[i]=(i*3%17-8)*0.125f;
    NSInteger zero[]={0,0};
    auto origin=[[MTLTensorExtents alloc]initWithRank:2 values:zero];
    auto matrix=[&](int cols,int rows,__fp16 *data) {
        NSInteger dims[]={cols,rows},strides[]={1,cols};
        auto td=[MTLTensorDescriptor new];
        td.dataType=MTLTensorDataTypeFloat16;
        td.dimensions=[[MTLTensorExtents alloc]initWithRank:2 values:dims];
        td.usage=MTLTensorUsageCompute;
        td.resourceOptions=MTLResourceStorageModeShared;
        NSError *e=nil;
        auto t=[d newTensorWithDescriptor:td error:&e];
        [t replaceSliceOrigin:origin sliceDimensions:t.dimensions withBytes:data
                      strides:[[MTLTensorExtents alloc]initWithRank:2 values:strides]];
        return t;
    };
    auto a=matrix(k,m,A),b=matrix(n,k,B),c=matrix(n,m,C);
    if(!a||!b||!c)return 3;
    auto ad=[MTL4ArgumentTableDescriptor new];ad.maxBufferBindCount=3;
    auto at=[d newArgumentTableWithDescriptor:ad error:&err];
    auto rs=[d newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&err];
    int j=0;
    for(id<MTLTensor> t in @[a,b,c]) {
        [at setResource:t.gpuResourceID atBufferIndex:j++];
        [rs addAllocation:t];
    }
    [rs commit];
    auto q=[d newMTL4CommandQueue];auto cb=[d newCommandBuffer];
    auto ca=[d newCommandAllocator];auto ev=[d newSharedEvent];
    [cb beginCommandBufferWithAllocator:ca];[cb useResidencySet:rs];
    auto ce=[cb computeCommandEncoder];[ce setComputePipelineState:ps];[ce setArgumentTable:at];
    [ce dispatchThreadgroups:MTLSizeMake(n/64,m/64,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    [ce endEncoding];[cb endCommandBuffer];[q commit:&cb count:1];[q signalEvent:ev value:1];
    if(![ev waitUntilSignaledValue:1 timeoutMS:5000])return 4;
    NSInteger strides[]={1,n};
    [c getBytes:C strides:[[MTLTensorExtents alloc]initWithRank:2 values:strides]
       fromSliceOrigin:origin sliceDimensions:c.dimensions];
    int bad=0;
    for(int i=0;i<m*n;++i) {
        float sum=0;
        for(int l=0;l<k;++l) sum+=float(A[i/n*k+l])*float(B[l*n+i%n]);
        float ref=fmaxf(0,sum);
        if(C[i]!=ref && ++bad<=3)printf("%d gpu=%g expected=%g\n",i,(double)C[i],ref);
    }
    printf("coop bad=%d/%d\n",bad,m*n);
    return bad?5:0;
}}
