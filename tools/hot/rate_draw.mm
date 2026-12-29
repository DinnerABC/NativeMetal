#define main oldmain
#include "ml_order.mm"
#undef main
@interface NSObject (DrawTest)
- (id<MTLBuffer>)storage;
@end
int main(int argc,char **argv) { @autoreleasepool {
    setbuf(stdout,nullptr);
    void *dl=nullptr;
    auto d=create_device(argc>1?argv[1]:nullptr,&dl);
    float x[]={0.5f,1},y[]={1,0.5f};
    auto layer=[[MTLRasterizationRateLayerDescriptor alloc] initWithSampleCount:MTLSizeMake(2,2,1) horizontal:x vertical:y];
    auto desc=[MTLRasterizationRateMapDescriptor rasterizationRateMapDescriptorWithScreenSize:MTLSizeMake(512,512,1) layer:layer];
    auto map=[d newRasterizationRateMapWithDescriptor:desc];
    if(!map) return 1;
    auto size=[map physicalSizeForLayer:0];
    auto p=[map mapScreenToPhysicalCoordinates:MTLCoordinate2D{384,128} forLayer:0];
    auto q=[map mapPhysicalToScreenCoordinates:p forLayer:0];
    auto bytes=map.parameterBufferSizeAndAlign;
    auto params=[d newBufferWithLength:bytes.size options:0];
    [map copyParameterDataToBuffer:params offset:0];
    printf("rate %lu %lu map=%g,%g inverse=%g,%g bytes=%lu\n",size.width,size.height,p.x,p.y,q.x,q.y,bytes.size);
    if(fabsf(q.x-384)>1 || fabsf(q.y-128)>1) return 2;
    if(argc==1) return 0;
    if(bytes.size!=2072||((float *)params.contents)[3]!=128||p.x!=256||p.y!=128) return 3;
    NSError *err=nil;
    auto lib=[d newLibraryWithURL:[NSURL fileURLWithPath:@"libs/43-0.metallib"] error:&err];
    auto fn=[lib newFunctionWithName:@"cullMeshesAndEncodeCommands"];
    auto ps=[d newComputePipelineStateWithFunction:fn error:&err];
    if(!ps) {NSLog(@"%@",err);return 4;}
    auto cfg=[MTLIndirectCommandBufferDescriptor new];
    cfg.commandTypes=MTLIndirectCommandTypeDraw;
    cfg.inheritBuffers=NO; cfg.inheritPipelineState=YES; cfg.maxVertexBufferBindCount=3; cfg.maxFragmentBufferBindCount=0;
    auto icb=[d newIndirectCommandBufferWithDescriptor:cfg maxCommandCount:2 options:0];
    auto enc=[fn newArgumentEncoderWithBufferIndex:3];
    if(!icb) return 5;
    if(!enc) return 10;
    id<MTLBuffer> b[4];
    for(int i=0;i<4;++i) b[i]=[d newBufferWithLength:4096 options:0];
    [enc setArgumentBuffer:b[3] offset:0];
    [enc setIndirectCommandBuffer:icb atIndex:0];
    auto storage=[(NSObject *)icb storage];
    if(*(uint64_t *)b[3].contents!=storage.gpuAddress) return 6;
    float frame[]={0,0,1,1};
    struct Obj {float x,y,r; uint32_t count,start;} objs[]={{100,0,1,6,3},{0,0,1,9,6}};
    memcpy(b[0].contents,frame,sizeof(frame));
    memcpy(b[1].contents,objs,sizeof(objs));
    auto queue=[d newCommandQueue];
    auto cb=[queue commandBuffer]; auto e=[cb computeCommandEncoder];
    [e setComputePipelineState:ps];
    for(int i=0;i<4;++i) [e setBuffer:b[i] offset:0 atIndex:i];
    [e useResource:icb usage:MTLResourceUsageWrite];
    [e dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(2,1,1)];
    [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
    if(cb.status!=MTLCommandBufferStatusCompleted) return 7;
    uint32_t *r=(uint32_t *)storage.contents+32;
    uint64_t *v=(uint64_t *)(r+4);
    printf("draw culled=%u args=%u,%u,%u,%u bindings=%d,%d,%d\n",r[-16],r[0],r[1],r[2],r[3],
        v[0]==b[2].gpuAddress,v[1]==b[1].gpuAddress,v[2]==b[0].gpuAddress);
    if(r[-16]||r[0]!=9||r[1]!=1||r[2]!=6||r[3]!=1) return 8;
    for(int i=0;i<3;++i) if(v[i]!=b[2-i].gpuAddress) return 9;
    [icb resetWithRange:NSMakeRange(1,1)];
    return r[0]!=0;
}}
