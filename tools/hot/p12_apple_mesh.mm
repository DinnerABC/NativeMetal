#include "hot_device.h"
#include <sys/stat.h>
#include "HostTypes.h"
#undef constant
#include <cmath>
#include <cstring>
int main(int argc,char **argv) {
    @autoreleasepool {
        if(argc!=2) return 2;
        auto d=create_device(argv[1],nullptr);
        if(!d) return 3;
        Dl_info info{};
        struct stat want{},actual{};
        auto imp=class_getMethodImplementation(object_getClass(d),@selector(newCommandQueue));
        if(!imp || !dladdr((const void*)imp,&info) || !info.dli_fname ||
           stat(argv[1],&want) || stat(info.dli_fname,&actual) ||
           want.st_ino!=actual.st_ino || want.st_dev!=actual.st_dev) return 4;
        NSError *err=nil;
        auto lib=[d newLibraryWithURL:[NSURL fileURLWithPath:@"apple-mesh.metallib"] error:&err];
        auto c=[d newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&err];
        if(!lib || !c) { NSLog(@"library %@",err); return 5; }
        auto fn=[&](NSString *name) {
            auto f=[MTL4LibraryFunctionDescriptor new];
            f.name=name;
            f.library=lib;
            return f;
        };
        unsigned success=0;
        for(NSString *name in @[@"meshShaderMeshStageFunction",@"meshShaderMeshStageFunctionLines",@"meshShaderMeshStageFunctionPoints"]){
            auto p=[MTL4MeshRenderPipelineDescriptor new];
            p.objectFunctionDescriptor=fn(@"meshShaderObjectStageFunction");
            p.meshFunctionDescriptor=fn(name);
            p.fragmentFunctionDescriptor=fn(@"fragmentShader");
            p.payloadMemoryLength=16384;
            p.maxTotalThreadgroupsPerMeshGrid=8;
            p.rasterizationEnabled=YES;
            p.colorAttachments[0].pixelFormat=MTLPixelFormatRGBA8Unorm;
            p.colorAttachments[0].writeMask=MTLColorWriteMaskAll;
            err=nil;
            auto state=[c newRenderPipelineStateWithDescriptor:p compilerTaskOptions:nil error:&err];
            NSLog(@"Apple %@ pipeline=%d error=%@", name, state!=nil, err);
            if (state && [name isEqual:@"meshShaderMeshStageFunction"]) for (uint32_t lod=0; lod<3; ++lod) {
                auto q=[d newMTL4CommandQueue];
                auto rs=[d newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&err];
                auto ad=[MTL4ArgumentTableDescriptor new];
                ad.maxBufferBindCount=8;
                auto table=[d newArgumentTableWithDescriptor:ad error:&err];
                if(!q || !rs || !table) return 7;
                auto bind=[&](unsigned index,const void *src,size_t n) {
                    auto b=[d newBufferWithLength:4096 options:MTLResourceStorageModeShared];
                    if(!b || n>b.length) return false;
                    memcpy(b.contents,src,n);
                    [rs addAllocation:b];
                    [table setAddress:b.gpuAddress atIndex:index];
                    return true;
                };
                AAPLVertex v[9]={};
                v[0].position={-.5f,-.5f,.5f,1};
                v[1].position={.5f,-.5f,.5f,1};
                v[2].position={0,.5f,.5f,1};
                for(int j=0;j<9;j++){
                    v[j].position=v[j%3].position;
                    v[j].position.x *= 1.f-.25f*(j/3);
                    v[j].position.y *= 1.f-.25f*(j/3);
                    v[j].normal={0,0,1,0};
                }
                uint16_t idx[]={0,1,2};
                AAPLMeshInfo info{};
                info.vertexCount=3;
                info.lod1.vertexCount=3;
                info.lod1.primitiveCount=1;
                info.lod1.lastIndex=2;
                auto m=matrix_identity_float4x4;
                simd_float3 color={1,0,0};
                info.lod2=info.lod3=info.lod1;
                info.lod2.startVertexIndex=3;
                info.lod3.startVertexIndex=6;
                if(!bind(0,v,sizeof(v)) || !bind(1,idx,sizeof(idx)) || !bind(2,&info,sizeof(info)) ||
                   !bind(4,&m,sizeof(m)) || !bind(5,&m,sizeof(m)) || !bind(6,&color,sizeof(color)) ||
                   !bind(7,&lod,sizeof(lod))) return 8;
                auto td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                          width:64 height:64 mipmapped:NO];
                td.usage=MTLTextureUsageRenderTarget;
                td.storageMode=MTLStorageModePrivate;
                auto t=[d newTextureWithDescriptor:td];
                if(!t) return 9;
                [rs addAllocation:t]; [rs commit]; [q addResidencySet:rs];
                auto pass=[MTL4RenderPassDescriptor new];
                pass.colorAttachments[0].texture=t;
                pass.colorAttachments[0].clearColor=MTLClearColorMake(0,0,0,0);
                pass.colorAttachments[0].loadAction=MTLLoadActionClear;
                pass.colorAttachments[0].storeAction=MTLStoreActionStore;
                auto cb=[d newCommandBuffer];
                [cb beginCommandBufferWithAllocator:[d newCommandAllocator]];
                auto enc=[cb renderCommandEncoderWithDescriptor:pass];
                [enc setRenderPipelineState:state];
                [enc setArgumentTable:table atStages:MTLRenderStageObject];
                [enc drawMeshThreadgroups:MTLSizeMake(1,1,1) threadsPerObjectThreadgroup:MTLSizeMake(1,1,1)
                    threadsPerMeshThreadgroup:MTLSizeMake(126,1,1)];
                [enc endEncoding]; [cb endCommandBuffer];
                auto sem=dispatch_semaphore_create(0);
                auto opt=[MTL4CommitOptions new];
                __block NSError *fail=nil;
                [opt addFeedbackHandler:^(id<MTL4CommitFeedback> f){fail=f.error; dispatch_semaphore_signal(sem);}];
                [q commit:&cb count:1 options:opt];
                if(dispatch_semaphore_wait(sem,dispatch_time(DISPATCH_TIME_NOW,10LL*NSEC_PER_SEC)) || fail) {
                    NSLog(@"draw error %@",fail); return 10;
                }
                auto dst=[d newBufferWithLength:16384 options:MTLResourceStorageModeShared];
                auto copy=[[d newCommandQueue] commandBuffer];
                auto blit=[copy blitCommandEncoder];
                [blit copyFromTexture:t sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0)
                   sourceSize:MTLSizeMake(64,64,1) toBuffer:dst destinationOffset:0 destinationBytesPerRow:256
                   destinationBytesPerImage:16384];
                [blit endEncoding]; [copy commit]; [copy waitUntilCompleted];
                if(!dst.contents || copy.status!=MTLCommandBufferStatusCompleted) return 11;
                int covered=0,errors=0;
                for(int y=0;y<64;y++) for(int x=0;x<64;x++){
                    auto b=(uint8_t*)dst.contents+4*(64*y+x);
                    int top=16+4*lod;
                    bool inside=y>=top && y<64-top && fabs(x+.5-32)<(y+.5-top)*.5;
                    covered+=b[3]!=0;
                    if(inside ? (abs(b[0]-227)>1 || abs(b[1]-26)>1 || abs(b[2]-51)>1 || b[3]!=255)
                              : (b[0]||b[1]||b[2]||b[3])) errors++;
                }
                printf("Apple mesh LOD%u covered=%d pixel_errors=%d/4096 center=%08x corner=%08x\n",
                       lod,covered,errors,((unsigned*)dst.contents)[32*64+32],((unsigned*)dst.contents)[0]);
                if(errors) return 12;
            }
            success += state!=nil;
        }
        return success==3?0:6;
    }
}
