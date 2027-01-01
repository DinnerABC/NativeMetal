#include <initializer_list>
// Exercise the unmodified shaders from Apple's Drawing a triangle with Metal 4.
#include "hot_device.h"
#include "ShaderTypes.h"
#include <cstring>
#include <cmath>
#define REQUIRE(x) do { if (!(x)) { NSLog(@"P11 failure %d %@",__LINE__,err); return 1; } } while (0)

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc != 2) return 2;
        NSError *err = nil;
        auto d = create_device(argv[1], nullptr);
        auto q = [d newMTL4CommandQueue];
        auto lib = [d newLibraryWithURL:[NSURL fileURLWithPath:@"triangle.metallib"] error:&err];
        auto compiler = [d newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&err];
        auto vs = [MTL4LibraryFunctionDescriptor new], fs = [MTL4LibraryFunctionDescriptor new];
        vs.library = fs.library = lib;
        vs.name = @"vertexShader";
        fs.name = @"fragmentShader";
        bool msaa = getenv("NM_P20_MSAA") != nullptr;
        bool depth=getenv("NM_P37_DEPTH"), stencil=getenv("NM_P37_STENCIL");
        bool overlap=depth || stencil;
        bool layered = getenv("NM_P36_LAYERED") != nullptr;
        auto desc = [MTL4RenderPipelineDescriptor new];
        if (layered) desc.maxVertexAmplificationCount=2;
        if (layered) {
            desc.options=[MTL4PipelineOptions new];
            desc.options.shaderReflection=MTL4ShaderReflectionBindingInfo|MTL4ShaderReflectionBufferTypeInfo;
        }
        desc.rasterSampleCount = msaa ? 4 : 1;
        desc.vertexFunctionDescriptor = vs;
        desc.fragmentFunctionDescriptor = fs;
        desc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
        auto pso = [compiler newRenderPipelineStateWithDescriptor:desc compilerTaskOptions:nil error:&err];
        REQUIRE(d && q && lib && pso);
        if (layered) {
            unsigned mask=0;
            for (id<MTLBinding> binding in pso.reflection.vertexBindings) {
                if (binding.type!=MTLBindingTypeBuffer) continue;
                id<MTLBufferBinding> b=(id<MTLBufferBinding>)binding;
                printf("vertex index=%lu alignment=%lu data=%lu element=%lu\n",b.index,b.bufferAlignment,b.bufferDataType,b.bufferPointerType.elementType);
                REQUIRE(b.index<2 && b.bufferAlignment>=4);
                mask|=1u<<b.index;
            }
            REQUIRE(mask==3);
        }
        auto rp = [MTL4RenderPassDescriptor new];
        auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                    width:256 height:256 mipmapped:NO];
        td.usage = MTLTextureUsageRenderTarget;
        td.storageMode = MTLStorageModePrivate;
        if (layered) {
            td.textureType=MTLTextureType2DArray;
            td.arrayLength=2;
            rp.renderTargetArrayLength=2;
            float full=1, half=.5f;
            auto layer=[](float *rate) {
                return [[MTLRasterizationRateLayerDescriptor alloc] initWithSampleCount:MTLSizeMake(1,1,1)
                    horizontal:rate vertical:rate];
            };
            auto md=[MTLRasterizationRateMapDescriptor rasterizationRateMapDescriptorWithScreenSize:MTLSizeMake(256,256,1) layer:layer(&full)];
            [md setLayer:layer(&half) atIndex:1];
            rp.rasterizationRateMap=[d newRasterizationRateMapWithDescriptor:md];
            REQUIRE(rp.rasterizationRateMap.layerCount==2 && [rp.rasterizationRateMap physicalSizeForLayer:1].width<256);
        }
        auto tex = [d newTextureWithDescriptor:td];
        rp.colorAttachments[0].texture = tex;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        auto rs = [d newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&err];
        auto size = [d newBufferWithLength:256 options:MTLResourceStorageModeShared];
        REQUIRE(tex && size && rs);
        *(simd_uint2 *)size.contents = {256,256};
        if (msaa) {
            td.textureType = MTLTextureType2DMultisample;
            td.sampleCount = 4;
            bool transient = getenv("NM_P28_TRANSIENT") != nullptr;
            if (transient) td.storageMode = MTLStorageModeMemoryless;
            auto samples = [d newTextureWithDescriptor:td];
            REQUIRE(samples && (!transient || samples.storageMode == MTLStorageModeMemoryless));
            if (transient) puts("explicit memoryless MSAA with private spill");
            [rs addAllocation:samples];
            rp.colorAttachments[0].texture = samples;
            rp.colorAttachments[0].resolveTexture = tex;
            rp.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
        }
        id<MTLDepthStencilState> ds=nil;
        if (overlap) {
            td.storageMode=MTLStorageModeMemoryless;
            td.pixelFormat=depth && stencil ? MTLPixelFormatDepth32Float_Stencil8 : depth ? MTLPixelFormatDepth32Float : MTLPixelFormatStencil8;
            auto transient=[d newTextureWithDescriptor:td];
            REQUIRE(transient && transient.storageMode==MTLStorageModeMemoryless);
            [rs addAllocation:transient];
            auto state=[MTLDepthStencilDescriptor new];
            if (depth) {
                rp.depthAttachment.texture=transient;
                rp.depthAttachment.loadAction=MTLLoadActionClear;
                rp.depthAttachment.clearDepth=1;
                rp.depthAttachment.storeAction=MTLStoreActionDontCare;
                state.depthCompareFunction=MTLCompareFunctionLess;
                state.depthWriteEnabled=YES;
            }
            if (stencil) {
                rp.stencilAttachment.texture=transient;
                rp.stencilAttachment.loadAction=MTLLoadActionClear;
                rp.stencilAttachment.clearStencil=0;
                rp.stencilAttachment.storeAction=MTLStoreActionDontCare;
                auto sd=[MTLStencilDescriptor new];
                sd.stencilCompareFunction=MTLCompareFunctionEqual;
                sd.depthStencilPassOperation=MTLStencilOperationIncrementClamp;
                state.frontFaceStencil=state.backFaceStencil=sd;
            }
            ds=[d newDepthStencilStateWithDescriptor:state];
            REQUIRE(ds);
        }
        [rs addAllocation:tex];
        [rs addAllocation:size];
        auto ad = [MTL4ArgumentTableDescriptor new];
        ad.maxBufferBindCount = 2;
        id<MTL4ArgumentTable> tables[3];
        for (int i=0; i<3; i++) {
            float x = overlap ? 0 : (i-1)*80;
            VertexData verts[] = {{{x-32,-80},{1,0,0,1}},{{x+32,-80},{0,1,0,1}},{{x,80},{0,0,1,1}}};
            if (overlap) for (auto &v:verts) v=VertexData{v.position,{float(i==0),float(i==1),float(i==2),1}};
            auto vb = [d newBufferWithBytes:verts length:sizeof(verts) options:MTLResourceStorageModeShared];
            tables[i] = [d newArgumentTableWithDescriptor:ad error:&err];
            REQUIRE(vb && tables[i]);
            [rs addAllocation:vb];
            [tables[i] setAddress:vb.gpuAddress atIndex:0];
            [tables[i] setAddress:size.gpuAddress atIndex:1];
        }
        const uint16_t indices[]={0,1,2};
        id<MTLBuffer> ib=nil;
        if (layered && getenv("NM_P55_INDEXED")) {
            ib=[d newBufferWithBytes:indices length:sizeof(indices) options:MTLResourceStorageModeShared];
            REQUIRE(ib);
            [rs addAllocation:ib];
        }
        [rs commit];
        [q addResidencySet:rs];
        NSData *reference = nil;
        for (int count : {1,3}) {
            if (layered && count>1) break;
            id<MTL4CommandBuffer> batch[3];
            for (int i=0; i<count; i++) {
                auto cb = [d newCommandBuffer];
                batch[i] = cb;
                [cb beginCommandBufferWithAllocator:[d newCommandAllocator]];
                auto flags = (MTL4RenderEncoderOptions)((i ? MTL4RenderEncoderOptionResuming : 0) |
                    (i+1<count ? MTL4RenderEncoderOptionSuspending : 0));
                auto enc = [cb renderCommandEncoderWithDescriptor:rp options:flags];
                REQUIRE(enc);
                [enc setRenderPipelineState:pso];
                if (ds) [enc setDepthStencilState:ds];
                if (layered) {
                    MTLVertexAmplificationViewMapping views[2]={};
                    views[1].renderTargetArrayIndexOffset=1;
                    [enc setVertexAmplificationCount:2 viewMappings:views];
                }
                for (int j=0; j<3; j++) if (count==1 || j==i) {
                    [enc setArgumentTable:tables[j] atStages:MTLRenderStageVertex];
                    if (ib) [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:3
                        indexType:MTLIndexTypeUInt16 indexBuffer:ib.gpuAddress indexBufferLength:ib.length];
                    else [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                }
                [enc endEncoding];
                [cb endCommandBuffer];
            }
            auto sem = dispatch_semaphore_create(0);
            auto opts = [MTL4CommitOptions new];
            __block NSError *failure = nil;
            [opts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) { failure=fb.error; dispatch_semaphore_signal(sem); }];
            [q commit:batch count:count options:opts];
            REQUIRE(!dispatch_semaphore_wait(sem,dispatch_time(DISPATCH_TIME_NOW,10LL*NSEC_PER_SEC)));
            err = failure;
            REQUIRE(!failure);
            for (unsigned slice=0;slice<(layered?2:1);slice++) {
            auto buf = [d newBufferWithLength:256*256*4 options:MTLResourceStorageModeShared];
            auto copy = [[d newCommandQueue] commandBuffer];
            auto blit = [copy blitCommandEncoder];
            [blit copyFromTexture:tex sourceSlice:slice sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0)
                sourceSize:MTLSizeMake(256,256,1) toBuffer:buf destinationOffset:0
                destinationBytesPerRow:1024 destinationBytesPerImage:buf.length];
            [blit endEncoding];
            [copy commit];
            [copy waitUntilCompleted];
            REQUIRE(buf.contents && copy.status==MTLCommandBufferStatusCompleted);
            auto data = [NSData dataWithBytes:buf.contents length:buf.length];
            int covered[3] = {};
            for (int k=0; k<65536; k++)
                if (((uint32_t*)buf.contents)[k]&0xffffff) covered[(k%256)*3/256]++;
            printf("passes=%d coverage=%d/%d/%d\n",count,covered[0],covered[1],covered[2]);
            if (layered) {
                int pixels=covered[0]+covered[1]+covered[2];
                auto map=rp.rasterizationRateMap;
                auto sz=[map physicalSizeForLayer:slice];
                unsigned bad=0,edge=0;
                for (unsigned y=0;y<256;y++) for (unsigned x=0;x<256;x++) {
                    bool got=(((uint32_t*)buf.contents)[y*256+x]&0xffffff)!=0;
                    if (x>=sz.width || y>=sz.height) { bad+=got; continue; }
                    auto v=[map mapPhysicalToScreenCoordinates:MTLCoordinate2D{x+.5f,y+.5f} forLayer:slice];
                    float dx=fminf(fabsf(v.x-48),fminf(fabsf(v.x-128),fabsf(v.x-208)));
                    float margin=fminf(208-v.y,fminf(v.y-48,(v.y-48)*.2f-dx));
                    if (fabsf(margin)<.01f) { ++edge; continue; }
                    bad+=got!=(margin>0);
                }
                printf("mapped slice=%u width=%lu pixels=%d errors=%u boundary=%u\n",slice,sz.width,pixels,bad,edge);
                REQUIRE(!bad && edge<512 && pixels>0);
                continue;
            }
            if (overlap) {
                REQUIRE(covered[1]>4000 && ((uint32_t*)buf.contents)[128*256+128]==0xffff0000u);
            } else REQUIRE(covered[0]>4000 && covered[1]>4000 && covered[2]>4000);
            if (reference) REQUIRE([reference isEqual:data]);
            reference = data;
            }
        }
        if (layered) { puts("PASS Apple mapped slices"); return 0; }
        puts("PASS Apple triangle single vs suspended/resumed 65536 pixels");
    }
}
