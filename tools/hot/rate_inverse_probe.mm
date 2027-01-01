// SPDX-License-Identifier: BSD-2-Clause-Patent
#include "hot_device.h"
#include <cmath>
#include <vector>
#include <sys/stat.h>
#define CHECK(x) do { if (!(x)) { fprintf(stderr,"FAIL %d %s\n",__LINE__,#x); return 1; } } while (0)
int main(int argc,char **argv) {
    @autoreleasepool {
        CHECK(argc==2);
        setenv("NM_V2_TEST_ENCODERS","1",1);
        void *dl=nullptr;
        auto d=create_device(argv[1],&dl);
        CHECK(d && dl);
        Dl_info info{};
        struct stat expected{},actual{};
        auto imp=class_getMethodImplementation(object_getClass(d),@selector(newCommandQueue));
        CHECK(imp && dladdr((const void *)imp,&info) && info.dli_fname);
        CHECK(!stat(argv[1],&expected) && !stat(info.dli_fname,&actual));
        CHECK(expected.st_dev==actual.st_dev && expected.st_ino==actual.st_ino);
        NSError *err=nil;
        auto lib=[d newLibraryWithURL:[NSURL fileURLWithPath:@"p6.metallib"] error:&err];
        CHECK(lib);
        for (unsigned index : {0u,1u,2u}) for (bool inverse : {true,false}) {
        auto ps=[d newComputePipelineStateWithFunction:[lib newFunctionWithName:index==2?(inverse?@"inverseRateDynamic":@"forwardRateDynamic"):index?(inverse?@"inverseRateSecond":@"forwardRateSecond"):(inverse?@"inverseRate":@"forwardRate")] error:&err];
        if (!ps) NSLog(@"%@",err);
        CHECK(ps);
        auto q=[d newCommandQueue];
        const float rates[]={.3f,.55f,1.f,.8f,.4f};
        for (unsigned width : {17u,512u,1024u,1920u,8192u,16384u}) {
            if (index==2 && width!=1920) continue;
            auto layer=[[MTLRasterizationRateLayerDescriptor alloc] initWithSampleCount:MTLSizeMake(5,5,1)
                                              horizontal:rates vertical:rates];
            auto desc=[MTLRasterizationRateMapDescriptor
                rasterizationRateMapDescriptorWithScreenSize:MTLSizeMake(width,width/2+7,1) layer:layer];
            if (index) {
                const float rates2[]={1.f,.4f,.5f};
                [desc setLayer:[[MTLRasterizationRateLayerDescriptor alloc] initWithSampleCount:MTLSizeMake(3,3,1)
                    horizontal:rates2 vertical:rates2] atIndex:1];
            }
            auto map=[d newRasterizationRateMapWithDescriptor:desc];
            CHECK(map && map.layerCount==(index?2:1));
            auto size=[map physicalSizeForLayer:(index?1:0)];
            if (!inverse) size=map.screenSize;
            auto params=[d newBufferWithLength:map.parameterBufferSizeAndAlign.size options:MTLResourceStorageModeShared];
            CHECK(params);
            [map copyParameterDataToBuffer:params offset:0];
            if (index==2 && !inverse) {
                auto pd=[MTLRenderPipelineDescriptor new];
                pd.vertexFunction=[lib newFunctionWithName:@"rateTriangle"];
                pd.fragmentFunction=[lib newFunctionWithName:@"ratePair"];
                pd.colorAttachments[0].pixelFormat=MTLPixelFormatRGBA32Float;
                auto raster=[d newRenderPipelineStateWithDescriptor:pd error:&err];
                if (!raster) NSLog(@"%@",err);
                CHECK(raster);
                auto td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float
                    width:128 height:32 mipmapped:NO];
                td.usage=MTLTextureUsageRenderTarget;
                td.storageMode=MTLStorageModePrivate;
                auto tex=[d newTextureWithDescriptor:td];
                auto rb=[d newBufferWithLength:128*32*16 options:MTLResourceStorageModeShared];
                CHECK(tex && rb.contents);
                auto rp=[MTLRenderPassDescriptor renderPassDescriptor];
                rp.colorAttachments[0].texture=tex;
                rp.colorAttachments[0].loadAction=MTLLoadActionClear;
                rp.colorAttachments[0].storeAction=MTLStoreActionStore;
                auto frame=[q commandBuffer];
                auto e=[frame renderCommandEncoderWithDescriptor:rp];
                [e setRenderPipelineState:raster];
                [e setFragmentBuffer:params offset:0 atIndex:0];
                [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                [e endEncoding];
                auto bl=[frame blitCommandEncoder];
                [bl copyFromTexture:tex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0)
                    sourceSize:MTLSizeMake(128,32,1) toBuffer:rb destinationOffset:0
                    destinationBytesPerRow:2048 destinationBytesPerImage:rb.length];
                [bl endEncoding];
                __block unsigned sequence=0;
                auto done=dispatch_semaphore_create(0);
                [frame addCompletedHandler:^(id<MTLCommandBuffer> cb) {
                    sequence=1;
                    [cb addCompletedHandler:^(id<MTLCommandBuffer>){
                        sequence=sequence*10+3;
                        dispatch_semaphore_signal(done);
                    }];
                }];
                [frame addCompletedHandler:^(id<MTLCommandBuffer>){sequence=sequence*10+2;}];
                [frame commit];
                CHECK(!dispatch_semaphore_wait(done,dispatch_time(DISPATCH_TIME_NOW,10LL*NSEC_PER_SEC)));
                CHECK(sequence==123 && frame.status==MTLCommandBufferStatusCompleted);
                float worst=0;
                for (unsigned y=0;y<32;y++) for (unsigned x=0;x<128;x++) {
                    auto got=(float*)rb.contents+4*(128*y+x);
                    auto ref=[map mapScreenToPhysicalCoordinates:MTLCoordinate2D{float(x%64*29),float(y*29)} forLayer:x/64];
                    CHECK(std::isfinite(got[0]) && std::isfinite(got[1]) && got[2]==float(x/64) && got[3]==1);
                    worst=fmaxf(worst,fmaxf(fabsf(got[0]-ref.x),fabsf(got[1]-ref.y)));
                }
                printf("fragment dual decoder 4096 pixels max_error=%g callback_order=%u\n",worst,sequence);
                CHECK(worst<.001f);
            }
            std::vector<MTLCoordinate2D> points;
            for (int i=-2; i<=(int)size.width*2+2; ++i)
                points.push_back({i*.5f,(float)size.height-i*.5f});
            while (points.size()%32) points.push_back({(float)size.width,(float)size.height});
            size_t bytes=points.size()*sizeof(MTLCoordinate2D);
            auto src=[d newBufferWithBytes:points.data() length:bytes options:MTLResourceStorageModeShared];
            auto dst=[d newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            CHECK(src && dst);
            memset(dst.contents,0xff,bytes);
            auto cb=[q commandBuffer];
            auto e=[cb computeCommandEncoder];
            [e setComputePipelineState:ps];
            [e setBuffer:params offset:0 atIndex:0];
            [e setBuffer:src offset:0 atIndex:1];
            [e setBuffer:dst offset:0 atIndex:2];
            [e dispatchThreadgroups:MTLSizeMake(points.size()/32,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
            [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
            CHECK(cb.status==MTLCommandBufferStatusCompleted);
            float worst=0;
            for (size_t i=0;i<points.size();++i) {
                NSUInteger selected=index==2 ? i%2 : index;
                auto ref=inverse?[map mapPhysicalToScreenCoordinates:points[i] forLayer:selected]:[map mapScreenToPhysicalCoordinates:points[i] forLayer:selected];
                auto got=((MTLCoordinate2D*)dst.contents)[i];
                CHECK(std::isfinite(got.x) && std::isfinite(got.y));
                worst=fmaxf(worst,fmaxf(fabsf(ref.x-got.x),fabsf(ref.y-got.y)));
            }
            printf("layer=%u %s width=%u points=%zu max_error=%g\n",index,inverse?"inverse":"forward",width,points.size(),worst);
            CHECK(worst<.001f);
        }
        }
    }
    return 0;
}
