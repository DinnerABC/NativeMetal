// SPDX-License-Identifier: BSD-2-Clause-Patent
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstring>

int main(int argc,char **argv) { @autoreleasepool {
    if(argc<3) return 2;
    bool native=!strcmp(argv[1],"native");
    bool modern=native||!strcmp(argv[1],"metal4");
    NSError *err=nil;
    auto d=MTLCreateSystemDefaultDevice();
    auto lib=[d newLibraryWithURL:[NSURL fileURLWithPath:@"light.metallib"] error:&err];
    NSLog(@"%@ %@ %@",d.name,lib.functionNames,err);
    if(!lib || (modern && ![d supportsFamily:MTLGPUFamilyMetal4])) return 3;
    auto q=[d newCommandQueue];
    id<MTL4CommandQueue> q4=modern?[d newMTL4CommandQueue]:nil;
    id<MTL4Compiler> compiler=native?[d newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&err]:nil;
    if(native&&!compiler){NSLog(@"compiler %@",err); return 9;}
    id<MTLTexture> normals=nil, material=nil, hdr=nil;
    int failures=0;
    for(int i=2;i<argc;i++) @autoreleasepool {
        NSString *name=[NSString stringWithUTF8String:argv[i]];
        NSLog(@"start %@",name);
        bool mrt=[name isEqual:@"gbuffer"], cloth=[name isEqual:@"cloth"];
        bool bloom=[name isEqual:@"bloom"], feedback=[name isEqual:@"feedback"];
        if((cloth&&(!normals||!material))||(bloom&&!hdr)) return 10;
        bool cube=[name hasPrefix:@"ibl"], shadow=[name isEqual:@"shadow"], srgb=[name isEqual:@"srgb"];
        bool bc=[name isEqual:@"bc5"], indirect=[name isEqual:@"indirect"];
        bool map=shadow||bc||srgb||cube||[name isEqual:@"sampleMap"]||[name isEqual:@"normalMap"];
        auto pd=[MTLRenderPipelineDescriptor new];
        pd.vertexFunction=[lib newFunctionWithName:@"tri"];
        pd.fragmentFunction=[lib newFunctionWithName:bc||srgb?@"sampleMap":name];
        pd.colorAttachments[0].pixelFormat=MTLPixelFormatRGBA16Float;
        if(mrt) pd.colorAttachments[1].pixelFormat=MTLPixelFormatRGBA16Float;
        id<MTLRenderPipelineState> p=nil;
        if(native){
            auto desc=[MTL4RenderPipelineDescriptor new];
            auto vs=[MTL4LibraryFunctionDescriptor new], fs=[MTL4LibraryFunctionDescriptor new];
            vs.library=lib; vs.name=pd.vertexFunction.name;
            fs.library=lib; fs.name=pd.fragmentFunction.name;
            desc.vertexFunctionDescriptor=vs; desc.fragmentFunctionDescriptor=fs;
            desc.colorAttachments[0].pixelFormat=MTLPixelFormatRGBA16Float;
            if(mrt) desc.colorAttachments[1].pixelFormat=MTLPixelFormatRGBA16Float;
            p=[compiler newRenderPipelineStateWithDescriptor:desc compilerTaskOptions:nil error:&err];
        }else p=[d newRenderPipelineStateWithDescriptor:pd error:&err];
        if(!p){NSLog(@"pipeline %@",err); failures++; continue;}
        auto td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:32 height:32 mipmapped:NO];
        td.storageMode=MTLStorageModeShared;
        td.usage=MTLTextureUsageRenderTarget|MTLTextureUsageShaderRead;
        auto dst=[d newTextureWithDescriptor:td];
        __attribute__((objc_precise_lifetime)) id<MTLTexture> tex=nil;
        __attribute__((objc_precise_lifetime)) id<MTLBuffer> buf=nil,mat=nil;
        if(map||indirect){
            auto fmt=shadow?MTLPixelFormatDepth32Float:bc?MTLPixelFormatBC5_RGUnorm:srgb?MTLPixelFormatRGBA8Unorm_sRGB:MTLPixelFormatRGBA8Unorm;
            auto src=cube?[MTLTextureDescriptor textureCubeDescriptorWithPixelFormat:fmt size:8 mipmapped:YES]:
                [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:8 height:8 mipmapped:NO];
            src.usage=MTLTextureUsageShaderRead;
            src.storageMode=MTLStorageModeShared;
            tex=[d newTextureWithDescriptor:src];
            if(!tex) {failures++; continue;}
            for(int f=0;f<(cube?6:1);f++) for(int l=0;l<(cube?2:1);l++){
                alignas(float) unsigned char data[256]={};
                int w=8>>l;
                for(int k=0;k<w*w;k++){
                    data[4*k]=cube?f*40:k*4; data[4*k+1]=cube?l*255:255-k*3;
                    data[4*k+2]=63; data[4*k+3]=255;
                }
                if(shadow) for(int j=0;j<64;j++){float z=(j/8+.5f)/8;memcpy(data+4*j,&z,4);}
                if(bc) for(int j=0;j<8;j++) {memset(data+j*8,0,8);data[j*8]=32+j*27;}
                [tex replaceRegion:MTLRegionMake2D(0,0,w,w) mipmapLevel:l slice:f withBytes:data bytesPerRow:bc?32:w*4 bytesPerImage:0];
            }
        }
        if(indirect||[name isEqual:@"bones"]){
            float m[12]={0,1,0,0,-1,0,0,0,0,0,1,0};
            buf=mat=[d newBufferWithBytes:m length:sizeof(m) options:MTLResourceStorageModeShared];
            if(indirect){
                auto ae=[pd.fragmentFunction newArgumentEncoderWithBufferIndex:0];
                if(!ae.encodedLength){failures++;continue;}
                buf=[d newBufferWithLength:ae.encodedLength options:MTLResourceStorageModeShared];
                [ae setArgumentBuffer:buf offset:0];
                [ae setTexture:tex atIndex:0];
                [ae setBuffer:mat offset:0 atIndex:1];
            }
        }
        if(mrt){normals=dst;material=[d newTextureWithDescriptor:td];}
        if(cloth){tex=normals;hdr=dst;}
        if(bloom) tex=hdr;
        map=map||cloth||bloom;
        if(!dst||(mrt&&!material)) return 4;
        if(modern){
            auto desc=[MTL4ArgumentTableDescriptor new];
            desc.maxBufferBindCount=1;desc.maxTextureBindCount=2;
            __attribute__((objc_precise_lifetime)) id<MTL4ArgumentTable> tab=[d newArgumentTableWithDescriptor:desc error:&err];
            __attribute__((objc_precise_lifetime)) id<MTLResidencySet> rs=[d newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&err];
            auto cb=[d newCommandBuffer];
            __attribute__((objc_precise_lifetime)) id<MTL4CommandAllocator> alloc=[d newCommandAllocator];
            if(!tab||!rs||!cb||!alloc||!q4) return 5;
            [rs addAllocation:dst];
            if(mat) [rs addAllocation:mat];
            if(tex) [rs addAllocation:tex];
            if(buf){if(indirect)[rs addAllocation:buf];[tab setAddress:buf.gpuAddress atIndex:0];}
            if(map) [tab setTexture:tex.gpuResourceID atIndex:0];
            if(mrt||cloth) [rs addAllocation:material];
            if(cloth) [tab setTexture:material.gpuResourceID atIndex:1];
            [rs commit];
            [cb beginCommandBufferWithAllocator:alloc];
            [cb useResidencySet:rs];
            auto rp=[MTL4RenderPassDescriptor new];
            rp.colorAttachments[0].texture=dst;
            rp.colorAttachments[0].loadAction=MTLLoadActionClear;
            rp.colorAttachments[0].storeAction=MTLStoreActionStore;
            if(mrt){
                rp.colorAttachments[1].texture=material;
                rp.colorAttachments[1].loadAction=MTLLoadActionClear;
                rp.colorAttachments[1].storeAction=MTLStoreActionStore;
            }
            auto e=[cb renderCommandEncoderWithDescriptor:rp];
            [e setRenderPipelineState:p];
            if(map||buf) [e setArgumentTable:tab atStages:MTLRenderStageFragment];
            [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            if(feedback) [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [e endEncoding];
            [cb endCommandBuffer];
            auto done=dispatch_semaphore_create(0);
            __block bool failed=false;
            auto op=[MTL4CommitOptions new];
            [op addFeedbackHandler:^(id<MTL4CommitFeedback> fb){
                if(fb.error){NSLog(@"%@",fb.error);failed=true;}
                dispatch_semaphore_signal(done);
            }];
            const id<MTL4CommandBuffer> list[]={cb};
            [q4 commit:list count:1 options:op];
            if(dispatch_semaphore_wait(done,dispatch_time(DISPATCH_TIME_NOW,5LL*NSEC_PER_SEC))||failed) return 6;
        }else{
            auto cb=[q commandBuffer];
            auto rp=[MTLRenderPassDescriptor renderPassDescriptor];
            rp.colorAttachments[0].texture=dst;
            rp.colorAttachments[0].loadAction=MTLLoadActionClear;
            rp.colorAttachments[0].storeAction=MTLStoreActionStore;
            if(mrt){
                rp.colorAttachments[1].texture=material;
                rp.colorAttachments[1].loadAction=MTLLoadActionClear;
                rp.colorAttachments[1].storeAction=MTLStoreActionStore;
            }
            auto e=[cb renderCommandEncoderWithDescriptor:rp];
            [e setRenderPipelineState:p];
            if(buf) [e setFragmentBuffer:buf offset:0 atIndex:0];
            if(map) [e setFragmentTexture:tex atIndex:0];
            if(cloth) [e setFragmentTexture:material atIndex:1];
            if(indirect) for(id<MTLResource> r in @[mat,tex])
                [e useResource:r usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
            [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            if(feedback) [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [e endEncoding];[cb commit];[cb waitUntilCompleted];
            if(cb.status!=MTLCommandBufferStatusCompleted){NSLog(@"%@",cb.error);return 7;}
        }
        unsigned char pixels[8192];
        [dst getBytes:pixels bytesPerRow:256 fromRegion:MTLRegionMake2D(0,0,32,32) mipmapLevel:0];
        if(mrt){
            unsigned char second[8192];
            [material getBytes:second bytesPerRow:256 fromRegion:MTLRegionMake2D(0,0,32,32) mipmapLevel:0];
            if(![[NSData dataWithBytes:second length:sizeof second] writeToFile:
                 [NSString stringWithFormat:@"%s-material.raw",argv[1]] atomically:YES]) return 8;
        }
        NSString *file=[NSString stringWithFormat:@"%s-%@.raw",argv[1],name];
        if(![[NSData dataWithBytes:pixels length:sizeof pixels] writeToFile:file atomically:YES]) return 8;
    }
    return failures?1:0;
}}
