// SPDX-License-Identifier: BSD-2-Clause-Patent
#import "hot_device.h"
#include <chrono>
#include <sys/stat.h>
#include <unistd.h>
#include <initializer_list>
#include "p6_tensor.h"

#define CHECK(x) do { if (!(x)) { fprintf(stderr,"FAIL %d %s %s\n",__LINE__,#x, \
    err.localizedDescription.UTF8String ?: ""); return 1; } } while (0)

static bool finish(id<MTLCommandBuffer> cb) {
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) NSLog(@"%@",cb.error);
    return cb.status == MTLCommandBufferStatusCompleted && !cb.error;
}

static int numeric(id<MTLDevice> dev, id<MTLLibrary> lib) {
    NSError *err = nil;
    auto queue = [dev newCommandQueue];
    auto data = [dev newBufferWithLength:1024 options:MTLResourceStorageModeShared];
    auto total = [dev newBufferWithLength:8 options:MTLResourceStorageModeShared];
    CHECK(queue && data.contents && total.contents);
    for (NSString *name in @[@"count64", @"mat16", @"mat32"]) {
        auto ps = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&err];
        CHECK(ps);
        bool atomic = [name isEqual:@"count64"], half = [name isEqual:@"mat16"];
        memset(data.contents,0,data.length);
        memset(total.contents,0,total.length);
        auto value = [](int i) { return (i*7+i/8*3+i/64)%9 - 4; };
        if (!atomic) for (int i=0;i<192;++i) {
            if (half) ((__fp16 *)data.contents)[i] = value(i);
            else ((float *)data.contents)[i] = value(i);
        }
        auto cb = [queue commandBuffer];
        auto enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ps];
        [enc setBuffer:data offset:0 atIndex:0];
        if (atomic) [enc setBuffer:total offset:0 atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(atomic ? 128 : 1,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        [enc endEncoding];
        CHECK(finish(cb));
        if (atomic) {
            auto sum = *(uint64_t *)total.contents;
            printf("atomic tickets=%u max64=%llu\n",*(uint32_t *)data.contents,(unsigned long long)sum);
            CHECK(*(uint32_t *)data.contents == 4096 && sum == 4096ull*0x100000001ull);
        } else {
            int errors=0;
            for (int i=0;i<64;++i) {
                int ref=value(128+i);
                for (int k=0;k<8;++k) ref+=value(i/8*8+k)*value(64+8*k+i%8);
                float got=half ? ((__fp16 *)data.contents)[192+i] : ((float *)data.contents)[192+i];
                errors+=got!=ref;
            }
            printf("%s errors=%d/64\n",name.UTF8String,errors);
            CHECK(!errors);
        }
    }
    return 0;
}

static MTL4LibraryFunctionDescriptor *function(id<MTLLibrary> lib, NSString *name) {
    auto fd = [MTL4LibraryFunctionDescriptor new];
    fd.library = lib;
    fd.name = name;
    return fd;
}

static int indexed(id<MTLDevice> dev, id<MTLLibrary> lib) {
    NSError *err = nil;
    CHECK(dev.argumentBuffersSupport == MTLArgumentBuffersTier2);
    auto compiler = [dev newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&err];
    auto link = [MTL4PipelineStageDynamicLinkingDescriptor new];
    auto binaries = [NSMutableArray new];
    id<MTLFunctionHandle> handles[2];
    for (NSString *name in @[@"plus",@"triple"]) {
        auto bd = [MTL4BinaryFunctionDescriptor new];
        bd.name = name;
        bd.options = MTL4BinaryFunctionOptionPipelineIndependent;
        bd.functionDescriptor = function(lib,name);
        auto binary = [compiler newBinaryFunctionWithDescriptor:bd compilerTaskOptions:nil error:&err];
        CHECK(binary);
        handles[binaries.count] = [dev functionHandleWithBinaryFunction:binary];
        [binaries addObject:binary];
    }
    link.binaryLinkedFunctions = binaries;
    auto desc = [MTL4ComputePipelineDescriptor new];
    desc.computeFunctionDescriptor = function(lib,@"indexed");
    auto ps = [compiler newComputePipelineStateWithDescriptor:desc dynamicLinkingDescriptor:link compilerTaskOptions:nil error:&err];
    CHECK(ps && handles[0] && handles[1]);
    auto vfd = [MTLVisibleFunctionTableDescriptor new];
    vfd.functionCount = 3;
    auto fn = [lib newFunctionWithName:@"indexed"];
    auto ae = [fn newArgumentEncoderWithBufferIndex:0];
    CHECK(ae && ae.encodedLength >= 32);
    auto ab = [dev newBufferWithLength:ae.encodedLength options:MTLResourceStorageModeShared];
    [ae setArgumentBuffer:ab offset:0];
    id<MTLBuffer> buffers[2];
    id<MTLTexture> textures[2];
    id<MTLVisibleFunctionTable> tables[2];
    auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint width:1 height:1 mipmapped:NO];
    td.storageMode = MTLStorageModeShared;
    td.usage = MTLTextureUsageShaderRead;
    for (unsigned i=0;i<2;++i) {
        uint32_t v=11+i*5;
        buffers[i] = [dev newBufferWithBytes:&v length:4 options:MTLResourceStorageModeShared];
        textures[i] = [dev newTextureWithDescriptor:td];
        tables[i] = [ps newVisibleFunctionTableWithDescriptor:vfd];
        CHECK(buffers[i] && textures[i] && tables[i]);
        v=3+i*7;
        [textures[i] replaceRegion:MTLRegionMake2D(0,0,1,1) mipmapLevel:0 withBytes:&v bytesPerRow:4];
        [ae setTexture:textures[i] atIndex:i];
        [ae setBuffer:buffers[i] offset:0 atIndex:2+i];
        [tables[i] setFunction:handles[i] atIndex:0];
        [tables[i] setFunction:handles[1-i] atIndex:1];
    }
    auto out = [dev newBufferWithLength:3*256 options:MTLResourceStorageModeShared];
    CHECK(out.contents && ab);
    auto queue = [dev newMTL4CommandQueue];
    auto cb = [dev newCommandBuffer];
    auto allocator = [dev newCommandAllocator];
    auto rs = [dev newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&err];
    CHECK(queue && cb && allocator && rs);
    for (id obj in @[ab,out,buffers[0],buffers[1],textures[0],textures[1],tables[0],tables[1]])
        [rs addAllocation:obj];
    [rs commit];
    [queue addResidencySet:rs];
    auto ad = [MTL4ArgumentTableDescriptor new];
    ad.maxBufferBindCount = 3;
    auto args = [dev newArgumentTableWithDescriptor:ad error:&err];
    CHECK(args);
    [args setAddress:ab.gpuAddress atIndex:0];
    [cb beginCommandBufferWithAllocator:allocator];
    auto enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:ps];
    [enc setArgumentTable:args];
    for (int j=0;j<3;++j) {
        [args setAddress:out.gpuAddress+256*j atIndex:1];
        [args setResource:tables[j&1].gpuResourceID atBufferIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(2,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    }
    [enc endEncoding];
    [cb endCommandBuffer];
    auto done = dispatch_semaphore_create(0);
    auto options = [MTL4CommitOptions new];
    __block NSError *failure = nil;
    [options addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
        failure = fb.error;
        dispatch_semaphore_signal(done);
    }];
    [queue commit:&cb count:1 options:options];
    CHECK(!dispatch_semaphore_wait(done,dispatch_time(DISPATCH_TIME_NOW,15LL*NSEC_PER_SEC)));
    err = failure;
    CHECK(!err);
    unsigned errors=0;
    for (unsigned j=0;j<3;++j) for (unsigned i=0;i<64;++i) {
        unsigned x=14+(i&1)*7+((i>>1)&1)*5+i;
        errors+=((uint32_t *)out.contents)[j*64+i] != ((((i>>2)^j)&1) ? 3*x : x+13);
    }
    printf("tier2_vft errors=%u/192\n",errors);
    CHECK(!errors);
    return 0;
}

static int archiveBatch(id<MTLDevice> dev, id<MTLLibrary> lib, NSURL *url, bool write) {
    NSError *err=nil;
    auto cd=[MTL4CompilerDescriptor new];
    auto opts=[MTL4CompilerTaskOptions new];
    id<MTL4Archive> archive=nil;
    using Clock=std::chrono::steady_clock;
    auto start=Clock::now();
    if (write) {
        auto sd=[MTL4PipelineDataSetSerializerDescriptor new];
        sd.configuration=MTL4PipelineDataSetSerializerConfigurationCaptureBinaries;
        cd.pipelineDataSetSerializer=[dev newPipelineDataSetSerializerWithDescriptor:sd];
        CHECK(cd.pipelineDataSetSerializer);
    } else {
        archive=[dev newArchiveWithURL:url error:&err];
        CHECK(archive);
        opts.lookupArchives=@[archive];
    }
    auto c=[dev newCompilerWithDescriptor:cd error:&err];
    auto states=[NSMutableArray new];
    auto descriptors=[NSMutableArray new];
    for (uint32_t i=0;i<32;++i) {
        auto fc=[MTLFunctionConstantValues new];
        [fc setConstantValue:&i type:MTLDataTypeUInt atIndex:0];
        auto specialized=[MTL4SpecializedFunctionDescriptor new];
        specialized.functionDescriptor=function(lib,@"batch");
        specialized.constantValues=fc;
        auto pd=[MTL4ComputePipelineDescriptor new];
        pd.computeFunctionDescriptor=specialized;
        auto state=[c newComputePipelineStateWithDescriptor:pd compilerTaskOptions:opts error:&err];
        CHECK(state);
        [states addObject:state];
        [descriptors addObject:pd];
    }
    double ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
    if (write) CHECK([cd.pipelineDataSetSerializer serializeAsArchiveAndFlushToURL:url error:&err]);
    else for (MTL4ComputePipelineDescriptor *pd in descriptors)
        CHECK([archive newComputePipelineStateWithDescriptor:pd error:&err]);
    auto out=[dev newBufferWithLength:32*256 options:MTLResourceStorageModeShared];
    CHECK(out.contents);
    memset(out.contents,0xff,out.length);
    auto q=[dev newCommandQueue];
    auto cb=[q commandBuffer];
    auto enc=[cb computeCommandEncoder];
    for (unsigned i=0;i<32;++i) {
        [enc setComputePipelineState:states[i]];
        [enc setBuffer:out offset:256*i atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(2,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    }
    [enc endEncoding];
    CHECK(finish(cb));
    unsigned errors=0;
    for (unsigned i=0;i<2048;++i) errors+=((uint32_t *)out.contents)[i] != (i%64)*17+i/64;
    printf("archive mode=%s variants=32 strict=%d compile_ms=%.3f errors=%u\n",write?"write":"read",write?0:32,ms,errors);
    CHECK(!errors);
    return 0;
}

int main(int argc,char **argv) {
  @autoreleasepool {
    setbuf(stdout,nullptr);
    NSError *err=nil;
    CHECK(argc==3 || argc==4);
    bool write=!strcmp(argv[1],"write");
    CHECK(write || !strcmp(argv[1],"read"));
    auto dev=create_device(argc==4 ? argv[3] : nullptr,nullptr);
    CHECK(dev);
    if (argc==4) {
        Dl_info info{};
        struct stat wanted{}, loaded{};
        auto imp=class_getMethodImplementation(object_getClass(dev),@selector(newCommandQueue));
        CHECK(imp && dladdr((const void *)imp,&info) && info.dli_fname &&
              !stat(info.dli_fname,&loaded) && !stat(argv[3],&wanted) &&
              loaded.st_dev==wanted.st_dev && loaded.st_ino==wanted.st_ino);
    }
    printf("device=%s pid=%d\n",dev.name.UTF8String,getpid());
    auto lib=[dev newLibraryWithURL:[NSURL fileURLWithPath:@"p6.metallib"] error:&err];
    CHECK(lib);
    int errors=archiveBatch(dev,lib,[NSURL fileURLWithPath:@(argv[2])],write);
    if (!write) {
        errors+=numeric(dev,lib);
        errors+=indexed(dev,lib);
        if (argc==4) {
            bool ok=p6TensorCases(dev,^bool(id<MTL4CommandBuffer> cb,bool invalid) {
                [cb endCommandBuffer];
                auto q=[dev newMTL4CommandQueue];
                auto done=dispatch_semaphore_create(0);
                auto opts=[MTL4CommitOptions new];
                __block bool pass=false;
                [opts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
                    pass=invalid ? fb.error.code==-1 : !fb.error;
                    dispatch_semaphore_signal(done);
                }];
                const id<MTL4CommandBuffer> list[]={cb};
                [q commit:list count:1 options:opts];
                return !dispatch_semaphore_wait(done,dispatch_time(DISPATCH_TIME_NOW,15*NSEC_PER_SEC)) && pass;
            });
            printf("tensor valid_and_invalid=%d\n",ok);
            errors+=!ok;
        }
    }
    printf("p6 total_errors=%d\n",errors);
    return errors!=0;
  }
}
