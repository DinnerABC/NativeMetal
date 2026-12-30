// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
// NativeMetal synthetic MPS package. Shared between the host fixture and tablet.
static bool p6TensorCases(id<MTLDevice> dev, bool (^submit)(id<MTL4CommandBuffer>, bool), bool host = false) {
    NSFileManager *fm = [NSFileManager defaultManager];
    NSString *tmpRoot = [NSTemporaryDirectory() stringByAppendingPathComponent:
        [NSString stringWithFormat:@"nmv2-ml-pkg-%u.mtlpackage", arc4random()]];
    NSString *mpsDir = [tmpRoot stringByAppendingPathComponent:@"library.mpsgraphpackage"];
    NSError *err = nil;
    if (![fm createDirectoryAtPath:mpsDir withIntermediateDirectories:YES attributes:nil error:&err]) return false;

    NSString *manifestJson = @"{\"mtlpackage\":{\"version\":{\"major\":1,\"minor\":0,\"patch\":0},\"pkgtype\":\"MLLibrary\",\"content\":{\"mpspkgname\":\"library.mpsgraphpackage\"}}}";
    if (![manifestJson writeToFile:[tmpRoot stringByAppendingPathComponent:@"manifest.json"]
                          atomically:YES encoding:NSUTF8StringEncoding error:&err]) return false;
    NSString *plist = @"<?xml version=\"1.0\" encoding=\"UTF-8\"?><plist version=\"1.0\"><dict><key>Package Version</key><dict><key>6.0.10</key><dict><key>Original</key><string>model_0.mpsgraph</string></dict></dict></dict></plist>";
    if (![plist writeToFile:[mpsDir stringByAppendingPathComponent:@"manifest.plist"]
                   atomically:YES encoding:NSUTF8StringEncoding error:&err]) return false;
    NSString *mpsBody = @"MLIR20.0.0git mps builtin module func matmul return mps.arg0 inputA mps.arg1 inputB mps.output0 output main";
    if (![mpsBody writeToFile:[mpsDir stringByAppendingPathComponent:@"model_0.mpsgraph"]
                     atomically:YES encoding:NSUTF8StringEncoding error:&err]) return false;

    id<MTLLibrary> mlLib = [dev newLibraryWithURL:[NSURL fileURLWithPath:tmpRoot] error:&err];
    [fm removeItemAtPath:tmpRoot error:nil];
    if (!mlLib) return false;
    auto fn = [MTL4LibraryFunctionDescriptor new];
    fn.library = mlLib;
    fn.name = @"main";
    auto compiler = [dev newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&err];
    auto shape = [](NSInteger x, NSInteger y) {
        NSInteger dims[] = {x,y};
        return [[MTLTensorExtents alloc] initWithRank:2 values:dims];
    };
    for (int n : {128, 7}) {
        auto desc = [MTL4MachineLearningPipelineDescriptor new];
        desc.machineLearningFunctionDescriptor = fn;
        auto dims = shape(n,n);
        for (int i=0;i<2;++i) [desc setInputDimensions:dims atBufferIndex:i];
        auto pso = [compiler newMachineLearningPipelineStateWithDescriptor:desc error:&err];
        auto ad = [MTL4ArgumentTableDescriptor new];
        ad.maxBufferBindCount = 3;
        auto table = [dev newArgumentTableWithDescriptor:ad error:&err];
        const NSUInteger bytes = n*n*sizeof(float);
        auto buffer = [dev newBufferWithLength:4*bytes+256 options:MTLResourceStorageModeShared];
        if (!pso || !table || !buffer.contents) return false;
        auto data = (float *)((char *)buffer.contents + 64);
        for (int mode=0; mode<4; ++mode) {
            for (int i=0;i<3*n*n;++i) data[i] = i<2*n*n ? 1 : -1;
            id<MTLTensor> tensors[3];
            for (int i=0;i<3;++i) {
                auto td = [MTLTensorDescriptor new];
                td.dataType = MTLTensorDataTypeFloat32;
                td.usage = MTLTensorUsageMachineLearning;
                td.resourceOptions = MTLResourceStorageModeShared;
                td.dimensions = (i==2 && mode==1) ? shape(n-1,n) : dims;
                if (i==2 && mode==2) td.strides = shape(1,n+1);
                NSUInteger offset = 64+i*bytes;
                if (i==2 && mode==3) offset -= 16;
                tensors[i] = [buffer newTensorWithDescriptor:td offset:offset error:&err];
                if (!tensors[i]) return false;
                [table setResource:tensors[i].gpuResourceID atBufferIndex:i];
            }
            auto cb = [dev newCommandBuffer];
            [cb beginCommandBufferWithAllocator:[dev newCommandAllocator]];
            auto enc = [cb machineLearningCommandEncoder];
            [enc setPipelineState:pso];
            [enc setArgumentTable:table];
            id<MTLHeap> heap = nil; [enc dispatchNetworkWithIntermediatesHeap:heap];
            [enc endEncoding];
            if (!submit(cb, mode!=0)) return false;
            // Host Mesa records GPU commands but cannot execute A740 instructions.
            if (host && !mode && n == 128 && !getenv("NM_MTL4_ML_DISABLE_GPU_GEMM")) continue;
            for (int j=0;j<3*n*n;++j)
                if (data[j] != (j<2*n*n ? 1 : mode ? -1 : n)) return false;
        }
    }
    return true;
}
