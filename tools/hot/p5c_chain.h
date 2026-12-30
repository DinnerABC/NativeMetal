// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#import <Metal/Metal.h>
#include <vector>

// For n inputs return both the partial sum and the final scaled ReLU.
// The last input is consumed after the first observable output.
struct P5CChain {
    static constexpr NSInteger count = 2048;
    id<MTL4MachineLearningPipelineState> pipeline;
    id<MTL4ArgumentTable> table;
    std::vector<id<MTLTensor>> tensors;
    MTLTensorExtents *shape, *origin, *stride;

    bool init(id<MTLDevice> dev, NSUInteger n, NSError **err) {
        auto fm = NSFileManager.defaultManager;
        auto root = [NSTemporaryDirectory() stringByAppendingPathComponent:NSUUID.UUID.UUIDString];
        auto package = [root stringByAppendingPathComponent:@"library.mpsgraphpackage"];
        if (![fm createDirectoryAtPath:package withIntermediateDirectories:YES attributes:nil error:err]) return false;
        id<MTLLibrary> lib;
        @try {
            NSDictionary *manifest = @{@"mtlpackage":@{@"version":@{@"major":@1, @"minor":@0, @"patch":@0},
                @"pkgtype":@"MLLibrary", @"content":@{@"mpspkgname":@"library.mpsgraphpackage"}}};
            auto json = [NSJSONSerialization dataWithJSONObject:manifest options:0 error:err];
            if (![json writeToFile:[root stringByAppendingPathComponent:@"manifest.json"] atomically:YES]) return false;
            NSDictionary *plist = @{@"Package Version":@{@"6.0.10":@{@"Original":@"model.mpsgraph"}}};
            if (![plist writeToFile:[package stringByAppendingPathComponent:@"manifest.plist"] atomically:YES]) return false;
            auto program = [NSMutableString stringWithString:@"nmv2_chain_f32 "];
            for (NSUInteger i=1; i+1<n; ++i) [program appendString:@"add "];
            [program appendString:@"emit mul relu emit"];
            if (![program writeToFile:[package stringByAppendingPathComponent:@"model.mpsgraph"]
                           atomically:YES encoding:NSUTF8StringEncoding error:err]) return false;
            lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:root isDirectory:YES] error:err];
        } @finally {
            [fm removeItemAtPath:root error:nil];
        }
        if (!lib) return false;
        NSInteger dims[] = {64,count/64}, zeros[] = {0,0}, steps[] = {1,64};
        shape = [[MTLTensorExtents alloc] initWithRank:2 values:dims];
        origin = [[MTLTensorExtents alloc] initWithRank:2 values:zeros];
        stride = [[MTLTensorExtents alloc] initWithRank:2 values:steps];
        auto fn = [MTL4LibraryFunctionDescriptor new];
        fn.library = lib;
        fn.name = @"main";
        auto pd = [MTL4MachineLearningPipelineDescriptor new];
        pd.machineLearningFunctionDescriptor = fn;
        for (NSUInteger i=0; i<n; ++i) [pd setInputDimensions:shape atBufferIndex:i];
        auto compiler = [dev newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:err];
        pipeline = [compiler newMachineLearningPipelineStateWithDescriptor:pd error:err];
        if (!pipeline || pipeline.reflection.bindings.count != n+2) return false;
        auto ad = [MTL4ArgumentTableDescriptor new];
        ad.maxBufferBindCount = n+2;
        table = [dev newArgumentTableWithDescriptor:ad error:err];
        if (!table) return false;
        auto td = [MTLTensorDescriptor new];
        td.dimensions = shape;
        td.dataType = MTLTensorDataTypeFloat32;
        td.usage = MTLTensorUsageMachineLearning;
        td.resourceOptions = MTLResourceStorageModeShared;
        for (NSUInteger i=0; i<n+2; ++i) {
            auto t = [dev newTensorWithDescriptor:td error:err];
            if (!t) return false;
            tensors.push_back(t);
            float values[count];
            for (int j=0; j<count; ++j)
                values[j] = i >= n ? -9999 : i == 0 ? j-1024 : (int)i;
            [t replaceSliceOrigin:origin sliceDimensions:shape withBytes:values strides:stride];
            [table setResource:t.gpuResourceID atBufferIndex:i];
        }
        return true;
    }

    void encode(id<MTL4CommandBuffer> cb, id<MTLHeap> heap) {
        auto enc = [cb machineLearningCommandEncoder];
        [enc setPipelineState:pipeline];
        [enc setArgumentTable:table];
        [enc dispatchNetworkWithIntermediatesHeap:heap];
        [enc endEncoding];
    }

    int errors() {
        int n = (int)tensors.size()-2, errors = 0;
        float a[count] = {}, b[count] = {};
        [tensors[n] getBytes:a strides:stride fromSliceOrigin:origin sliceDimensions:shape];
        [tensors[n+1] getBytes:b strides:stride fromSliceOrigin:origin sliceDimensions:shape];
        for (int j=0; j<count; ++j) {
            int sum = j-1024+(n-2)*(n-1)/2;
            errors += a[j] != sum;
            errors += b[j] != (sum > 0 ? sum*(n-1) : 0);
        }
        return errors;
    }
};
