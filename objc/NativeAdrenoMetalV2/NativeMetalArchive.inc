// SPDX-License-Identifier: BSD-2-Clause-Patent
// Use the AIR cache ABI for relocatable IR3 and reflection. Never serialize GPU addresses.
static NSError *nm_v2_archive_unavailable(NSString *operation) {
    return [NSError errorWithDomain:NSCocoaErrorDomain code:NSFeatureUnsupportedError
        userInfo:@{NSLocalizedDescriptionKey:operation}];
}
static NSString *nm_archive_version(id<MTLDevice> d) {
    NMV2DeviceState *st = nm_v2_state(d);
    return [NSString stringWithFormat:@"NM4A1-%08x-%s",st ? st->_devInfo.chip_id : 0, nm_v2_compiler_rev_str()];
}
static constexpr NSUInteger kNMArchiveLimit = 256u << 20;
@interface NMV2MTL4PipelineDataSetSerializer : NMV2Object <MTL4PipelineDataSetSerializer> {
@public
    id<MTLDevice> _device;
    BOOL _binaries;
    NSMutableDictionary *_shaders;
    NSMutableDictionary *_pipelines;
    std::mutex _capture;
    std::mutex _flush;
}
- (instancetype)initWithDevice:(id<MTLDevice>)device;
- (void)record:(NMArchiveScope *)scope;
@end

@implementation NMV2MTL4PipelineDataSetSerializer
- (instancetype)initWithDevice:(id<MTLDevice>)device {
    self = [super init];
    if (!self) return nil;
    _device = device;
    _shaders = [NSMutableDictionary new];
    _pipelines = [NSMutableDictionary new];
    return self;
}
- (void)record:(NMArchiveScope *)scope {
    if (!scope->pipeline || !scope->records.count) return;
    std::lock_guard<std::mutex> guard(_capture);
    [_shaders addEntriesFromDictionary:scope->records];
    _pipelines[scope->pipeline] = @YES;
}
- (BOOL)serializeAsArchiveAndFlushToURL:(NSURL *)url error:(NSError **)error {
    if (!_binaries || !url.isFileURL) {
        if (error) *error = nm_v2_archive_unavailable(@"Metal 4 requires a file URL and captureBinaries");
        return NO;
    }
    std::lock_guard<std::mutex> serial(_flush);
    NSDictionary *shaders, *pipelines;
    {
        std::lock_guard<std::mutex> guard(_capture);
        if (!_pipelines.count) {
            if (error) *error = nm_v2_archive_unavailable(@"No compiled pipeline to archive");
            return NO;
        }
        shaders = _shaders; pipelines = _pipelines;
        _shaders = [NSMutableDictionary new]; _pipelines = [NSMutableDictionary new];
    }
    NSDictionary *state = @{@"version":nm_archive_version(_device),@"shaders":shaders,@"pipelines":pipelines};
    NSData *body = [NSPropertyListSerialization dataWithPropertyList:state
        format:NSPropertyListBinaryFormat_v1_0 options:0 error:error];
    if (body && body.length <= kNMArchiveLimit-32) {
        unsigned char digest[32];
        CC_SHA256(body.bytes,(CC_LONG)body.length,digest);
        NSMutableData *file = [NSMutableData dataWithBytes:digest length:32];
        [file appendData:body];
        if ([file writeToURL:url options:NSDataWritingAtomic error:error]) return YES;
    } else if (body && error) *error = nm_v2_archive_unavailable(@"Archive exceeds size limit");
    // Preserve captures for retry, including those made concurrently with I/O.
    std::lock_guard<std::mutex> guard(_capture);
    [_shaders addEntriesFromDictionary:shaders]; [_pipelines addEntriesFromDictionary:pipelines];
    return NO;
}
- (nullable NSData *)serializeAsPipelinesScriptWithError:(NSError **)error {
    if (error) *error = nm_v2_archive_unavailable(@"Pipeline script serialization unavailable");
    return nil;
}
@end

@interface NMV2MTL4Archive : NMV2Object <MTL4Archive> {
    NSDictionary *_data;
    id<MTL4Compiler> _compiler;
}
- (NSDictionary *)shaderTableForDevice:(id<MTLDevice>)device;
@property (nullable,copy,atomic) NSString *label;
- (instancetype)initWithDevice:(id<MTLDevice>)device url:(NSURL *)url error:(NSError **)error;
@end

@implementation NMV2MTL4Archive
- (NSDictionary *)shaderTableForDevice:(id<MTLDevice>)device {
    return _compiler.device == device ? _data[@"shaders"] : nil;
}
- (instancetype)initWithDevice:(id<MTLDevice>)device url:(NSURL *)url error:(NSError **)error {
    self = [super init]; if (!self) return nil;
    if (error) *error = nm_v2_archive_unavailable(@"Invalid, incompatible or corrupt Metal 4 archive");
    if (!url.isFileURL) return nil;
    NSDictionary *attr = [[NSFileManager defaultManager] attributesOfItemAtPath:url.path error:NULL];
    if (![attr.fileType isEqual:NSFileTypeRegular] || attr.fileSize > kNMArchiveLimit) return nil;
    NSData *file = [NSData dataWithContentsOfURL:url options:0 error:NULL];
    if (file.length <= 32 || file.length > kNMArchiveLimit) return nil;
    NSData *body = [file subdataWithRange:NSMakeRange(32,file.length-32)];
    unsigned char digest[32];
    CC_SHA256(body.bytes,(CC_LONG)body.length,digest);
    if (memcmp(digest,file.bytes,32)) return nil;
    NSDictionary *data = [NSPropertyListSerialization propertyListWithData:body options:NSPropertyListImmutable format:NULL error:NULL];
    if (![data isKindOfClass:[NSDictionary class]] || ![data[@"version"] isEqual:nm_archive_version(device)] ||
        ![data[@"pipelines"] isKindOfClass:[NSDictionary class]] || ![data[@"shaders"] isKindOfClass:[NSDictionary class]] ||
        ![data[@"pipelines"] count] || ![data[@"shaders"] count]) return nil;
    for (NSString *key in data[@"shaders"]) {
        NSData *blob = data[@"shaders"][key];
        if (key.length != 64 || ![blob isKindOfClass:[NSData class]] || blob.length < 128) return nil;
    }
    _data = data;
    if (error) *error = nil;
    _compiler = [device newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:error];
    return _compiler ? self : nil;
}
- (id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor *)d error:(NSError **)error {
    NMArchiveScope scope(false,_data);
    return [_compiler newComputePipelineStateWithDescriptor:d compilerTaskOptions:nil error:error];
}
- (id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTL4PipelineDescriptor *)d error:(NSError **)error {
    NMArchiveScope scope(false,_data);
    return [_compiler newRenderPipelineStateWithDescriptor:d compilerTaskOptions:nil error:error];
}
- (id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTL4PipelineDescriptor *)d
        dynamicLinkingDescriptor:(MTL4RenderPipelineDynamicLinkingDescriptor *)link error:(NSError **)error {
    if (!link) return [self newRenderPipelineStateWithDescriptor:d error:error];
    if (error) *error=nm_v2_archive_unavailable(@"Dynamic render linkage unavailable");
    return nil;
}
- (id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor *)d
        dynamicLinkingDescriptor:(MTL4PipelineStageDynamicLinkingDescriptor *)link error:(NSError **)error {
    if (!link) return [self newComputePipelineStateWithDescriptor:d error:error];
    if (error) *error=nm_v2_archive_unavailable(@"Dynamic compute linkage unavailable");
    return nil;
}
- (id<MTL4BinaryFunction>)newBinaryFunctionWithDescriptor:(MTL4BinaryFunctionDescriptor *)d error:(NSError **)error {
    if (error) *error=nm_v2_archive_unavailable(@"Binary function unavailable");
    return nil;
}
@end

static NSArray<NSDictionary *> *nm_task_tables(MTL4CompilerTaskOptions *options, id<MTLDevice> device) {
    if (!options) return nil;
    NSArray *archives = options.lookupArchives;
    if (!archives.count) return nil;
    NSMutableArray *tables = [NSMutableArray arrayWithCapacity:archives.count];
    for (id entry in archives) {
        if (![entry isKindOfClass:[NMV2MTL4Archive class]]) continue;
        NSDictionary *table = [(NMV2MTL4Archive *)entry shaderTableForDevice:device];
        if (table) [tables addObject:table];
    }
    return tables;
}
