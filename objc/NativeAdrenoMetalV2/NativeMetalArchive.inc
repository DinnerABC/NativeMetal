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
// Estimate retained property-list objects without serializing or duplicating AIR.
static NSUInteger nm_capture_cost(id value) {
    if (!value) return 0;
    NSUInteger n = 96;
    if ([value isKindOfClass:NSData.class])
        return n + std::min<NSUInteger>([value length], kNMArchiveLimit);
    if ([value isKindOfClass:NSString.class])
        return n + 2 * std::min<NSUInteger>([value length], kNMArchiveLimit);
    const bool dict = [value isKindOfClass:NSDictionary.class];
    if (dict || [value isKindOfClass:NSArray.class]) {
        for (id item in value) {
            n += nm_capture_cost(item);
            if (dict) n += nm_capture_cost([(NSDictionary *)value objectForKey:item]);
            if (n > kNMArchiveLimit) break;
        }
    }
    return n;
}

static NSUInteger nm_capture_update(NSUInteger total, NSDictionary *table, NSString *key, id value) {
    id old = table[key];
    if (old == value) return total;
    return total - nm_capture_cost(old) + nm_capture_cost(value) + (old ? 0 : nm_capture_cost(key));
}
// A visible/intersection function is an AIR link unit. Its IR3 and resource
// reflection live in the consuming stage's relocatable shader snapshot.
static NSString *nm_archive_digest(NSData *data) {
    uint8_t bytes[32];
    CC_SHA256(data.bytes, (CC_LONG)data.length, bytes);
    return [nm_v2_hex16(bytes) stringByAppendingString:nm_v2_hex16(bytes + 16)];
}

static NSDictionary *nm_binary_entry(NMV2Function *fn, NSString *name, NSUInteger options) {
    NSData *air = fn->_metallibData ?: [NSData data];
    NSData *code = [NSData dataWithBytes:fn->_bitCodeHash length:32];
    NSData *constants = [NSData dataWithBytes:fn->_fcHash length:32];
    NSMutableArray *bindings = [NSMutableArray new];
    for (id<MTLBinding> arg in [(id)fn arguments]) {
        [bindings addObject:@{@"name":arg.name ?: @"", @"type":@(arg.type),
                              @"index":@(arg.index), @"access":@(arg.access)}];
    }
    NSDictionary *meta = @{@"name":name, @"symbol":fn.name, @"type":@(fn.functionType),
        @"options":@(options), @"stitched":@(fn->_isStitched),
        @"specialized":@(fn->_constantValuesSnapshot != nil),
        @"bindings":bindings, @"airSHA256":nm_archive_digest(air),
        @"code":[code base64EncodedStringWithOptions:0],
        @"constants":[constants base64EncodedStringWithOptions:0]};
    return @{@"descriptor":meta, @"air":air};
}

// Include specialization, link symbol, AIR digest and options. A plain name
// remains a valid legacy key, but is not unique across specializations.
static NSString *nm_binary_key(NSDictionary *entry) {
    NSData *json = [NSJSONSerialization dataWithJSONObject:entry[@"descriptor"]
        options:NSJSONWritingSortedKeys error:NULL];
    return [@"variant:" stringByAppendingString:nm_archive_digest(json)];
}

static bool nm_binary_valid(NSString *key, id entry) {
    if (![entry isKindOfClass:NSDictionary.class]) return false;
    NSDictionary *d = entry[@"descriptor"];
    NSData *air = entry[@"air"];
    if (![d isKindOfClass:NSDictionary.class] || ![air isKindOfClass:NSData.class] ||
        ![d[@"name"] isKindOfClass:NSString.class] || ![d[@"name"] length] || ![d[@"symbol"] isKindOfClass:NSString.class] ||
        ![d[@"symbol"] length] || ![d[@"airSHA256"] isEqual:nm_archive_digest(air)]) return false;
    for (NSString *field in @[@"options", @"type", @"stitched", @"specialized"])
        if (![d[field] isKindOfClass:NSNumber.class]) return false;
    if (![d[@"bindings"] isKindOfClass:NSArray.class] || ![NSJSONSerialization isValidJSONObject:d]) return false;
    for (NSString *field in @[@"code", @"constants"])
        if (![d[field] isKindOfClass:NSString.class] ||
            [[NSData alloc] initWithBase64EncodedString:d[field] options:0].length != 32) return false;
    if (![d[@"name"] isEqual:key] && ![nm_binary_key(entry) isEqual:key]) return false;
    return (air.length || [d[@"stitched"] boolValue]) &&
        ([d[@"type"] isEqual:@(MTLFunctionTypeVisible)] || [d[@"type"] isEqual:@(MTLFunctionTypeIntersection)]);
}

static NMV2MTL4BinaryFunction *nm_binary_function(id<MTLDevice> device, MTL4BinaryFunctionDescriptor *d,
                                                  NSDictionary *saved, NSError **error) {
    if (error) *error = nm_make_library_error(MTLLibraryErrorFunctionNotFound, @"Binary function descriptor or archive key mismatch");
    if (!d || (!saved && !d.functionDescriptor)) return nil;
    if (d.options & ~MTL4BinaryFunctionOptionPipelineIndependent) {
        if (error) *error = nm_v2_archive_unavailable(@"Unsupported binary function options");
        return nil;
    }
    NSDictionary *meta = saved[@"descriptor"];
    if (saved && ![meta[@"options"] isEqual:@(d.options)]) return nil;
    NMV2Function *fn = nil;
    if (d.functionDescriptor) {
        NSError *why = nil;
        fn = (NMV2Function *)nm_v2_mtl4_resolve_function(d.functionDescriptor, &why);
        if (![fn isKindOfClass:NMV2Function.class] || fn.device != device) {
            if (why && error) *error = why;
            return nil;
        }
        if ((fn.functionType != MTLFunctionTypeVisible && fn.functionType != MTLFunctionTypeIntersection) ||
            (!fn->_metallibData.length && !fn->_stitchData)) {
            if (error) *error = nm_v2_archive_unavailable(@"Binary functions require visible or intersection AIR");
            return nil;
        }
    }
    NSString *name = d.name.length ? d.name : fn.name;
    NSDictionary *entry = fn ? nm_binary_entry(fn, name, d.options) : saved;
    if (saved && ![entry isEqual:saved]) return nil;
    if (saved && ![meta[@"stitched"] boolValue] && ![meta[@"specialized"] boolValue]) {
        // Name-only lookup also works after the source library has been released.
        auto restored = [NMV2Function new];
        restored->_device = device;
        restored->_name = meta[@"symbol"];
        restored->_functionType = (MTLFunctionType)[meta[@"type"] unsignedIntegerValue];
        restored->_metallibData = saved[@"air"];
        NSData *hash = [[NSData alloc] initWithBase64EncodedString:meta[@"code"] options:0];
        memcpy(restored->_bitCodeHash, hash.bytes, 32);
        NSData *fc = [[NSData alloc] initWithBase64EncodedString:meta[@"constants"] options:0];
        memcpy(restored->_fcHash, fc.bytes, 32);
        fn = restored;
    }
    if (!fn) {
        if (error) *error = nm_v2_archive_unavailable(@"Stitched or specialized archive lookup needs its source descriptor");
        return nil;
    }
    auto result = [[NMV2MTL4BinaryFunction alloc] initWithDevice:device name:name function:fn options:d.options];
    result->_entry = entry;
    if (error) *error = nil;
    return result;
}

@interface NMV2MTL4PipelineDataSetSerializer : NMV2Object <MTL4PipelineDataSetSerializer> {
@public
    id<MTLDevice> _device;
    BOOL _binaries, _descriptors;
    NSMutableDictionary *_functions;
    NSMutableDictionary *_shaders;
    NSMutableDictionary *_pipelines;
    NSUInteger _captureBytes, _flushingBytes;
    BOOL _overflow;
    std::mutex _capture;
    std::mutex _flush;
}
- (instancetype)initWithDevice:(id<MTLDevice>)device;
- (void)recordBinary:(NMV2MTL4BinaryFunction *)binary;
- (void)record:(NMArchiveScope *)scope descriptor:(NSDictionary *)descriptor;
@end

@implementation NMV2MTL4PipelineDataSetSerializer
- (instancetype)initWithDevice:(id<MTLDevice>)device {
    self = [super init];
    if (!self) return nil;
    _device = device;
    _functions = [NSMutableDictionary new];
    _shaders = [NSMutableDictionary new];
    _pipelines = [NSMutableDictionary new];
    return self;
}
- (void)recordBinary:(NMV2MTL4BinaryFunction *)binary {
    if (!_descriptors && !_binaries) return;
    NSString *key = nm_binary_key(binary->_entry);
    std::lock_guard<std::mutex> guard(_capture);
    NSUInteger next = nm_capture_update(_captureBytes, _functions, key, binary->_entry);
    if (next > kNMArchiveLimit - _flushingBytes) { _overflow = YES; return; }
    _functions[key] = binary->_entry;
    _captureBytes = next;
}
- (void)record:(NMArchiveScope *)scope descriptor:(NSDictionary *)descriptor {
    if (!scope->pipeline) return;
    std::lock_guard<std::mutex> guard(_capture);
    NSUInteger next = nm_capture_update(_captureBytes, _pipelines, scope->pipeline, descriptor);
    if (_binaries) {
        if (scope->overflow) { _overflow = YES; return; }
        for (NSString *key in scope->records)
            next = nm_capture_update(next, _shaders, key, scope->records[key]);
    }
    if (next > kNMArchiveLimit - _flushingBytes) { _overflow = YES; return; }
    _captureBytes = next;
    if (_binaries) [_shaders addEntriesFromDictionary:scope->records];
    _pipelines[scope->pipeline] = descriptor;
}
- (BOOL)serializeAsArchiveAndFlushToURL:(NSURL *)url error:(NSError **)error {
    if (!_binaries || !url.isFileURL) {
        if (error) *error = nm_v2_archive_unavailable(@"Metal 4 requires a file URL and captureBinaries");
        return NO;
    }
    std::lock_guard<std::mutex> serial(_flush);
    NSDictionary *shaders, *pipelines, *functions;
    {
        std::lock_guard<std::mutex> guard(_capture);
        if (_overflow) {
            _overflow = NO;
            if (error) *error = nm_v2_archive_unavailable(@"Capture budget exceeded. Retry to flush accepted records.");
            return NO;
        }
        if ((!_pipelines.count && !_functions.count) || (_pipelines.count && !_shaders.count)) {
            if (error) *error = nm_v2_archive_unavailable(@"No compiled pipeline to archive");
            return NO;
        }
        _flushingBytes = _captureBytes;
        _captureBytes = 0;
        shaders = _shaders; pipelines = _pipelines; functions = _functions;
        _functions = [NSMutableDictionary new];
        _shaders = [NSMutableDictionary new]; _pipelines = [NSMutableDictionary new];
    }
    NSDictionary *state = @{@"version":nm_archive_version(_device),@"shaders":shaders,@"pipelines":pipelines,@"functions":functions};
    NSData *body = [NSPropertyListSerialization dataWithPropertyList:state
        format:NSPropertyListBinaryFormat_v1_0 options:0 error:error];
    if (body && body.length <= kNMArchiveLimit-32) {
        unsigned char digest[32];
        CC_SHA256(body.bytes,(CC_LONG)body.length,digest);
        NSMutableData *file = [NSMutableData dataWithBytes:digest length:32];
        [file appendData:body];
        if ([file writeToURL:url options:NSDataWritingAtomic error:error]) {
            std::lock_guard<std::mutex> guard(_capture);
            _flushingBytes = 0;
            return YES;
        }
    } else if (body && error) *error = nm_v2_archive_unavailable(@"Archive exceeds size limit");
    // Preserve captures for retry, including those made concurrently with I/O.
    std::lock_guard<std::mutex> guard(_capture);
    _flushingBytes = 0;
    for (NSDictionary *pair in @[@{@"old":shaders,@"live":_shaders},
                                 @{@"old":pipelines,@"live":_pipelines},
                                 @{@"old":functions,@"live":_functions}]) {
        NSMutableDictionary *live = pair[@"live"];
        NSDictionary *old = pair[@"old"];
        for (NSString *key in old) if (!live[key]) {
            _captureBytes = nm_capture_update(_captureBytes, live, key, old[key]);
            live[key] = old[key];
        }
    }
    return NO;
}
- (nullable NSData *)serializeAsPipelinesScriptWithError:(NSError **)error {
    NSDictionary *pipelines, *entries;
    {
        std::lock_guard<std::mutex> guard(_capture);
        if (_overflow) {
            if (error) *error = nm_v2_archive_unavailable(@"Capture budget exceeded");
            return nil;
        }
        if (!_descriptors || (!_pipelines.count && !_functions.count)) {
            if (error) *error = nm_v2_archive_unavailable(@"Pipeline script needs CaptureDescriptors and a nonempty dataset");
            return nil;
        }
        pipelines = [_pipelines copy];
        entries = [_functions copy];
    }
    NSMutableDictionary *functions = [NSMutableDictionary new];
    for (NSString *key in [entries.allKeys sortedArrayUsingSelector:@selector(compare:)]) {
        NSDictionary *meta = entries[key][@"descriptor"];
        NSString *name = meta[@"name"];
        functions[functions[name] ? key : name] = meta;
    }
    return [NSJSONSerialization dataWithJSONObject:@{@"format":@"NativeMetal-Pipelines-1",
        @"pipelines":pipelines, @"binaryFunctions":functions}
        options:NSJSONWritingSortedKeys error:error];
}
@end

@interface NMV2MTL4Archive : NMV2Object <MTL4Archive> {
@public
    NSDictionary *_data, *_byName, *_variants;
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
    if (error) *error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"Invalid, incompatible or corrupt Metal 4 archive");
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
        (data[@"functions"] && ![data[@"functions"] isKindOfClass:NSDictionary.class]) ||
        (![data[@"pipelines"] count] && ![data[@"functions"] count]) ||
        ([data[@"pipelines"] count] && ![data[@"shaders"] count])) return nil;
    for (NSString *key in data[@"pipelines"]) {
        id info = data[@"pipelines"][key];
        if (![key hasPrefix:@"cs:"] && ![key hasPrefix:@"gr:"]) return nil;
        if (![info isEqual:@YES] && ![info isKindOfClass:NSDictionary.class]) return nil;
    }
    NSMutableDictionary *byName = [NSMutableDictionary new], *variants = [NSMutableDictionary new];
    for (NSString *key in data[@"functions"]) {
        NSDictionary *entry = data[@"functions"][key];
        if (!nm_binary_valid(key, entry)) return nil;
        NSString *name = entry[@"descriptor"][@"name"];
        byName[name] = byName[name] ? (id)NSNull.null : entry;
        variants[nm_binary_key(entry)] = entry;
    }
    _byName = [byName copy];
    _variants = [variants copy];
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
    NMArchiveScope scope(false,_data);
    return [_compiler newRenderPipelineStateWithDescriptor:d dynamicLinkingDescriptor:link
        compilerTaskOptions:nil error:error];
}
- (id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor *)d
        dynamicLinkingDescriptor:(MTL4PipelineStageDynamicLinkingDescriptor *)link error:(NSError **)error {
    NMArchiveScope scope(false,_data);
    return [_compiler newComputePipelineStateWithDescriptor:d dynamicLinkingDescriptor:link
        compilerTaskOptions:nil error:error];
}
- (id<MTL4BinaryFunction>)newBinaryFunctionWithDescriptor:(MTL4BinaryFunctionDescriptor *)d error:(NSError **)error {
    NSString *key = d.name;
    if (!key.length && [d.functionDescriptor isKindOfClass:MTL4LibraryFunctionDescriptor.class])
        key = ((MTL4LibraryFunctionDescriptor *)d.functionDescriptor).name;
    id entry = key.length ? _byName[key] : nil;
    if (entry == NSNull.null) {
        auto candidate = nm_binary_function(_compiler.device, d, nil, error);
        if (!candidate) return nil; // Ambiguous name-only requests must miss.
        if ([candidate->_entry isEqual:_variants[nm_binary_key(candidate->_entry)]]) return candidate;
        entry = nil;
    }
    if (!entry) {
        if (error) *error = nm_make_library_error(MTLLibraryErrorFunctionNotFound, @"Binary function archive miss");
        return nil;
    }
    return nm_binary_function(_compiler.device, d, entry, error);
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
