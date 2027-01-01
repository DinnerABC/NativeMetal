- (void)setTessellationFactorBuffer:(id<MTLBuffer>)buffer
                             offset:(NSUInteger)offset
                     instanceStride:(NSUInteger)instanceStride {
    _patchFactors = instanceStride ? nil : buffer;
    _patchOffset = offset;
}
- (void)setTessellationFactorScale:(float)scale { _patchScale = scale; _patchScaleSet = YES; }
- (void)drawPatches:(NSUInteger)numberOfPatchControlPoints
            patchStart:(NSUInteger)patchStart
            patchCount:(NSUInteger)patchCount
      patchIndexBuffer:(id<MTLBuffer>)patchIndexBuffer
patchIndexBufferOffset:(NSUInteger)patchIndexBufferOffset
         instanceCount:(NSUInteger)instanceCount
          baseInstance:(NSUInteger)baseInstance {
    if (_ended || !patchCount || !instanceCount) return;
    auto fail = [&]() {
        [self _recordError:NM_V2_ERR_UNSUPPORTED message:@"requires uniform integer quad patches with shared factors"];
    };
    if (!_pipeline || !_pipeline->_quadLimit || numberOfPatchControlPoints != 4 ||
        patchIndexBuffer || patchIndexBufferOffset || instanceCount != 1 || baseInstance ||
        !_patchFactors || _patchFactors.storageMode != MTLStorageModeShared ||
        _patchOffset > _patchFactors.length || patchCount > 174762 || patchStart > UINT32_MAX - patchCount ||
        (_pipeline->_quadPerPatch ? patchStart + patchCount : 1) > (_patchFactors.length - _patchOffset) / 12)
        return fail();

    // Expand the parametric domain only. The original vertex and fragment shaders run on GPU.
    struct Vertex { float u, v; uint32_t patch; };
    std::vector<Vertex> vertices;
    const auto *src = (const uint8_t *)_patchFactors.contents + _patchOffset;
    for (NSUInteger i = patchStart; i < patchStart + patchCount; ++i) {
        __fp16 factors[6];
        memcpy(factors, src + (_pipeline->_quadPerPatch ? i * 12 : 0), sizeof(factors));
        for (unsigned k = 1; k < 6; ++k)
            if (factors[k] != factors[0]) return fail();
        float level = float(factors[0]) * (_patchScaleSet ? _patchScale : 1.f);
        if (!(level > 0)) continue;
        unsigned n = (unsigned)ceilf(fminf(level, float(_pipeline->_quadLimit)));
        if (vertices.size() + 6u*n*n > 1048576) return fail();
        for (unsigned y = 0; y < n; ++y) for (unsigned x = 0; x < n; ++x) {
            auto point = [&](unsigned dx, unsigned dy) {
                return Vertex{float(x+dx)/n, float(y+dy)/n, uint32_t(i)};
            };
            Vertex a = point(0,0), b = point(1,0), c = point(1,1), d = point(0,1);
            if (!_pipeline->_quadCCW) std::swap(b,d);
            vertices.insert(vertices.end(), {a,b,c,a,c,d});
        }
    }
    if (vertices.empty()) return;
    id<MTLBuffer> grid = [self.device newBufferWithBytes:vertices.data()
        length:vertices.size()*sizeof(Vertex) options:MTLResourceStorageModeShared];
    if (!grid) return fail();
    [self setVertexBuffer:grid offset:0 atIndex:0];
    [self drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:vertices.size()];
}
