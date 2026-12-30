// A740 stores both planes at the original sample count. Read them only after
// end_render_pass. The normal compute/blit encoders own hazards and retention.
static const char *nm_resolve_source = R"MSL(
#include <metal_stdlib>
using namespace metal;
struct Params { uint width, height, pitch, filter, samples; };
inline uint winner(depth2d_ms<float,access::read> z, uint2 p, constant Params &a) {
    uint k=0;
    float best=z.read(p,0);
    for (uint i=1; i<a.samples; ++i) {
        float v=z.read(p,i);
        if ((a.filter==1 && v<best) || (a.filter==2 && v>best)) {
            best=v;
            k=i;
        }
    }
    return k;
}
kernel void resolveZ(depth2d_ms<float,access::read> z [[texture(0)]],
                     device float *out [[buffer(0)]], constant Params &a [[buffer(1)]],
                     uint2 p [[thread_position_in_grid]]) {
    if (p.x<a.width && p.y<a.height)
        out[p.y*a.pitch+p.x]=z.read(p,a.filter ? winner(z,p,a) : 0u);
}
kernel void resolveS(texture2d_ms<uint,access::read> s [[texture(0)]],
                     device uchar *out [[buffer(0)]], constant Params &a [[buffer(1)]],
                     uint2 p [[thread_position_in_grid]]) {
    if (p.x<a.width && p.y<a.height) out[p.y*a.pitch+p.x]=uchar(s.read(p,0).x);
}
kernel void resolveSZ(texture2d_ms<uint,access::read> s [[texture(0)]],
                      depth2d_ms<float,access::read> z [[texture(1)]],
                      device uchar *out [[buffer(0)]], constant Params &a [[buffer(1)]],
                      uint2 p [[thread_position_in_grid]]) {
    if (p.x<a.width && p.y<a.height)
        out[p.y*a.pitch+p.x]=uchar(s.read(p,winner(z,p,a)).x);
}
)MSL";

static id<MTLTexture> nm_resolve_plane(NMV2Texture *t, bool stencil) {
    if (!t || t->_nmPixelFormat != NM_FMT_DEPTH32_FLOAT_STENCIL8) return t;
    return [t newTextureViewWithPixelFormat:stencil ? MTLPixelFormatX32_Stencil8 : MTLPixelFormatDepth32Float
                               textureType:t.textureType levels:NSMakeRange(0,1) slices:NSMakeRange(0,1)];
}

static bool nm_resolve_ms(NMV2CommandBuffer *cb, const NMV2SingleSampleResolveCopy &c,
                          NMV2Texture *depth) {
    const bool stencil = c.slot == 9;
    const unsigned index = stencil ? (c.filter ? 2 : 1) : 0;
    auto state = nm_v2_cb_device_state(cb);
    if (!state) return false;
    id<MTLDevice> dev = cb.device;
    id<MTLComputePipelineState> pipeline;
    NMV2_LOCK(state) { pipeline = state->_resolvePso[index]; }
    if (!pipeline) {
        NSError *err = nil;
        auto lib = [dev newLibraryWithSource:@(nm_resolve_source) options:nil error:&err];
        auto fn = [lib newFunctionWithName:index==0 ? @"resolveZ" : index==1 ? @"resolveS" : @"resolveSZ"];
        if (fn) pipeline = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pipeline) {
            nm_v2_diag_logf("MSAA resolve compile failed: %s",err.description.UTF8String ?: "no function");
            return false;
        }
        NMV2_LOCK(state) { state->_resolvePso[index] = pipeline; }
    }
    auto src = nm_resolve_plane(c.src,stencil);
    auto dst = nm_resolve_plane(c.dst,stencil);
    auto z = index==2 ? nm_resolve_plane(depth,false) : nil;
    if (!src || !dst || (index==2 && !z)) return false;
    const uint32_t bytes = stencil ? 1u : 4u;
    const uint32_t row = (c.width*bytes+255u)&~255u;
    const uint32_t args[] = {c.width,c.height,row/bytes,c.filter,nm_v2_tex_hw_sample_count(c.src)};
    auto out = [dev newBufferWithLength:(NSUInteger)row*c.height options:MTLResourceStorageModePrivate];
    if (!out) return false;
    auto ce = [cb computeCommandEncoder];
    if (!ce) return false;
    [ce setComputePipelineState:pipeline];
    [ce setTexture:src atIndex:0];
    if (z) [ce setTexture:z atIndex:1];
    [ce setBuffer:out offset:0 atIndex:0];
    [ce setBytes:args length:sizeof(args) atIndex:1];
    [ce dispatchThreadgroups:MTLSizeMake((c.width+7)/8,(c.height+7)/8,1)
       threadsPerThreadgroup:MTLSizeMake(8,8,1)];
    [ce endEncoding];
    auto blit = [cb blitCommandEncoder];
    if (!blit) return false;
    [blit copyFromBuffer:out sourceOffset:0 sourceBytesPerRow:row sourceBytesPerImage:out.length
              sourceSize:MTLSizeMake(c.width,c.height,1) toTexture:dst destinationSlice:0
        destinationLevel:0 destinationOrigin:MTLOriginMake(0,0,0)];
    [blit endEncoding];
    return true;
}
