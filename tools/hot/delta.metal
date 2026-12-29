#include "AAPLShaders.metal"
fragment half4 biasProbe(RasterizerData in [[stage_in]],texture2d<half> tex [[texture(0)]],
                         sampler state [[sampler(0)]]) {
    return tex.sample(state, in.textureCoordinate);
}
