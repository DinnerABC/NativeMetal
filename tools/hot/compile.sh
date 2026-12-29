set -eu
mkdir -p blit sun
unzip -jo apple/combining-blit-and-compute-operations-in-a-single-pass.zip 'Renderer/Shaders.metal' 'Renderer/ShaderTypes.h' -d blit >/dev/null
unzip -jo apple/rendering-a-scene-with-deferred-lighting-in-objective-c.zip 'Renderer/Shaders/AAPLDirectionalLight.metal' 'Renderer/Shaders/*.h' -d sun >/dev/null
for f in blit sun; do
 file=blit/Shaders.metal; [[ $f != sun ]] || file=lighting.metal
 xcrun metal -std=metal4.0 -I sun -c "$file" -o "$f.air"
 xcrun metallib "$f.air" -o "$f.metallib"
done
mkdir -p tone
unzip -jo apple/processing-hdr-images-with-metal.zip 'Renderer/AAPLShaders.metal' 'Renderer/*.h' -d tone >/dev/null
unzip -jo apple/improving-edge-rendering-quality-with-multisample-antialiasing-msaa.zip 'Renderer/AAPLShaderCommon.*' -d tone >/dev/null
xcrun metal -std=metal4.0 -I tone -c tone.metal -o tone.air
xcrun metallib tone.air -o tone.metallib
mkdir -p link
unzip -jo apple/creating-a-metal-dynamic-library.zip 'Renderer/AAPLUser*' -d link >/dev/null
xcrun metal -std=metal4.0 -dynamiclib -fvisibility=hidden link/AAPLUserDylib.metal -o libUserDylib.metallib -install_name '@executable_path/libUserDylib.metallib'
xcrun metal -std=metal4.0 -dynamiclib link/AAPLUserCompiledFunction.metal -o libOverride.metallib -install_name '@executable_path/libOverride.metallib'
xcrun metal -std=metal4.0 -I link -L. -lUserDylib link.metal -o link.metallib
unzip -jo apple/rendering-a-scene-with-deferred-lighting-in-objective-c.zip 'Renderer/Shaders/AAPLGBuffer.metal' -d sun >/dev/null
xcrun metal -std=metal4.0 -I sun gb.metal -o gb.metallib
/opt/homebrew/opt/python@3.14/bin/python3.14 stress.py >stress.metal
xcrun metal -std=metal4.0 stress.metal -o stress.metallib
mkdir -p tier
unzip -jo apple/managing-groups-of-resources-with-argument-buffers.zip 'Renderer/AAPLShaders.metal' 'Renderer/AAPLShaderTypes*.h' -d tier >/dev/null
xcrun metal -std=metal4.0 -DUSE_METAL3=1 tier/AAPLShaders.metal -o tier.metallib
mkdir -p sample
unzip -jo apple/creating-and-sampling-textures.zip 'Renderer/AAPLShaders.metal' 'Renderer/AAPLShaderTypes.h' -d sample >/dev/null
xcrun metal -std=metal4.0 sample/AAPLShaders.metal -o sample.metallib
