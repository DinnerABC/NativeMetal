set -eu
mkdir -p blit sun
unzip -jo apple/combining-blit-and-compute-operations-in-a-single-pass.zip 'Renderer/Shaders.metal' 'Renderer/ShaderTypes.h' -d blit >/dev/null
unzip -jo apple/rendering-a-scene-with-deferred-lighting-in-objective-c.zip 'Renderer/Shaders/AAPLDirectionalLight.metal' 'Renderer/Shaders/*.h' -d sun >/dev/null
for f in blit sun; do
 file=blit/Shaders.metal; [[ $f != sun ]] || file=lighting.metal
 xcrun metal -std=metal4.0 -I sun -c "$file" -o "$f.air"
 xcrun metallib "$f.air" -o "$f.metallib"
done
