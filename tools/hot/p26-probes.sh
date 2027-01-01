#!/bin/bash
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$src/../../../.." && pwd)
bench=$root/.worktrees/metal4-bench/tools/nm-gpubench
apple=$root/inputs/logs/sheng-metal5/hot/apple
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
unset SDKROOT
test "$(git -C "$bench" rev-parse HEAD)" = be4ddc73a9337a5725e59f9b51775963124fe3d3
test -z "$(git -C "$bench" status --porcelain)"
cd "$1"
mkdir -p stage
for item in p11 p12-apple; do
    if ! test -d "$item"; then bash "$src/build-$item.sh" "$apple" "$item"; fi
    cp "$item"/*-arm64e "$item"/*.metallib stage/
done
cd stage
build() {
    xcrun clang++ -std=c++20 -fobjc-arc -O2 -arch arm64e -mmacosx-version-min=27 -I"$bench" \
        -framework Metal -framework Foundation -framework IOKit "${@:3}" "$src/$2.mm" -o "$1-arm64e"
    codesign -fs - --pagesize 4096 "$1-arm64e"
}
shader() {
    xcrun metal -fmodules-cache-path="$PWD/../modules" -std=metal4.0 -c "$2" -o "../$1.air"
    xcrun metallib "../$1.air" -o "$1.metallib"
}
sed -n '/^const char \*kShaderSource = R"MSL($/,/^)MSL";$/ { /^const char/d; /^)/d; p; }' "$bench/nm_gpubench.mm" > ../paired.metal
xcrun metal -fmodules-cache-path="$PWD/../modules" -std=metal4.0 -fno-fast-math -c ../paired.metal -o ../paired.air
xcrun metallib ../paired.air -o paired.metallib
build bench p19_bench
for name in p3 p5a p6 p7 p8 access q1; do shader "$name" "$src/$name.metal"; done
shader stage "$src/stage_tiles.metal"
cp p6.metallib mesh.metallib
cp "$root/inputs/logs/sheng-panels/p7/rt_gpu_parity.metallib" .
build inverse rate_inverse_probe
build p5a p5a_archive_probe
build access access_probe
build p9 p9_ml_htp_probe
build stage stage_probe
build p3 p3_semantics_probe
build p6 p6_shader_probe
build p7 p7_gpudriven_probe
build p8 p8_renderfx_probe -framework MetalFX
build q1 q1_diag_probe
build rt rt_gpu_parity
