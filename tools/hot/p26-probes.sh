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
suite=${2:-all}
want() { [[ $suite == all || $suite == "$1" || ($suite == focus && ($1 == perf || $1 == rate)) ]]; }
if want graphics; then
for item in p11 p12-apple; do
    if ! test -d "$item"; then bash "$src/build-$item.sh" "$apple" "$item"; fi
    cp "$item"/*-arm64e "$item"/*.metallib stage/
done
fi
cd stage
build() {
    xcrun clang++ -std=c++20 -fobjc-arc -O2 -arch arm64e -mmacosx-version-min=27 -I"$PWD/.." -I"$bench" \
        -framework Metal -framework Foundation -framework IOKit "${@:3}" "$src/$2.mm" -o "$1-arm64e"
    codesign -fs - --pagesize 4096 "$1-arm64e"
}
shader() {
    xcrun metal -fmodules-cache-path="$PWD/../modules" -std=metal4.0 -c "$2" -o "../$1.air"
    xcrun metallib "../$1.air" -o "$1.metallib"
}
if want perf; then
sed -n '/^const char \*kShaderSource = R"MSL($/,/^)MSL";$/ { /^const char/d; /^)/d; p; }' "$bench/nm_gpubench.mm" > ../paired.metal
xcrun metal -fmodules-cache-path="$PWD/../modules" -std=metal4.0 -fno-fast-math -c ../paired.metal -o ../paired.air
xcrun metallib ../paired.air -o paired.metallib
/opt/homebrew/opt/python@3.14/bin/python3.14 "$src/p27-timing.py" "$bench" ..
build bench p19_bench
fi
if want graphics; then
    shader stage "$src/stage_tiles.metal"
    shader mesh "$src/p6.metal"
    build stage stage_probe
fi
if want rate || want regression; then
    if [[ -f mesh.metallib ]]; then cp mesh.metallib p6.metallib; else shader p6 "$src/p6.metal"; fi
fi
if want rate; then
    build inverse rate_inverse_probe
    cp "$root/inputs/logs/sheng-metal4-p26/run.hCsdoeMZ/stage/inverse-arm64e" old-arm64e
    echo 'a675ea39632710d25ac7d690a10dfdb6b070872ce05a37284b92d9deccaa4942  old-arm64e' | shasum -a 256 -c -
fi
if want sparse; then shader access "$src/access.metal"; build access access_probe; fi
if want link; then
    shader p5a "$src/p5a.metal"
    build p5a p5a_archive_probe
    zip=performing-calculations-on-a-gpu.zip
    (cd "$apple" && awk -v z="$zip" '$2==z {print; n++} END {exit n!=1}' SHA256SUMS | shasum -a 256 -c -)
    unzip -p "$apple/$zip" MetalComputeBasic/add.metal >../apple-add.metal
    shader apple-add ../apple-add.metal
    build apple-add p34_apple_add
fi
if want ml; then build p9 p9_ml_htp_probe; fi
if want rt; then
    cp "$root/inputs/logs/sheng-panels/p7/rt_gpu_parity.metallib" .
    build rt rt_gpu_parity
fi
if want regression; then
    for name in p3 p7 p8; do shader "$name" "$src/$name.metal"; done
    build p3 p3_semantics_probe
    build p6 p6_shader_probe
    build p7 p7_gpudriven_probe
    build p8 p8_renderfx_probe -framework MetalFX
fi
if want regression || want steady; then shader q1 "$src/q1.metal"; build q1 q1_diag_probe; fi
