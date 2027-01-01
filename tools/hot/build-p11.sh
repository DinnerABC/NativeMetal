#!/bin/bash
set -euo pipefail
unset SDKROOT
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
src=$(cd "$(dirname "$0")" && pwd)
archive=$(cd "$1" && pwd)
zip=drawing-a-triangle-with-metal-4.zip
(cd "$archive" && awk -v f="$zip" '$2==f {print; n++} END {exit n!=1}' SHA256SUMS | shasum -a 256 -c -)
mkdir "$2"
cd "$2"
for f in ShaderTypes.h Shaders.metal; do unzip -p "$archive/$zip" "Shaders/$f" >"$f"; done
xcrun metal -fmodules-cache-path="$PWD/modules" -std=metal4.0 -c Shaders.metal -o triangle.air
xcrun metallib triangle.air -o triangle.metallib
xcrun clang++ -fobjc-arc -std=c++20 -arch arm64e -O2 -mmacosx-version-min=27 -I. \
    -framework Foundation -framework Metal -framework IOKit "$src/p11_parallel.mm" -o p11-arm64e
codesign -fs - --pagesize 4096 p11-arm64e
codesign --verify --strict p11-arm64e
