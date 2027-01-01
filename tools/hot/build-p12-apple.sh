#!/bin/bash
set -eu
unset SDKROOT
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
src=$(cd "$(dirname "$0")" && pwd)
lib=$(cd "$1" && pwd)
z=adjusting-the-level-of-detail-using-metal-mesh-shaders.zip
(cd "$lib" && awk -v z="$z" '$2==z {print; n++} END {exit n!=1}' SHA256SUMS | shasum -a 256 -c -)
mkdir "$2"
cd "$2"
for f in AAPLShaderTypes.h AAPLShaders.metal; do unzip -p "$lib/$z" "MeshShadersMetalCPP/Renderer/$f" >"$f"; done
xcrun metal -fmodules-cache-path="$PWD/modules" -std=metal4.0 -c AAPLShaders.metal -o apple-mesh.air
xcrun metallib apple-mesh.air -o apple-mesh.metallib
sed "/Foundation\/Foundation.hpp/d" AAPLShaderTypes.h >HostTypes.h
xcrun clang++ -fobjc-arc -std=c++20 -arch arm64e -O2 -mmacosx-version-min=27 -I. -I"$src" -framework Foundation -framework Metal -framework IOKit "$src/p12_apple_mesh.mm" -o apple-mesh-arm64e
codesign -fs - --pagesize 4096 apple-mesh-arm64e
codesign --verify --strict apple-mesh-arm64e
