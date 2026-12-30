#!/bin/bash
set -euo pipefail
unset SDKROOT
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
src=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$1"
cd "$1"
xcrun metal -fmodules-cache-path="$PWD/modules" -std=metal4.0 -c "$src/p6.metal" -o p6.air
xcrun metallib p6.air -o p6.metallib
for arch in arm64 arm64e; do
    name=p6-$arch
    xcrun clang++ -std=c++20 -fobjc-arc -O2 -Wall -Wextra -Werror -arch "$arch" -mmacosx-version-min=27 \
      -framework Metal -framework Foundation -framework IOKit "$src/p6_shader_probe.mm" -o "$name"
    codesign -fs - --pagesize 4096 "$name"
    codesign --verify --strict "$name"
    file "$name"
done
shasum -a 256 p6-arm64 p6-arm64e p6.metallib > p6.sha256
