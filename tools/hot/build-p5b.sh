#!/bin/bash
set -euo pipefail
unset SDKROOT
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
src=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$1"
cd "$1"
xcrun metal -fmodules-cache-path="$PWD/modules" -std=metal4.0 -c "$src/p5b.metal" -o p5b.air
xcrun metallib p5b.air -o p5b.metallib
for arch in arm64 arm64e; do
    name=p5b-$arch
    xcrun clang++ -std=c++20 -fobjc-arc -O2 -Wall -Wextra -Werror -arch "$arch" -mmacosx-version-min=27 \
      -framework Metal -framework Foundation -framework IOKit "$src/p5b_render_ext_probe.mm" -o "$name"
    codesign -fs - --pagesize 4096 "$name"
    codesign --verify --strict "$name"
    file "$name"
done
shasum -a 256 p5b-arm64 p5b-arm64e p5b.metallib > p5b.sha256
