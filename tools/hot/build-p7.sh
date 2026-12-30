#!/bin/bash
set -euo pipefail
unset SDKROOT
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
src=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$1"
cd "$1"
xcrun metal -fmodules-cache-path="$PWD/modules" -std=metal4.0 -c "$src/p7.metal" -o p7.air
xcrun metallib p7.air -o p7.metallib
for arch in arm64 arm64e; do
    name=p7-$arch
    xcrun clang++ -std=c++20 -fobjc-arc -O2 -Wall -Wextra -Werror -arch "$arch" -mmacosx-version-min=27 \
      -framework Metal -framework Foundation -framework IOKit "$src/p7_gpudriven_probe.mm" -o "$name"
    codesign -fs - --pagesize 4096 "$name"
    codesign --verify --strict "$name"
    file "$name"
done
shasum -a 256 p7-arm64 p7-arm64e p7.metallib > p7.sha256
