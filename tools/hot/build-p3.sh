#!/bin/bash
set -euo pipefail
unset SDKROOT
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
src=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$1"
cd "$1"
xcrun metal -fmodules-cache-path="$PWD/modules" -std=metal4.0 -c "$src/p3.metal" -o p3.air
xcrun metallib p3.air -o p3.metallib
for arch in arm64 arm64e; do
    name=p3-$arch
    xcrun clang++ -std=c++20 -fobjc-arc -O2 -Wall -Wextra -Werror -arch "$arch" -mmacosx-version-min=27 \
      -framework Metal -framework Foundation -framework IOKit "$src/p3_semantics_probe.mm" -o "$name"
    codesign -fs - --pagesize 4096 "$name"
    codesign --verify --strict "$name"
    file "$name"
done
shasum -a 256 p3-arm64 p3-arm64e p3.metallib > p3.sha256
