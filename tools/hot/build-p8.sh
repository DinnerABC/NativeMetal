#!/bin/bash
set -euo pipefail
unset SDKROOT
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
src=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$1"
cd "$1"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
xcrun metal -fmodules-cache-path="$work/modules" -std=metal4.0 -c "$src/p8.metal" -o "$work/p8.air"
xcrun metallib "$work/p8.air" -o p8.metallib
for arch in arm64 arm64e; do
    name=p8-$arch
    xcrun clang++ -std=c++20 -fobjc-arc -O2 -Wall -Wextra -Werror -arch "$arch" -mmacosx-version-min=27 \
      -framework Metal -framework Foundation -framework MetalFX -framework IOKit "$src/p8_renderfx_probe.mm" -o "$name"
    codesign -fs - --pagesize 4096 "$name"
    codesign --verify --strict "$name"
    file "$name"
done
shasum -a 256 p8-arm64 p8-arm64e p8.metallib > p8.sha256
