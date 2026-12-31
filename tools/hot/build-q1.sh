#!/bin/bash
set -euo pipefail
unset SDKROOT
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
src=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$1"
cd "$1"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
xcrun metal -fmodules-cache-path="$work/modules" -std=metal4.0 -c "$src/q1.metal" -o "$work/q1.air"
xcrun metallib "$work/q1.air" -o q1.metallib
for arch in arm64 arm64e; do
    name=q1-$arch
    xcrun clang++ -std=c++20 -fobjc-arc -O2 -Wall -Wextra -Werror -arch "$arch" -mmacosx-version-min=27 \
      -framework Metal -framework Foundation -framework IOKit "$src/q1_diag_probe.mm" -o "$name"
    codesign -fs - --pagesize 4096 "$name"
    codesign --verify --strict "$name"
    file "$name"
done
shasum -a 256 q1-arm64 q1-arm64e q1.metallib > q1.sha256
shasum -a 256 q1-arm64e q1.metallib > tablet.sha256
