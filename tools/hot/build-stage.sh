#!/bin/bash
set -euo pipefail
unset SDKROOT
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
src=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$1"
cd "$1"
xcrun metal -fmodules-cache-path="$PWD/modules" -std=metal4.0 -c "$src/stage_tiles.metal" -o stage.air
xcrun metallib stage.air -o stage.metallib
xcrun metal -fmodules-cache-path="$PWD/modules" -std=metal4.0 -c "$src/p6.metal" -o mesh.air
xcrun metallib mesh.air -o mesh.metallib
xcrun clang++ -std=c++20 -fobjc-arc -O2 -Wall -Wextra -Werror -arch arm64e -mmacosx-version-min=27 \
  -framework Metal -framework Foundation -framework IOKit "$src/stage_probe.mm" -o stage-arm64e
codesign -fs - --pagesize 4096 stage-arm64e
codesign --verify --strict stage-arm64e
shasum -a 256 stage-arm64e stage.metallib mesh.metallib > stage.sha256
