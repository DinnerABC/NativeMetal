#!/bin/bash
set -euo pipefail
unset SDKROOT
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
src=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$1"
cd "$1"
xcrun metal -fmodules-cache-path="$PWD/modules" -std=metal4.0 -c "$src/sparse.metal" -o sparse.air
xcrun metallib sparse.air -o sparse.metallib
xcrun clang++ -std=c++20 -fobjc-arc -O2 -Wall -Wextra -Werror -arch arm64e -mmacosx-version-min=27 \
  -framework Metal -framework Foundation -framework IOKit "$src/sparse_probe.mm" -o sparse-arm64e
codesign -fs - --pagesize 4096 sparse-arm64e
codesign --verify --strict sparse-arm64e
shasum -a 256 sparse-arm64e sparse.metallib > sparse.sha256
