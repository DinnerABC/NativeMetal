#!/bin/bash
set -euo pipefail
unset SDKROOT
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
src=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$1"
cd "$1"
xcrun metal -fmodules-cache-path="$PWD/modules" -std=metal4.0 -c "$src/access.metal" -o access.air
xcrun metallib access.air -o access.metallib
xcrun clang++ -std=c++20 -fobjc-arc -O2 -Wall -Wextra -Werror -arch arm64e -mmacosx-version-min=27 \
  -framework Metal -framework Foundation -framework IOKit "$src/access_probe.mm" -o access-arm64e
codesign -fs - --pagesize 4096 access-arm64e
codesign --verify --strict access-arm64e
shasum -a 256 access-arm64e access.metallib > access.sha256
