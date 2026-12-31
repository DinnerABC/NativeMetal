#!/bin/bash
set -euo pipefail
unset SDKROOT
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
src=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$1"
cd "$1"
xcrun clang++ -std=c++20 -fobjc-arc -O2 -Wall -Wextra -Werror -arch arm64e -mmacosx-version-min=27 \
  -framework Metal -framework Foundation -framework IOKit "$src/p9_ml_htp_probe.mm" -o p9-arm64e
codesign -fs - --pagesize 4096 p9-arm64e
codesign --verify --strict p9-arm64e
file p9-arm64e
shasum -a 256 p9-arm64e > tablet.sha256
