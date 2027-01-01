#!/bin/bash
set -eu
src="${METALBENCH_ROOT:?Set METALBENCH_ROOT to the MetalBench checkout}"/Sources
hot=$PWD/tools/hot
mkdir -p "$1"; cd "$1"
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
flags=(-target arm64e-apple-macos27.0 -sdk "$(xcrun --show-sdk-path)" -swift-version 5 -module-cache-path "$PWD/modules" -I "$PWD" -whole-module-optimization)
for mod in MetalBenchCore Metal3Suite Metal4Suite; do
 xcrun swiftc "${flags[@]}" -parse-as-library -emit-module -module-name "$mod" -c "$src/$mod/"*.swift -o "$mod.o"
done
echo '#import <Metal/Metal.h>
id<MTLDevice> probeDevice(void);' >bridge.h
echo '#include "hot_device.h"
id<MTLDevice> probeDevice(void) { const char *p=getenv("NM_TEST_PLUGIN"); return p ? create_device(p,NULL) : nil; }' >bridge.m
xcrun clang -target arm64e-apple-macos27.0 -fobjc-arc -fmodules-cache-path="$PWD/modules" -I "$hot" -c bridge.m -o bridge.o
sed 's/guard let device = MTLCreateSystemDefaultDevice()/guard let device = probeDevice()/' "$src/MetalBenchCLI/main.swift" >main.swift
xcrun swiftc "${flags[@]}" -import-objc-header bridge.h main.swift *.o -framework IOKit -framework Metal -framework MetalFX -framework MetalKit -o bench70
codesign -fs - --pagesize 4096 bench70
