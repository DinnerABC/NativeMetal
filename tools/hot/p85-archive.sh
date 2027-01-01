#!/bin/bash
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$src/../../../.." && pwd)
out=$1
host="${SHENG_SSH_TARGET:?Set SHENG_SSH_TARGET to user@host}"
opt=(-o StrictHostKeyChecking=yes -o BatchMode=yes -o IdentitiesOnly=yes -o ConnectTimeout=25 -i "$root/inputs/installation/ssh-dev/id_ed25519")
dir=$(cat "$out/mb.remote")
[[ $dir =~ ^/private/tmp/sheng-p85\.[a-zA-Z0-9]+$ ]]
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
xcrun clang++ -std=c++20 -fobjc-arc -target arm64e-apple-macos27.0 "$src/p85-archive.mm" -framework Foundation -framework Metal -framework IOKit -o "$out/extra"
codesign -fs - --pagesize 4096 "$out/extra"
scp -q "${opt[@]}" "$out/extra" "$host:$dir/"
ssh "${opt[@]}" "$host" "cd $dir && bash -s" <<'REMOTE'
set -eu
export NATIVE_METAL_DISABLE_DISK_CACHE=1
if test -d NativeAdrenoMetal.bundle; then
 export NATIVE_ADRENO_METAL_FORCE_PUBLISH=1
 ./extra "$PWD/NativeAdrenoMetal.bundle/Contents/MacOS/NativeAdrenoMetal"
else
 ./extra
fi
REMOTE
