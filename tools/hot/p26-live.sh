#!/bin/bash
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$src/../../../.." && pwd)
suite=${2:-all}
case "$suite" in all|focus|perf|graphics|sparse|link|rate|ml|rt|regression|steady) ;; *) exit 2;; esac
cd "$1"
test ! -e remote
base="$root/inputs/logs/sheng-metal4-p26/run.Nz12XsGq"
cd stage
cp -R ../NativeAdrenoMetal.bundle .
cp "$src/p26-device.sh" run.sh
if [[ $suite == all || $suite == focus || $suite == perf ]]; then
cp -R "$root/inputs/logs/sheng-metal4-p70/run.3lz8QNJy/NativeAdrenoMetal.bundle" P70.bundle
echo '5a65b536d954930191960c078a06e4c8f142cfa752f70457927fa92bf797dcac  P70.bundle/Contents/MacOS/NativeAdrenoMetal' | shasum -a 256 -c -
fi
if [[ $suite == all || $suite == focus || $suite == rate ]]; then
cp -R "$base/NativeAdrenoMetal.bundle" Base.bundle
echo 'f68ec2bf2275f6b8d0ae77848fa3ca424e769a5cb721644c6a2c31f442cb4685  Base.bundle/Contents/MacOS/NativeAdrenoMetal' | shasum -a 256 -c -
fi
shopt -s nullglob
shasum -a 256 *-arm64e *.metallib *.bundle/Contents/MacOS/NativeAdrenoMetal run.sh >checks
cd ..
host="${SHENG_SSH_TARGET:?Set SHENG_SSH_TARGET to user@host}"
opt=(-o StrictHostKeyChecking=yes -o BatchMode=yes -o IdentitiesOnly=yes -o ConnectTimeout=8 -i "$root/inputs/installation/ssh-dev/id_ed25519")
dir=$(ssh "${opt[@]}" "$host" 'mktemp -d /private/tmp/sheng-m4.XXXXXXXX')
[[ $dir =~ ^/private/tmp/sheng-m4\.[a-zA-Z0-9]+$ ]]
echo "$dir" >remote
scp -qr "${opt[@]}" stage/* "$host:$dir/"
rc=0
ssh "${opt[@]}" "$host" "cd $dir && bash run.sh $suite" > live.log 2>&1 || rc=$?
scp -qr "${opt[@]}" "$host:$dir/result" .
cat live.log
exit "$rc"
