#!/bin/bash
# Local Edge headless control; no changes to the user's profile.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$src/../../../.." && pwd)
out=$(mktemp -d "$root/inputs/logs/sheng-m85/web.XXXXXXXX")
host="${SHENG_SSH_TARGET:?Set SHENG_SSH_TARGET to user@host}"
opt=(-o StrictHostKeyChecking=yes -o BatchMode=yes -o IdentitiesOnly=yes -o ConnectTimeout=20 -i "$root/inputs/installation/ssh-dev/id_ed25519")
dir=$(ssh "${opt[@]}" "$host" 'mktemp -d /private/tmp/sheng-web.XXXXXXXX')
[[ $dir =~ ^/private/tmp/sheng-web\.[a-zA-Z0-9]+$ ]]
echo "$dir" >"$out/remote"
echo "$out"
scp -q "${opt[@]}" "$src/p85-web.html" "$host:$dir/"
ssh "${opt[@]}" "$host" "cd $dir && bash -s" <<'REMOTE' >"$out/dom" 2>"$out/edge.log"
set -eu
sysctl -n kern.bootsessionuuid
uptime
shasum -a256 /System/Library/Extensions/NativeAdrenoMetal.bundle/Contents/MacOS/NativeAdrenoMetal
"/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge" --headless --user-data-dir="$PWD/profile" --no-first-run --no-default-browser-check --disable-background-networking --disable-sync --dump-dom "file://$PWD/p85-web.html"
REMOTE
sed -n 's/.*<pre id="result">\(.*\)<\/pre>.*/\1/p' "$out/dom" >"$out/result.json"
grep -q '"error":0' "$out/result.json"
cat "$out/result.json"
