#!/bin/bash
# Run from this managed worktree only. No system build or installation.
set -euo pipefail
unset SDKROOT PYTHONOPTIMIZE
src=$(cd "$(dirname "$0")" && pwd)
driver=$(cd "$src/../.." && pwd)
root=$(cd "$driver/../.." && pwd)
logs=$root/inputs/logs
py=/opt/homebrew/opt/python@3.14/bin/python3.14
suite=${1:-all}
case "$suite" in
  report) exec "$py" -B "$src/p26-report.py" "$2" "${3:-all}";;
  all|focus|perf|graphics|sparse|link|rate|ml|rt|regression|steady) ;;
  *) echo 'usage: bash tools/hot/p26.sh [all|focus|perf|graphics|sparse|link|rate|ml|rt|regression|steady|report DIR [SUITE]]'; exit 2;;
esac
cd "$driver"
test "$driver" = "$root/.worktrees/metal4-p27"
test "$(git branch --show-current)" = feat/metal4-p27-p35
test -z "$(git status --porcelain)"
git merge-base --is-ancestor 9c487bfdaa09ff56b3afb83d898dc52fe06ad179 HEAD
rev=$(git rev-parse HEAD)
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
export PATH="/opt/homebrew/opt/rustup/bin:$PATH" CARGO_NET_OFFLINE=true PIP_NO_INDEX=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$logs/sheng-metal4-p26" "$logs/sheng-metal4-p35"
out=$(mktemp -d "$logs/sheng-metal4-p35/run.XXXXXXXX")
echo "output=$out"
echo "$rev" >"$out/head"
echo "$suite" >"$out/suite"
trap 'echo "Failure at line $LINENO. See $out" >&2' ERR
cache=$logs/sheng-metal4-p12/plugin
lock=$logs/sheng-metal4-p26/plugin.lock
mkdir "$lock" || { echo "Build busy, check $lock"; exit 3; }
trap 'rmdir "$lock"' EXIT
tree=$root/UniXNU/out/sheng/macos-27.3-26C5035r/sheng_macos/tree
echo 'Building signed plugin and running host tests'
(
  cd "$cache"
  "$py" scripts/build-native-metal-plugin.py --target macos27 --pagesize 16384 --source "$driver" \
    --out "$out/NativeAdrenoMetal.bundle" --no-seed-cache
) >"$out/plugin.log" 2>&1 &
build=$!
host=0
CARGO_TARGET_DIR="$out/cargo" NMV2_OBJC_TEST_FILTER=metal4 NATIVE_METAL_LOG_CACHE=1 \
 NM_MESA_SRC="$tree/.cache/mesa-work" NM_MESA_BUILD="$tree/build/mesa-compiler-host" \
 "$py" -B tools/run_objc_tests.py >"$out/host.log" 2>&1 || host=$?
wait "$build"
test "$host" = 0
grep 'ALL NMV2 OBJC++ HOST RUNTIME TESTS PASSED' "$out/host.log"
"$py" - "$out" "$rev" <<'PY'
import hashlib,json,sys
from pathlib import Path
d=Path(sys.argv[1])
r=json.loads((d/'bundle-receipt.json').read_text())
assert r['driver_rev']==sys.argv[2] and r['target']=='macos27'
assert r['signed_executable_sha256']==hashlib.sha256((d/'NativeAdrenoMetal.bundle/Contents/MacOS/NativeAdrenoMetal').read_bytes()).hexdigest()
PY
echo 'Preparing signed probes'
bash "$src/p26-probes.sh" "$out" "$suite" >"$out/probes.log" 2>&1
test "$rev" = "$(git rev-parse HEAD)"
test -z "$(git status --porcelain)"
echo "Testing $suite"
rc=0
bash "$src/p26-live.sh" "$out" "$suite" || rc=$?
"$py" -B "$src/p26-report.py" "$out" "$suite" | tee "$out/report.log"
exit "$rc"
