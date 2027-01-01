#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
root=$(cd ../.. && pwd)
l=$root/inputs/logs/sheng-m85
mb="${METALBENCH_ROOT:?Set METALBENCH_ROOT to the MetalBench checkout}"
py=/opt/homebrew/opt/python@3.14/bin/python3.14
mode=${1:-candidate}
case $mode in
 candidate)
   log=$(mktemp "$l/candidate.XXXXXXXX")
   bash tools/hot/p26.sh all | tee "$log"
   out=$(sed -n '1s/^output=//p' "$log");;
 targeted) out=$2; test "$(cat "$out/head")" = "$(git rev-parse HEAD)";;
 installed) bash "$l/installed.sh"; out=$(mktemp -d "$l/bench.XXXXXXXX");;
 *) exit 2;;
esac
echo "MetalBench $out"
host="${SHENG_SSH_TARGET:?Set SHENG_SSH_TARGET to user@host}"
opt=(-o StrictHostKeyChecking=yes -o BatchMode=yes -o IdentitiesOnly=yes -o ConnectTimeout=25 -i "$root/inputs/installation/ssh-dev/id_ed25519")
dir=$(ssh "${opt[@]}" "$host" 'mktemp -d /private/tmp/sheng-p85.XXXXXXXX')
[[ $dir =~ ^/private/tmp/sheng-p85\.[a-zA-Z0-9]+$ ]]
echo "$dir" >"$out/mb.remote"
if [[ $mode == installed ]]; then
  METALBENCH_SSH_HOST=$host METALBENCH_SSH_KEY=$root/inputs/installation/ssh-dev/id_ed25519 METALBENCH_REMOTE_BIN=/Applications/MetalBench.app/Contents/MacOS/metalbench bash "$mb/ai_ssh_bench.sh" --quick --out "$dir/result.json" >"$out/report.md" 2>"$out/bench.log"
  scp -q "${opt[@]}" "$host:$dir/result.json" "$out/"
  bash tools/hot/p85-web.sh >"$out/web.log" 2>&1 || echo "Edge control unavailable, see web.log"
else
  bash tools/hot/p70-cli.sh "$out/cli" >"$out/cli.log" 2>&1
scp -qr "${opt[@]}" "$out/cli/bench70" "$out/NativeAdrenoMetal.bundle" "$host:$dir/"
ssh "${opt[@]}" "$host" "cd $dir && bash -s" <<'REMOTE'
set -eu
ulimit -c 0
export NATIVE_ADRENO_METAL_FORCE_PUBLISH=1 NATIVE_METAL_DISABLE_DISK_CACHE=1
export NM_TEST_PLUGIN="$PWD/NativeAdrenoMetal.bundle/Contents/MacOS/NativeAdrenoMetal"
sysctl -n kern.bootsessionuuid
codesign --verify --strict "$NM_TEST_PLUGIN"
shasum -a 256 "$NM_TEST_PLUGIN"
./bench70 ai-run --ai-stdout --quick --only probe,bench,visual --scenes 2,9 --ids binary_archive,dynamic_library,visible_func_table,sparse_texture,barycentric_pull_model,sample_buffer,persistent_kernel_opts,mpp_matmul2d,rt_dynamic_bvh,rt_path_trace --out "$PWD/result.json" >report.md
REMOTE
scp -q "${opt[@]}" "$host:$dir/result.json" "$host:$dir/report.md" "$out/"
fi
bash tools/hot/p85-archive.sh "$out" >"$out/extra.log" 2>&1 || { tail -5 "$out/extra.log"; exit 1; }
"$py" -B tools/hot/p85-report.py "$root"/inputs/logs/sheng-m70/bench.J3JXYoB8/result.json "$out/result.json" "$mode" | tee "$out/comparison.txt"
