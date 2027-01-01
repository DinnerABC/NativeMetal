#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
root=$(cd ../.. && pwd)
l=$root/inputs/logs/sheng-m70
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
opt=(-o StrictHostKeyChecking=yes -o BatchMode=yes -o IdentitiesOnly=yes -o ConnectTimeout=8 -i "$root/inputs/installation/ssh-dev/id_ed25519")
dir=$(ssh "${opt[@]}" "$host" 'mktemp -d /private/tmp/sheng-p70.XXXXXXXX')
[[ $dir =~ ^/private/tmp/sheng-p70\.[a-zA-Z0-9]+$ ]]
echo "$dir" >"$out/mb.remote"
if [[ $mode == installed ]]; then
  METALBENCH_SSH_HOST=$host METALBENCH_SSH_KEY=$root/inputs/installation/ssh-dev/id_ed25519 METALBENCH_REMOTE_BIN=/Applications/MetalBench.app/Contents/MacOS/metalbench bash "$mb/ai_ssh_bench.sh" --quick --out "$dir/result.json" >"$out/report.md" 2>"$out/bench.log"
  scp -q "${opt[@]}" "$host:$dir/result.json" "$out/"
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
./bench70 ai-run --ai-stdout --quick --only probe,bench,visual --scenes 2,9 --ids texture_view_pool,tile_imageblock,tile_pipeline,gpu_driven_render,rt_dynamic_bvh_65k,simd_shuffle_ballot,io_command_queue,bvh_inline_ray,unified_bvh_and_trace,object_mesh_pipeline,geometry_mesh_shader,intersection_func_table,compute_simd_matmul --out "$PWD/result.json" >report.md
REMOTE
scp -q "${opt[@]}" "$host:$dir/result.json" "$host:$dir/report.md" "$out/"
fi
"$py" -B tools/hot/p70-report.py "$root"/inputs/logs/sheng-metalbench/20270101_154633/*.json "$out/result.json" "$mode" | tee "$out/comparison.txt"
