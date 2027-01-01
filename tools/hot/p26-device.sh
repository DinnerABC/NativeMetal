#!/bin/bash
set -euo pipefail
ulimit -c 0
boot=$(sysctl -n kern.bootsessionuuid)
echo "boot=$boot"
verify(){
  test "$boot" = "$(sysctl -n kern.bootsessionuuid)"
  echo '872635381ce5f19ce94777473374004d20faacbe546d3769b6018891ea5615af  /System/Library/Extensions/NativeAdrenoMetal.bundle/Contents/MacOS/NativeAdrenoMetal' | shasum -a 256 -c -
  shasum -a 256 -c checks >/dev/null
}
verify
trap 'verify; echo "end=$(sysctl -n kern.bootsessionuuid)"' EXIT
for f in *-arm64e *.bundle; do codesign --verify --strict "$f"; done
if pgrep -ix 'dmhost|ns2apple'; then exit 4; fi
export NATIVE_ADRENO_METAL_FORCE_PUBLISH=1 NATIVE_METAL_DISABLE_DISK_CACHE=1
execpath=Contents/MacOS/NativeAdrenoMetal
driver="$PWD/NativeAdrenoMetal.bundle/$execpath"
base="$PWD/Base.bundle/$execpath"
mkdir result
failed=0
run(){
  local name=$1 rc=0
  shift
  "$@" >"result/$name.log" 2>&1 || rc=$?
  echo "$name $rc" | tee -a result/status
  if ((rc)); then tail -6 "result/$name.log"; failed=1; fi
  if ((rc>=128)); then exit "$rc"; fi
}
q1(){ (cd "$1" && "$OLDPWD/q1-arm64e" "$driver" "$2"); }
suite=${1:-all}
if [[ $suite == all || $suite == focus || $suite == perf ]]; then
  for i in {1..6}; do
    # Rotate three lanes and reverse order, balancing thermal and start effects.
    case $i in
      1) order="base new classic";; 2) order="classic new base";;
      3) order="new classic base";; 4) order="base classic new";;
      5) order="classic base new";; 6) order="new base classic";;
    esac
    for lane in $order; do
      path=$driver; api=metal4
      if [[ $lane == base ]]; then path="$PWD/P70.bundle/$execpath"; fi
      if [[ $lane == classic ]]; then api=classic; fi
      run "$i-$lane" env NM_TEST_PLUGIN="$path" NM_GPU_TIMESTAMPS=1 ./bench-arm64e --metallib ./paired.metallib --backend "$api" --warmup 30 --iters 300 --only draw_1,draw_64,draw_256,draw_1024 --json "result/$i-$lane.json"
    done
  done
fi
if [[ $suite == all || $suite == graphics ]]; then
  run triangle ./p11-arm64e "$driver"
  run msaa env NM_P20_MSAA=1 ./p11-arm64e "$driver"
  run transient env NM_P28_TRANSIENT=1 NM_P20_MSAA=1 ./p11-arm64e "$driver"
  run layered env NM_P36_LAYERED=1 ./p11-arm64e "$driver"
  run indexed env NM_P36_LAYERED=1 NM_P55_INDEXED=1 ./p11-arm64e "$driver"
  run combined env NM_P37_DEPTH=1 NM_P37_STENCIL=1 ./p11-arm64e "$driver"
  run zspill env NM_P37_DEPTH=1 ./p11-arm64e "$driver"
  run sspill env NM_P37_STENCIL=1 ./p11-arm64e "$driver"
  run mesh ./apple-mesh-arm64e "$driver"
  run tile ./stage-arm64e "$driver"
  run tile_sparse env NATIVE_METAL_EXPERIMENTAL_PLACEMENT=1 ./stage-arm64e "$driver"
fi
if [[ $suite == all || $suite == sparse ]]; then
  run sparse ./access-arm64e "$driver"
fi
if [[ $suite == all || $suite == link ]]; then
  run reflect ./apple-add-arm64e "$driver"
  run link env NM_P15_APPEND=1 ./p5a-arm64e write append.archive "$driver"
fi
if [[ $suite == all || $suite == rate || $suite == focus ]]; then
  mkdir air pso
  cache=(env NATIVE_METAL_DISABLE_DISK_CACHE=0 NATIVE_METAL_DISABLE_SEED_CACHE=1
         NATIVE_METAL_DISABLE_PSO_DISK_CACHE=0 NATIVE_METAL_PSO_CACHE_DIR="$PWD/pso" NATIVE_METAL_CACHE_DIR="$PWD/air" NATIVE_METAL_LOG_CACHE=1)
  run oldrate "${cache[@]}" ./old-arm64e "$base"
  find air -type f -print | sort >result/old.keys
  run rate "${cache[@]}" ./inverse-arm64e "$driver"
  find air -type f -print | sort >result/new.keys
  run warm "${cache[@]}" ./inverse-arm64e "$driver"
fi
if [[ $suite == all || $suite == ml ]]; then
  run gpu env NM_MTL4_ML_GPU_UNARY=1 ./p9-arm64e "$driver" gpu-unary
  for mode in auto fused; do run "$mode" ./p9-arm64e "$driver" "$mode-unary"; done
fi
if [[ $suite == all || $suite == rt ]]; then
  run hwrt env NM_A740_LOG_LEAVES=1 ./rt-arm64e rt_gpu_parity.metallib result/hw "$driver"
  run rt env NM_A740_HW_LEAF=0 ./rt-arm64e rt_gpu_parity.metallib result/sheng "$driver"
fi
if [[ $suite == all || $suite == regression ]]; then
  run time ./p3-arm64e "$driver"
  for phase in write read; do run "$phase" ./p6-arm64e "$phase" test.archive "$driver"; done
  run queue ./p7-arm64e "$driver"
  run depth ./p8-arm64e "$driver"
  mkdir gmem sysmem
  NM_V2_BREADCRUMB=1 run gmem q1 gmem breadcrumb
  NATIVE_METAL_FORCE_SYSMEM=1 NM_V2_BREADCRUMB=1 run sysmem q1 sysmem breadcrumb
fi
if [[ $suite == all || $suite == regression || $suite == steady ]]; then
  mkdir result/frames
  cp q1.metallib result/
  run steady q1 result/frames installed
fi
test -s result/status
exit "$failed"
