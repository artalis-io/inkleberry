#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run only under an exclusive reservation on the two designated devices.
set -euo pipefail
umask 077
: "${GPU0:?}" "${GPU1:?}" "${GPU_LOCK:?}" "${MODEL:?}"
[[ "$GPU0" != "$GPU1" && "$GPU0" == GPU-* && "$GPU1" == GPU-* ]]
bin=$(realpath "$1")
ref=$(realpath "$2")
mkdir "$3"
out=$(realpath "$3")
mode=$4
extra=()
if [[ $# == 5 && $5 == --pinned ]]; then extra=(--pinned); elif [[ $# != 4 ]]; then exit 2; fi
prefix=()
program=pair
fixture=()
request=$mode
case $mode in
    parity) ;;
    wide) program=wide; fixture=(--wide); request=parity ;;
    timeline)
        prefix=(nsys profile --sample=none --cpuctxsw=none "--trace=cuda,nvtx"
                --capture-range=cudaProfilerApi --capture-range-end=stop --export=sqlite
                -o "$out/trace") ;;
    *) exit 2 ;;
esac
python3 -B test/small_persistent/parity.py "$ref" "${fixture[@]}" >"$out/requests"
(cd "$bin" && sha256sum -c SHA256SUMS)
sha256sum "$bin/$program" "$out/requests" "$ref" >"$out/inputs.sha256"
exec 9>>"$GPU_LOCK"
flock -n 9
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU0,$GPU1" OMP_NUM_THREADS=6
trap 'nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv' EXIT
for gpu in "$GPU0" "$GPU1"; do
    INKLEBERRY_TEST_GPU_UUID=$gpu python3 -B tools/run_cuda_smoke.py "${CUDA_ROOT:-/usr/local/cuda-13.5}/lib64" /bin/true
done
ulimit -c 0
model=$(realpath "$MODEL")
(cd "$out" && timeout 15m "${prefix[@]}" "$bin/$program" "$model" requests "--$request" "${extra[@]}") 2>&1 | tee "$out/results"
python3 -B test/small_persistent/parity.py "$ref" "${fixture[@]}" "$out/results" "$mode" | tee "$out/summary"
