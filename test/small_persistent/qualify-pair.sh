#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Experimental P4, one reserved pair. Never control services from this test.
set -euo pipefail
: "${GPU0:?}" "${GPU1:?}" "${GPU_LOCK:?}" "${MODEL:?}" "${HELD:?}" "${CODE:?}"
[[ "$GPU0" != "$GPU1" && "$GPU0" == GPU-* && "$GPU1" == GPU-* ]]
bin=$(realpath "$1")
mode=${3:-pair}
program=pair
fixture=--pair
args=()
limit=15m
case $mode in
    pair) ;;
    wide) program=wide; args+=(--generation); fixture=--wide ;;
    queue-[012]) args+=("--$mode"); fixture="--dynamic=${mode#queue-}"; limit=25m ;;
    dynamic-[012]) args+=(--dynamic); fixture="--dynamic=${mode#dynamic-}" ;;
    aging) args+=(--aging); fixture=--generation ;;
    wide-aging) program=wide; args+=(--aging); fixture=--wide ;;
    interference) args+=(--interference); fixture=--generation ;;
    wide-interference) program=wide; args+=(--interference); fixture=--wide ;;
    generation) args+=(--generation); fixture=--generation ;;
    routes) program=capture; args+=(--generation); fixture=--generation ;;
    wide-routes) program=wide-capture; args+=(--generation); fixture=--wide ;;
    capture) program=capture ;;
    scan|restore|turnover|flow|packed) args+=("--$mode"); fixture=--scan ;;
    retention|serial|mixed) args+=("--$mode") ;;
    *) exit 2 ;;
esac
if [[ $# == 4 && $4 == --pinned && $mode =~ ^(queue-[012]|dynamic-[012]|wide|aging|wide-aging|routes|wide-routes|generation|interference|wide-interference|packed|flow)$ ]]; then
    args+=(--pinned)
elif [[ $# -gt 3 ]]; then
    exit 2
fi
mkdir "$2"
out=$(realpath "$2")
python3 -B test/small_persistent/fixtures.py "$fixture" "$HELD" "$CODE" >"$out/requests"
(cd "$bin" && sha256sum -c SHA256SUMS)
sha256sum "$bin/$program" "$out/requests" >"$out/inputs.sha256"
exec 9>>"$GPU_LOCK"
flock -n 9
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU0,$GPU1" OMP_NUM_THREADS=6
trap 'nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv' EXIT
for gpu in "$GPU0" "$GPU1"; do
    INKLEBERRY_TEST_GPU_UUID=$gpu python3 -B tools/run_cuda_smoke.py "${CUDA_ROOT:-/usr/local/cuda-13.5}/lib64" /bin/true
done
ulimit -c 0
model=$(realpath "$MODEL")
(cd "$out" && timeout "$limit" "$bin/$program" "$model" requests "${args[@]}") 2>&1 | tee "$out/results"
python3 -B test/small_persistent/pair_report.py "$out/results" "$mode" | tee "$out/summary"
