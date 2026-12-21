#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Exclusive core-1 reservation only. No service orchestration.
set -euo pipefail
: "${GPU0:?}" "${GPU1:?}" "${GPU_LOCK:?}" "${MODEL:?}" "${HELD:?}"
[[ "$GPU0" != "$GPU1" && "$GPU0" == GPU-* && "$GPU1" == GPU-* ]]
bin=$(realpath "$1")
prefix=$(realpath "$2")
mkdir "$3"
out=$(realpath "$3")
for cc in gcc g++; do
    flags=(-std=c11)
    if [[ $cc == g++ ]]; then flags=(-x c++ -std=c++17); fi
    "$cc" "${flags[@]}" -Wall -Wextra -Werror -O2 -I"$prefix/include" test/small_persistent/client.c \
        -L"$prefix/lib" -Wl,-rpath,"$prefix/lib" -linkleberry-small -pthread -o "$out/client-$cc"
done
python3 - "$HELD" <<'PY' >"$out/fixture"
import json, sys
with open(sys.argv[1]) as f:
    h = json.load(f)
if (h['revision'] != '885d78bfca61a7e9a498e33cfa7ad35850533b8c'
        or h['prefill_profile'] != 'native-nvfp4x4-f32-v1'
        or h['continuation'] != 'scalar-stripe-v1'
        or len(h['prompts'][0]) != 8192 or len(h['runs'][0]['tokens']) != 512):
    raise ValueError("Expected the pinned Held-plain oracle")
print(*h['prompts'][0], *h['runs'][0]['tokens'])
PY
args=()
if [[ ${4:-} == pair || ${4:-} == interleave ]]; then
    [[ $# -eq 4 || ($# -eq 5 && $4 == interleave && $5 =~ ^[123]$) ]] || exit 2
    python3 -B test/small_persistent/fixtures.py --dynamic=0 "$HELD" "$CODE" >"$out/panel"
    args+=("$out/panel")
elif [[ $# != 3 ]]; then
    exit 2
fi
sha256sum "$out/fixture" "${args[@]}" "$out"/client-* "$bin/boundaries" "$prefix"/lib/*.so >"$out/SHA256SUMS"
if [[ ${4:-} == interleave ]]; then args+=(--interleave "${5:-1}"); fi
exec 9>"$GPU_LOCK"
flock -n 9
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU0,$GPU1" OMP_NUM_THREADS=6
trap 'nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv' EXIT
ulimit -c 0
for client in "$bin/boundaries" "$out/client-gcc" "$out/client-g++"; do
    for gpu in "$GPU0" "$GPU1"; do
        INKLEBERRY_TEST_GPU_UUID=$gpu python3 -B tools/run_cuda_smoke.py "${CUDA_ROOT:-/usr/local/cuda-13.5}/lib64" /bin/true
    done
    extra=()
    if [[ $client != "$bin/boundaries" ]]; then extra=("${args[@]}"); fi
    timeout 15m "$client" "$MODEL" "$out/fixture" "${extra[@]}" >"$out/$(basename "$client").log"
done
