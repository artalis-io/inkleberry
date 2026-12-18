#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Experimental RTX PRO 6000 Blackwell Max-Q gate. Run from a source checkout.
set -euo pipefail
if [[ $# != 9 ]]; then
    echo "usage: $0 libraries model receipt capture residuals code.json held.json output-dir campaign-lock" >&2
    exit 2
fi
: "${INKLEBERRY_TEST_GPU_UUID:?select an idle RTX PRO 6000 Blackwell Max-Q}"
b=$(realpath "$1")
out=$8
cuda=${CUDA_ROOT:-/usr/local/cuda-13.5}
mkdir "$out"
export PYTHONPATH="$PWD/test:$PWD/tools" OPENBLAS_NUM_THREADS=3
export INKLEBERRY_TEST_TIMEOUT_SECONDS=900 INKLEBERRY_TEST_GUARD_STDERR=1
guard() {
    python3 -B tools/run_cuda_smoke.py "$cuda/lib64" python3 -B "$@"
}
"$cuda/bin/nvcc" -std=c++20 -O3 -gencode arch=compute_120a,code=sm_120a \
    -Itest -Icuda -Isrc test/inkling2_small_nvfp4.cu -lcublas -lcublasLt -o "$out/probe"
exec 9>"$9"
flock -w 3600 9
guard test/inkling2_small_cuda_state.py "$b/exact.so" --wide-dense --long-prompt >"$out/exact.log"
guard test/inkling2_small_cuda_route.py "$b/maya1.so" --overlap --reuse 4 --rows 1023 >"$out/route.log"
for lib in plain qkv; do
    guard test/inkling2_small_cuda_state.py "$b/$lib.so" --direct-chunk >"$out/$lib-causal.log"
    guard test/inkling2_small_contract.py "$b/$lib.so" "$2" "$3" "$out/probe" "$4" "$5" \
        --family "$6" --family "$7" >"$out/$lib.json"
done
sha256sum "$out"/{plain.json,qkv.json,probe} "$b"/{exact,maya1,plain,qkv}.so
