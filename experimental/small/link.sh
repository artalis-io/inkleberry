#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Shared linker for isolated qualification variants and pilot builds.
set -euo pipefail
worker=$3
library=$4
flags=("${@:5}")
out=$(realpath "$1")
cuda=${CUDA_ROOT:-/usr/local/cuda-13.5}
prefix=$2
mkdir -p "$prefix/include" "$prefix/lib"
(cd "$out" && sha256sum -c SHA256SUMS)
vision=()
libs=()
for flag in "${flags[@]}"; do
    if [[ $flag == VISION ]]; then
        objects=(.build/backend-{checked-weights,checked-prefill,vision-patch,vision-block,vision-fp32,kernels_gemv,kernels_inkling,kernels_dspark}.cuda.o)
        make -j6 CUDA_ROOT="$cuda" CUDA_ARCH=120a "${objects[@]}"
        vision=(src/infer/infer_vision_input.c src/engine/{vision_features,engine_vision_patch,engine_vision_block,engine_vision_encoder,engine_vision_cuda,device_cuda}.c "${objects[@]}")
        libs=(-lcublas -L"$cuda/lib64/stubs" -lcuda -lstdc++ -lpthread)
    fi
done
read -ra host <<<"$(sed -n 's/^HOST = //p' config/sources.mk)"
"${CC:-gcc}" -std=c11 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -fopenmp -flto \
    -shared -fPIC -ffunction-sections -fdata-sections -Wl,--gc-sections,--no-undefined,--version-script=src/infer/infer.exports \
    -Iinclude -Isrc -Isrc/core -Isrc/engine -Isrc/infer -Isrc/model -Isrc/cpu -Isrc/platform -Iexperimental/small/host -I.build -I"$cuda/include" \
    "${flags[@]/#/-DIFN_SMALL_}" -DIFN_CPU_HAVE_AVX2 -DIFN_INFER_COMMON_ONLY \
    "$worker" src/infer/small/provider.c src/infer/{infer,infer_lifecycle,infer_request,infer_inkling_io}.c \
    experimental/small/host/inkling2_small_moe.c src/cpu/attention.c -DIFN_CPU_DEPTH4 src/cpu/operators.c \
    src/cpu/weights.c src/cpu/weight_decode.c src/cpu/simd.c "$out/small-avx2.o" \
    src/engine/small/plan.c src/engine/small/greedy.c src/model/small/{small_checkpoint,mapped}.c "${host[@]}" "${vision[@]}" \
    -L"$out" -L"$cuda/lib64" -Wl,-rpath,\$ORIGIN -Wl,-rpath,"$cuda/lib64" \
    -l:persistent.so -l:frame.so -l:stage.so -lcudart "${libs[@]}" -lm -o "$prefix/lib/$library"
cp "$out"/{persistent,frame,stage}.so "$prefix/lib/"
cp include/ifn*.h "$prefix/include/"
