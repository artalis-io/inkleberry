#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
out=$(realpath "$1")
cuda=${CUDA_ROOT:-/usr/local/cuda-13.5}
make small-preflight
if [[ ! -e $out ]];then
    INKLEBERRY_SMALL_PERSISTENT=1 bash experimental/small/devices.sh "$out"
fi
(cd "$out" && sha256sum -c SHA256SUMS)
source experimental/small/profile.sh
flags=("${cpu[@]}")
source_name=${2:-run}
vision_libs=()
case $source_name in
    vision)
        target=vision
        flags+=(VISION_PROBE)
        make -j4 CUDA_ROOT="$cuda" CUDA_ARCH=120a gpu
        vision_libs=(libinkleberry-gpu.a -lcublas -L"$cuda/lib64/stubs" -lcuda -lstdc++ -lpthread)
        ;;
    pair) target=pair; flags+=(PAIR_ROWS) ;;
    wide) target=wide; source_name=pair; flags+=(PAIR_ROWS WIDE_WORKER) ;;
    wide-capture) target=wide-capture; source_name=pair; flags+=(PAIR_ROWS WIDE_WORKER CACHE_CAPTURE) ;;
    capture) target=capture; source_name=pair; flags+=(PAIR_ROWS CACHE_CAPTURE) ;;
    run|boundaries|faults) target=${2:-run} ;;
    *) exit 2 ;;
esac
"${CC:-gcc}" -std=c11 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -fopenmp -flto \
    -Iinclude -Isrc -Isrc/core -Isrc/engine -Isrc/infer -Isrc/model -Isrc/cpu -Isrc/platform -Iexperimental/small/host -I.build -I"$cuda/include" \
    "${flags[@]/#/-DIFN_SMALL_}" -DIFN_CPU_HAVE_AVX2 "test/small_persistent/${source_name}.c" \
    experimental/small/host/inkling2_small_moe.c src/cpu/attention.c -DIFN_CPU_DEPTH4 src/cpu/operators.c \
    src/cpu/weights.c src/cpu/weight_decode.c src/cpu/simd.c "$out/small-avx2.o" \
    src/engine/small/plan.c src/engine/small/greedy.c src/model/small/{small_checkpoint,mapped}.c "${vision_libs[@]}" libinkleberry.a \
    -L"$out" -L"$cuda/lib64" -Wl,-rpath,\$ORIGIN -Wl,-rpath,"$cuda/lib64" \
    -l:persistent.so -l:frame.so -l:stage.so -lcudart -lm -o "$out/$target"
