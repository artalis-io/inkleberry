#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
out=$(realpath "$1")
cuda=${CUDA_ROOT:-/usr/local/cuda-13.5}
make small-preflight
if [[ ! -e $out ]];then
    INKLEBERRY_SMALL_PERSISTENT=1 bash test/inkling2_small_build.sh "$out"
fi
(cd "$out" && sha256sum -c SHA256SUMS)
flags=(LONG_PROMPT EXTENDED_PROMPT RESIDENT_FRAMES MACRO_PROMPT PASS_22016 VERIFY_ROWS LOOKUP_TARGET GREEDY_LANES PARALLEL_SOFTCAP DEVICE_ROWS ATTENTION_TILE=512 WIDE_DENSE ROW_DOTS PARALLEL_ROWS ROW_LIMIT=8)
source_name=${2:-run}
case $source_name in
    pair) target=pair; flags+=(PAIR_ROWS) ;;
    wide) target=wide; source_name=pair; flags+=(PAIR_ROWS WIDE_WORKER) ;;
    wide-capture) target=wide-capture; source_name=pair; flags+=(PAIR_ROWS WIDE_WORKER CACHE_CAPTURE) ;;
    capture) target=capture; source_name=pair; flags+=(PAIR_ROWS CACHE_CAPTURE) ;;
    run|boundaries|faults) target=${2:-run} ;;
    *) exit 2 ;;
esac
"${CC:-gcc}" -std=c11 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -fopenmp -flto \
    -Iinclude -Isrc -Isrc/core -Isrc/engine -Isrc/infer -Isrc/model -Isrc/cpu -Isrc/platform -Itest -I.build -I"$out" -I"$cuda/include" \
    "${flags[@]/#/-DIFN_SMALL_}" -DIFN_CPU_HAVE_AVX2 "test/small_persistent/${source_name}.c" \
    test/inkling2_small_moe.c src/cpu/attention.c "$out/decoder_exp.c" src/cpu/forward.c \
    src/cpu/weights.c src/cpu/weight_decode.c src/cpu/simd.c "$out/small-avx2.o" \
    src/engine/small/plan.c src/engine/small/greedy.c src/model/small/{small_checkpoint,mapped}.c libinkleberry.a \
    -L"$out" -L"$cuda/lib64" -Wl,-rpath,\$ORIGIN -Wl,-rpath,"$cuda/lib64" \
    -l:persistent.so -l:frame.so -l:stage.so -lcudart -lm -o "$out/$target"
