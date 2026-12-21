#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build the isolated Linux provider from a fresh P1 build.
set -euo pipefail
out=$(realpath "$1")
cuda=${CUDA_ROOT:-/usr/local/cuda-13.5}
prefix=$2
mkdir -p "$prefix/include" "$prefix/lib"
(cd "$out" && sha256sum -c SHA256SUMS)
flags=(LONG_PROMPT EXTENDED_PROMPT RESIDENT_FRAMES MACRO_PROMPT PASS_22016 VERIFY_ROWS LOOKUP_TARGET GREEDY_LANES PARALLEL_SOFTCAP DEVICE_ROWS ATTENTION_TILE=512 WIDE_DENSE ROW_DOTS PARALLEL_ROWS ROW_LIMIT=8)
[[ $# -le 3 || $3 == pair-interleave || $3 == pair-interleave-aging ]] || exit 2
worker=worker.c
library=libinkleberry-small.so
case ${3:-singleton} in
    pair-interleave-trace)
        flags+=(PAIR_ROWS INTERLEAVE=1 INTERLEAVE_START INTERLEAVE_TRACE)
        ;;
    pair-interleave-start)
        flags+=(PAIR_ROWS INTERLEAVE=1 INTERLEAVE_START)
        ;;
    test-terminal)
        worker=terminal_worker.c
        library=terminal-test-only.so
        flags+=(PAIR_ROWS INTERLEAVE=2)
        ;;
    singleton) ;;
    pair) flags+=(PAIR_ROWS) ;;
    pair-interleave|pair-interleave-aging)
        [[ ${4-1} =~ ^[123]$ && $# -le 4 ]] || exit 2
        flags+=(PAIR_ROWS "INTERLEAVE=${4-1}")
        if [[ $3 == pair-interleave-aging ]]; then flags+=(PAIR_AGING); fi
        ;;
    pair-aging) flags+=(PAIR_ROWS PAIR_AGING) ;;
    *) exit 2 ;;
esac
read -ra host <<<"$(sed -n 's/^HOST = //p' config/sources.mk)"
"${CC:-gcc}" -std=c11 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -fopenmp -flto \
    -shared -fPIC -ffunction-sections -fdata-sections -Wl,--gc-sections,--no-undefined,--version-script=src/infer/infer.exports \
    -Iinclude -Isrc -Isrc/core -Isrc/engine -Isrc/infer -Isrc/model -Isrc/cpu -Isrc/platform -Itest -I.build -I"$out" -I"$cuda/include" \
    "${flags[@]/#/-DIFN_SMALL_}" -DIFN_CPU_HAVE_AVX2 -DIFN_INFER_COMMON_ONLY \
    "test/small_persistent/$worker" src/infer/small/provider.c src/infer/{infer,infer_request,infer_batch,infer_vision}.c \
    test/inkling2_small_moe.c src/cpu/attention.c "$out/decoder_exp.c" src/cpu/forward.c \
    src/cpu/weights.c src/cpu/weight_decode.c src/cpu/simd.c "$out/small-avx2.o" \
    src/engine/small/plan.c src/engine/small/greedy.c src/model/small/{small_checkpoint,mapped}.c "${host[@]}" \
    -L"$out" -L"$cuda/lib64" -Wl,-rpath,\$ORIGIN -Wl,-rpath,"$cuda/lib64" \
    -l:persistent.so -l:frame.so -l:stage.so -lcudart -lm -o "$prefix/lib/$library"
cp "$out"/{persistent,frame,stage}.so "$prefix/lib/"
cp include/ifn*.h "$prefix/include/"
