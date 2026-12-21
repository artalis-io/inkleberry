#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Standalone historical comparisons. The persistent worker never runs the generator.
set -euo pipefail
source experimental/small/devices.sh
if [[ ${INKLEBERRY_SMALL_PERSISTENT:-0} == 1 ]]; then exit 0; fi
"$cc" -std=c11 -O3 -Wall -Wextra -Werror -fPIC -shared test/inkling2_small_suffix.c -o "$out/suffix.so"
python3 -B docs/performance/small-decode/row-dots.py --quad-host mix \
    <test/inkling2_small_text.c >"$out/text.c"
"$cc" "${host[@]}" "${cpu[@]/#/-DIFN_SMALL_}" -DIFN_CPU_HAVE_AVX2 -flto -fopenmp \
    -ffunction-sections -fdata-sections -fvisibility=hidden -shared -Wl,--gc-sections -Wl,--no-undefined \
    "$out/text.c" experimental/small/host/inkling2_small_moe.c src/cpu/attention.c -DIFN_CPU_DEPTH4 src/cpu/decoder_math.c src/cpu/forward.c \
    src/cpu/weights.c src/cpu/weight_decode.c src/cpu/simd.c src/core/foundation.c "$out/small-avx2.o" \
    -L"$out" -l:frame.so '-Wl,-rpath,$ORIGIN' -lm -o "$out/layerhost.so"

exact=(PAIR_VALUES PAIR_TILE DECODE_PRODUCTS DECODE_TILE VALUE_HEADS=2 VALUE_ROWS=4 ATTENTION_TILE=128)
route=(MACRO_PROMPT MAYA_ROWS=32 PROMPT_WAVES=24)
build_small_cuda exact "${exact[@]}"
build_small_cuda maya1 "${route[@]}"
build_small_cuda plain "${accelerated[@]}"
build_small_cuda qkv SHARED_QKV "${accelerated[@]}"
(cd "$out" && sha256sum ./*.so > SHA256SUMS)
