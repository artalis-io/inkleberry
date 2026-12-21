#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Reproduce PR 159's research oracles in a fresh directory, without editing sources.
set -euo pipefail
[[ $# == 1 && $(uname -sm) == 'Linux x86_64' ]] || exit 2
mkdir "$1"
out=$(realpath "$1")
cuda=${CUDA_ROOT:-/usr/local/cuda-13.5}
nvcc=$cuda/bin/nvcc
"$nvcc" --version | grep 'release 13.5,'
export CUDA_VISIBLE_DEVICES=
cc=${CC:-gcc}
host=(-std=c11 -O2 -Wall -Wextra -Werror -fPIC -fno-fast-math -ffp-contract=off
      -Iinclude -Isrc -Isrc/core -Isrc/model -Isrc/cpu -Itest)
gpu=(-std=c++20 -O3 --Werror all-warnings --fmad=false -Xcompiler=-fPIC -shared -Itest)
shared=(LONG_PROMPT EXTENDED_PROMPT RESIDENT_FRAMES MACRO_PROMPT PASS_22016)
frame=test/inkling2_small_cuda_frame.cu
if [[ ${INKLEBERRY_SMALL_PERSISTENT:-0} == 1 ]]; then frame=test/small_persistent/frame.cu; fi
"$nvcc" "${shared[@]/#/-DIFN_SMALL_}" "${gpu[@]}" -arch=sm_120a "$frame" -o "$out/frame.so"
"$cc" "${host[@]}" -mavx2 -c src/cpu/avx2.c -o "$out/small-avx2.o"
"$cc" -std=c11 -O3 -Wall -Wextra -Werror -fPIC -shared test/inkling2_small_suffix.c -o "$out/suffix.so"
"$cc" -std=c11 -O3 -Wall -Wextra -Werror -fPIC -shared -pthread -I"$cuda/include" \
    test/inkling2_small_decode_stage.c -L"$cuda/lib64" -Wl,-rpath,"$cuda/lib64" -lcudart -o "$out/stage.so"

# Historical build-only transformations. Keep the unmodified references intact.
patch --fuzz=0 -s -o "$out/decoder_exp.c" src/cpu/decoder_math.c <docs/performance/small-decode/depth4.patch
python3 -B docs/performance/small-decode/row-dots.py --quad-host mix \
    <test/inkling2_small_text.c >"$out/text.c"
cpu=("${shared[@]}" VERIFY_ROWS LOOKUP_TARGET GREEDY_LANES PARALLEL_SOFTCAP DEVICE_ROWS
     ATTENTION_TILE=512 WIDE_DENSE ROW_DOTS PARALLEL_ROWS ROW_LIMIT=8)
"$cc" "${host[@]}" "${cpu[@]/#/-DIFN_SMALL_}" -DIFN_CPU_HAVE_AVX2 -flto -fopenmp \
    -ffunction-sections -fdata-sections -fvisibility=hidden -shared -Wl,--gc-sections -Wl,--no-undefined \
    "$out/text.c" test/inkling2_small_moe.c src/cpu/attention.c "$out/decoder_exp.c" src/cpu/forward.c \
    src/cpu/weights.c src/cpu/weight_decode.c src/cpu/simd.c src/core/foundation.c "$out/small-avx2.o" \
    -L"$out" -l:frame.so '-Wl,-rpath,$ORIGIN' -lm -o "$out/layerhost.so"

common=(PROMPT_SOFTMAX QUERY_TILE EXPERT_CHANNELS LONG_PROMPT WIDE_PROMPT WIDE_DENSE GROUP_STATE)
exact=(PAIR_VALUES PAIR_TILE DECODE_PRODUCTS DECODE_TILE VALUE_HEADS=2 VALUE_ROWS=4 ATTENTION_TILE=128)
route=(MACRO_PROMPT MAYA_ROWS=32 PROMPT_WAVES=24)
accelerated=(SUFFIX_QUAD_TILE SUFFIX_QUAD_GATE SUFFIX_QUAD LOOKUP_TARGET SUFFIX_VALUES SUFFIX_WINDOW
    SUFFIX_CLIP SUFFIX_SCORES SUFFIX_GATE VALUE_LOOKAHEAD KEY_FIRST PACK_GATE PEER_GATE MAPPED_ROUTE
    DEVICE_ORDER JOIN_FINISH FLASH_512 DECODE_GQA PACKED_RETURN PACKED_DISPATCH DECODE_COLUMNS
    NVFP4X4 NVFP4X4_WIDE DIRECT_128 DECODE_CLIP PAIR_EXPERTS PAIR_TILE DECODE_PRODUCTS DECODE_PEER
    DECODE_TILE SCAN_DMA VECTOR_UNPACK TILE_CONV EP_SUM ROUTER_TILE MX_TC DENSE_DIRECT COMPACT_TC
    PASS_22016 FIXED_GEMM FLASH VALUE_ROWS=4 ATTENTION_TILE=512 EXTENDED_PROMPT DENSE_TC VALUE_HEADS=2
    MACRO_PROMPT PROMPT_EP MAYA_TC PROMPT_WAVES=24)
build_small_cuda() {
    local name=$1
    shift
    local flags=("$@" "${common[@]}")
    local libs=()
    if [[ $name == plain || $name == qkv ]]; then libs=(-lcublas -lcublasLt); fi
    local attention=test/inkling2_small_cuda_attention.cu
    if [[ $name == persistent ]]; then attention=test/small_persistent/attention.cu; libs=(-lcublas -lcublasLt); fi
    "$nvcc" "${flags[@]/#/-DIFN_SMALL_}" "${gpu[@]}" -gencode arch=compute_120a,code=sm_120a \
        -Icuda -Isrc "$attention" test/inkling2_small_cuda_projections.cu \
        cuda/kernels_gemv.cu -Xlinker=--no-undefined "${libs[@]}" -o "$out/$name.so"
}
if [[ ${INKLEBERRY_SMALL_PERSISTENT:-0} == 1 ]]; then
    build_small_cuda persistent PERSISTENT_SCAN "${accelerated[@]}"
    (cd "$out" && sha256sum ./*.so > SHA256SUMS)
    exit 0
fi
build_small_cuda exact "${exact[@]}"
build_small_cuda maya1 "${route[@]}"
build_small_cuda plain "${accelerated[@]}"
build_small_cuda qkv SHARED_QKV "${accelerated[@]}"
(cd "$out" && sha256sum ./*.so > SHA256SUMS)
