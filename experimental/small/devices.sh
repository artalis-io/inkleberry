#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build in a fresh directory, with no device execution.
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
      -Iinclude -Isrc -Isrc/core -Isrc/model -Isrc/cpu -Iexperimental/small/host)
gpu=(-std=c++20 -O3 --Werror all-warnings --fmad=false -Xcompiler=-fPIC -shared -Iexperimental/small/host)
source experimental/small/profile.sh
frame=experimental/small/cuda/inkling2_small_cuda_frame.cu
if [[ ${INKLEBERRY_SMALL_PERSISTENT:-0} == 1 ]]; then frame=experimental/small/cuda/frame.cu; fi
"$nvcc" "${shared[@]/#/-DIFN_SMALL_}" "${gpu[@]}" -arch=sm_120a "$frame" -o "$out/frame.so"
"$cc" "${host[@]}" -mavx2 -c src/cpu/avx2.c -o "$out/small-avx2.o"
"$cc" -std=c11 -O3 -Wall -Wextra -Werror -fPIC -shared -pthread -I"$cuda/include" \
    experimental/small/host/inkling2_small_decode_stage.c -L"$cuda/lib64" -Wl,-rpath,"$cuda/lib64" -lcudart -o "$out/stage.so"

build_small_cuda() {
    local name=$1
    shift
    local flags=("$@" "${common[@]}")
    local libs=()
    if [[ $name == plain || $name == qkv ]]; then libs=(-lcublas -lcublasLt); fi
    local attention=experimental/small/cuda/inkling2_small_cuda_attention.cu
    if [[ $name == persistent ]]; then attention=experimental/small/cuda/attention.cu; libs=(-lcublas -lcublasLt); fi
    "$nvcc" "${flags[@]/#/-DIFN_SMALL_}" "${gpu[@]}" -gencode arch=compute_120a,code=sm_120a \
        -Icuda -Isrc "$attention" experimental/small/cuda/inkling2_small_cuda_projections.cu \
        cuda/kernels_gemv.cu -Xlinker=--no-undefined "${libs[@]}" -o "$out/$name.so"
}
if [[ ${INKLEBERRY_SMALL_PERSISTENT:-0} == 1 ]]; then
    build_small_cuda persistent PERSISTENT_SCAN "${accelerated[@]}"
    (cd "$out" && sha256sum ./*.so small-avx2.o > SHA256SUMS)
fi
