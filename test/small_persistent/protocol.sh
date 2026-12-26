#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Linux, no GPU or checkpoint. Use the same host ABI as the Small DSO.
set -euo pipefail
make small-preflight
read -ra host <<<"$(sed -n 's/^HOST = //p' config/sources.mk)"
for feature in -DIFN_SMALL_VISION -UIFN_SMALL_PAIR_ROWS -DIFN_SMALL_PAIR_ROWS -DIFN_SMALL_INTERLEAVE_START; do
extra=()
if [[ $feature == -DIFN_SMALL_INTERLEAVE_START ]]; then extra=(-DIFN_SMALL_PAIR_ROWS); fi
"${CC:-gcc}" "$feature" "${extra[@]}" -std=c11 -O1 -g -Wall -Wextra -Werror -fno-omit-frame-pointer -fsanitize=address,undefined \
    -ffunction-sections -fdata-sections -Wl,--gc-sections -DIFN_INFER_COMMON_ONLY \
    -Iinclude -Isrc -Isrc/core -Isrc/engine -Isrc/infer -Isrc/model -Isrc/cpu -Isrc/platform -I.build \
    test/small_persistent/protocol.c src/infer/small/provider.c src/infer/{infer,infer_lifecycle,infer_request,infer_inkling_io,infer_vision_input}.c \
    src/model/small/{small_checkpoint,mapped}.c "${host[@]}" -lm -o .build/small-protocol
ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 .build/small-protocol
done
