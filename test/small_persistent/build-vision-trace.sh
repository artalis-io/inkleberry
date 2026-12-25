#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Existing verified device build directory, fresh diagnostic prefix.
set -euo pipefail
[[ $# == 2 && ! -e $2 ]]
export CUDA_VISIBLE_DEVICES=
source experimental/small/profile.sh
make .build/small_checkpoint_pins.inc
bash experimental/small/link.sh "$1" "$2" test/small_persistent/vision_trace.c \
    libinkleberry-small-trace.so "${cpu[@]}" VISION
