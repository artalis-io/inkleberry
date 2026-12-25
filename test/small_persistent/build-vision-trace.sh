#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Existing verified device build directory, fresh diagnostic prefix.
set -euo pipefail
[[ ( $# == 2 || ( $# == 3 && ( $3 == --retention || $3 == --retain-hot || $3 == --retain-cap ||
    $3 == --retain-zero || $3 == --retain-four || $3 == --capture-picks ) ) ) && ! -e $2 ]]
library=libinkleberry-small-trace.so
export CUDA_VISIBLE_DEVICES=
source experimental/small/profile.sh
if [[ $# == 3 ]]; then
    cpu+=(RETENTION_TRACE)
    library=libinkleberry-small-retention.so
    if [[ $3 == --retain-hot ]]; then
        cpu+=(TEST_RETAIN)
        library=libinkleberry-small-hot.so
    elif [[ $3 == --retain-cap ]]; then
        cpu+=(TEST_RETAIN TEST_CAP)
        library=libinkleberry-small-cap.so
    elif [[ $3 == --retain-zero ]]; then
        cpu+=(TEST_RETAIN TEST_ZERO)
        library=libinkleberry-small-zero.so
    elif [[ $3 == --retain-four ]]; then
        cpu+=(TEST_RETAIN TEST_ZERO TEST_FOUR)
        library=libinkleberry-small-four.so
    elif [[ $3 == --capture-picks ]]; then
        cpu+=(CACHE_CAPTURE)
        library=libinkleberry-small-picks.so
    fi
fi
make .build/small_checkpoint_pins.inc
bash experimental/small/link.sh "$1" "$2" test/small_persistent/vision_trace.c \
    "$library" "${cpu[@]}" VISION
