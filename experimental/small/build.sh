#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# From the repository root: bash experimental/small/build.sh NEW_WORK_DIR PREFIX PROFILE
set -euo pipefail
[[ $# == 3 ]] || exit 2
source experimental/small/profile.sh
case $3 in
    vision) flags=("${cpu[@]}" VISION) ;;
    throughput) flags=("${cpu[@]}" PAIR_ROWS INTERLEAVE=2) ;;
    interactive) flags=("${cpu[@]}" PAIR_ROWS INTERLEAVE=1 INTERLEAVE_START) ;;
    *) echo "Choose throughput, interactive or vision" >&2; exit 2 ;;
esac
[[ ! -e $1 && ! -e $2 ]] || { echo "Use fresh work and install directories" >&2; exit 2; }
export CUDA_VISIBLE_DEVICES=
make .build/small_checkpoint_pins.inc
INKLEBERRY_SMALL_PERSISTENT=1 bash experimental/small/devices.sh "$1"
worker=experimental/small/host/worker.c
library=libinkleberry-small.so
bash experimental/small/link.sh "$1" "$2" "$worker" "$library" "${flags[@]}"
