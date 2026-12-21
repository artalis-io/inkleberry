#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
source experimental/small/profile.sh
flags=("${cpu[@]}")
[[ $# -le 3 || $3 == pair-interleave || $3 == pair-interleave-aging ]] || exit 2
worker=experimental/small/host/worker.c
library=libinkleberry-small.so
case ${3:-singleton} in
    pair-interleave-trace)
        flags+=(PAIR_ROWS INTERLEAVE=1 INTERLEAVE_START INTERLEAVE_TRACE)
        ;;
    pair-interleave-start)
        flags+=(PAIR_ROWS INTERLEAVE=1 INTERLEAVE_START)
        ;;
    test-terminal)
        worker=test/small_persistent/terminal_worker.c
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
bash experimental/small/link.sh "$1" "$2" "$worker" "$library" "${flags[@]}"
