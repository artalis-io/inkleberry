#!/usr/bin/env python3
"""Partition expert DMA wall time by progress of kernel submission on either GPU."""
import argparse
import json
from pathlib import Path
import sqlite3

from analyze_small_campaign import expert_uploads


def submission_gaps(span, copies, kernels):
    """Expand each kernel interval backwards to its host API return and entry.

    A kernel can start before its launch call returns. Never shorten
    the real kernel interval. Count the wall union across both devices.
    """
    running, submitted, invoked = [], [], []
    for start, end, entry, returned in kernels:
        if not (span[0] <= entry <= start <= end <= span[1] and entry <= returned <= span[1]):
            raise ValueError("Invalid kernel/launch correlation")
        running.append((start, end, None, 0))
        submitted.append((min(returned, start), end, None, 0))
        invoked.append((entry, end, None, 0))

    def exposed(intervals):
        combined = sorted(copies + intervals, key=lambda x: x[0])
        return expert_uploads([span], combined)[0]["exposed_s"]

    if not running or not copies:
        raise ValueError("Incomplete expert DMA or kernel trace")
    actual = exposed(running)
    pending = exposed(submitted)
    unissued = exposed(invoked)
    return dict(exposed_s=actual, no_launch_s=unissued, launching_s=pending - unissued,
                returned_s=actual - pending)


def analyze(path):
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        spans = list(db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text='ifn_prompt' ORDER BY start"))
        if not spans:
            raise ValueError("No prompt ranges")
        for span in spans:
            launches = {}
            for i, a, b in db.execute("""
                    SELECT correlationId,start,end FROM CUPTI_ACTIVITY_KIND_RUNTIME
                    WHERE start>=? AND end<=?""", span):
                if i in launches:
                    raise ValueError("Ambiguous CUDA runtime correlation")
                launches[i] = a, b
            kernels = db.execute("""
                SELECT start,end,correlationId FROM CUPTI_ACTIVITY_KIND_KERNEL
                WHERE start>=? AND end<=?""", span)
            elements = 4608 * 2304
            sizes = (elements // 32, elements // 16, elements // 8, elements // 2, elements, elements * 2)
            copies = list(db.execute("""
                SELECT start,end,srcKind,bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY
                WHERE start>=? AND end<=? AND bytes IN (?,?,?,?,?,?)
                AND (copyKind=1 OR (copyKind=10 AND srcKind=1 AND dstKind=2))""", (*span, *sizes)))
            yield submission_gaps(span, copies, ((a, b, *launches[i]) for a, b, i in kernels))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite", type=Path)
    print(json.dumps(list(analyze(parser.parse_args().sqlite)), indent=2))
