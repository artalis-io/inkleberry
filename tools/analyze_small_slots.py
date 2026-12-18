#!/usr/bin/env python3
"""Check a full two-GPU Small expert replay and report wall time, excluding warm-up."""
import argparse
from pathlib import Path
import statistics


def summarize(lines):
    expected = []
    for gpu in (0, 1):
        prefix = f"device={gpu} expected_bytes="
        if not lines or not lines[0].startswith(prefix):
            raise ValueError("Missing transfer budget")
        size = int(lines[0][len(prefix):])
        if size <= 0:
            raise ValueError("Empty transfer budget")
        expected.append(size)
        lines = lines[1:]
    if len(lines) != 28:
        raise ValueError("Expected resident control, warm-up and 12 paired trials")
    samples = {1: [], 2: []}
    last = 0
    for i in range(14):
        rows = sorted(tuple(map(int, line.split())) for line in lines[2*i:2*i+2])
        depth = 1 if i < 2 else (1, 2, 2, 1)[(i-2) % 4]
        for gpu, (trial, slots, device, n, start, end) in enumerate(rows):
            if (trial, slots, device, n) != (i-2, depth, gpu, 0 if i == 0 else expected[gpu]):
                raise ValueError("Invalid trial order, device or transferred bytes")
            if not last < start < end:
                raise ValueError("Invalid clock interval")
        if max(r[4] for r in rows) >= min(r[5] for r in rows):
            raise ValueError("Device intervals did not overlap")
        last = max(r[5] for r in rows)
        if i >= 2:
            samples[depth].append((last - min(r[4] for r in rows)) / 1e9)
    return sum(expected) / 2**30, samples


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    gib, groups = summarize(parser.parse_args().result.read_text().splitlines())
    print(f"{gib:.4f} GiB staged per trial")
    for slots, times in groups.items():
        rates = [gib/t for t in times]
        print(f"{slots} slots: {min(times):.5f}/{statistics.median(times):.5f}/{max(times):.5f} s "
              f"(min/median/max), median {statistics.median(rates):.3f} GiB/s")
    print(f"Wall reduction {100*(1-statistics.median(groups[2])/statistics.median(groups[1])):.2f}%")
