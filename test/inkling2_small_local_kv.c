/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Exercise the physical row addresses against an unbounded absolute history. */
#include "../experimental/small/cuda/inkling2_small_local_kv.h"
#include <assert.h>
#include <string.h>

static void ifn_check_history(int capacity, int width) {
    const int window = IFN_SMALL_LOCAL_WINDOW;
    const int slots = ifn_small_local_slots(capacity, 0);
    int rows[IFN_SMALL_LOCAL_ROWS];
    int origin = 0;
    assert(ifn_small_local_slots(capacity, 1) == capacity);
    for (int position = 0; position < capacity;) {
        int count = width ? width : 1 + (position * 37 + 139) % 512;
        if (count > capacity - position)
            count = capacity - position;
        const int next = ifn_small_local_origin(origin, position, count);
        if (next != origin) {
            assert(next - origin >= window);
            assert(next + window == position);
            assert(position - origin <= slots);
            memcpy(rows, rows + (next - origin), sizeof(*rows) * window);
            origin = next;
        }
        assert(position >= origin && position + count - origin <= slots);
        /* The complete tile is written before the first query reads it. */
        for (int i = position; i < position + count; ++i)
            rows[i - origin] = i;
        /* All query windows in this tile form one contiguous interval. */
        const int first = position < window ? 0 : position + 1 - window;
        assert(first >= origin);
        for (int j = first; j < position + count; ++j)
            assert(rows[j - origin] == j);
        position += count;
    }
}

int main(void) {
    const int capacities[] = {1, 1023, 1024, 1025, 2559, 2560, 2561, 8191, 8320, 21928, 32769};
    const int widths[] = {0, 1, 127, 128, 511, 512};
    for (unsigned i = 0; i < sizeof(capacities) / sizeof(*capacities); ++i)
        for (unsigned j = 0; j < sizeof(widths) / sizeof(*widths); ++j)
            ifn_check_history(capacities[i], widths[j]);
    return 0;
}
