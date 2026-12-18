#!/usr/bin/env python3
"""Exercise isolation and bounds in the standalone CUDA sequence state."""

import argparse
import ctypes as C
from contextlib import ExitStack
from pathlib import Path
import math

from inkling2_small_text import CudaAttention, HIDDEN


def equal_score_weights():
    query_width, value_width = 6144, 1024
    # Zero scores give each value and the sink equal weight. Only the
    # first output coordinate reads an attended value.
    zero = C.create_string_buffer(2 * query_width * HIDDEN)
    value = C.create_string_buffer(2 * value_width * HIDDEN)
    output = C.create_string_buffer(2 * HIDDEN * query_width)
    bf16_one = bytes.fromhex("803f")
    for row in range(value_width):
        C.memmove(C.addressof(value) + 2 * row * HIDDEN, bf16_one, 2)
    C.memmove(output, bf16_one, 2)
    weights = (C.c_void_p * 24)(*[C.addressof(zero)] * 12)
    weights[2], weights[6] = C.addressof(value), C.addressof(output)
    # Retain all three backing buffers for the lifetime of the pointer array.
    weights.backing = (zero, value, output)
    return weights


def direct_chunk_probe(library, gpu):
    """Compare like arithmetic across tiles and perturb only the last input."""
    stage = CudaAttention(library, gpu)
    if (stage.lib.ifn_small_cuda_dense_chunk() != 128 or stage.lib.ifn_small_cuda_dense_parts() != 1
            or stage.lib.ifn_small_cuda_attention_tile() != 512):
        raise ValueError("Expected direct 128-row products and 512-row attention")
    weights = equal_score_weights()
    vector = C.c_float * HIDDEN

    def project(width, last):
        source, result = (vector * width)(), (vector * width)()
        inputs = (C.c_void_p * 3)(*[C.addressof(source)] * 3)
        output = bytearray()
        with stage.lane(513):
            for start in range(0, 512, width):
                for i, row in enumerate(source):
                    row[0] = last if start + i == 511 else (1 if (start + i) % 2 else -1)
                stage.attention_rows(weights, inputs, 0, start, result, width)
                output.extend(bytes(result))
            source[0][0] = 1
            stage.attention_rows(weights, inputs, 0, 512, result, 1)
            output.extend(bytes(result[0]))
        return output

    positive, negative = project(512, 1), project(512, -1)
    if positive != project(128, 1) or negative != project(128, -1):
        raise AssertionError("Chunked products changed a projected row or continuation")
    row = C.sizeof(vector)
    if positive[:511*row] != negative[:511*row]:
        raise AssertionError("Future value changed an earlier row")
    if positive[511*row:512*row] == negative[511*row:512*row] or positive[512*row:] == negative[512*row:]:
        raise AssertionError("Missing perturbed value or its history")
    print("Direct dense chunk, causal prefix and scalar continuation passed")


def attention_isolation(first, second, share=None, global_layer=None, wide=False, long_prompt=False):
    weights = equal_score_weights()
    zero, value, output = weights.backing
    vector = C.c_float * HIDDEN

    def advance(sequence, position, sign):
        source, result = vector(), vector()
        source[0] = sign
        inputs = (C.c_void_p * 3)(*[C.addressof(source)] * 3)
        sequence.attention(weights, inputs, 0, position, result)
        return result[0]

    with first.lane(2), second.lane(2):
        if share:
            first.check(share(second.sequence, first.sequence))
            if share(second.sequence, first.sequence) != 1:
                raise AssertionError("Repeated dense bank attachment accepted")
        observed = [
            advance(first, 0, 1), advance(second, 0, -1),
            advance(first, 1, 1), advance(second, 1, 1),
        ]
    expected = [0.25, -0.25, 1 / 3, 0.0]
    if any(abs(a - b) > 2e-6 for a, b in zip(observed, expected)):
        raise AssertionError(f"Device KV histories crossed: {observed}")

    # K, V and Q can share one source or arrive independently. Hold
    # Q and K constant and vary V in place across consecutive calls.
    with first.lane(2):
        other, source, result = vector(), vector(), vector()
        other[0] = -1
        inputs = (C.c_void_p * 3)(C.addressof(other), C.addressof(other), C.addressof(source))
        for position, sign in enumerate((1, -1)):
            source[0] = sign
            first.attention(weights, inputs, 0, position, result)
            if abs(result[0] - (0.25 if position == 0 else 0.0)) > 2e-6:
                raise AssertionError("Value input was skipped or reused across calls")

    if share:
        # Distinct capacities, different positions and reversed row order.
        with first.lane(3), second.lane(5):
            first.check(share(second.sequence, first.sequence))
            advance(first, 0, 1)
            advance(second, 0, -1)
            advance(second, 1, -1)
            source, result = (vector * 2)(), (vector * 2)()
            inputs = (C.c_void_p * 3)(*[C.addressof(source)] * 3)
            for left, right, pos, other in ((first, first, 1, 1), (first, second, 1, 0)):
                try:
                    left.attention_pair(right, weights, inputs, 0, pos, other, result)
                except RuntimeError as err:
                    if not str(err).endswith("error 1"):
                        raise
                else:
                    raise AssertionError("Invalid decode pair advanced")
            source[0][0], source[1][0] = 1, -1
            first.attention_pair(second, weights, inputs, 0, 1, 2, result)
            if abs(result[0][0] - 1 / 3) > 2e-6 or abs(result[1][0] + 3 / 8) > 2e-6:
                raise AssertionError("Pair attention mixed lane histories")
            second.attention_pair(first, weights, inputs, 0, 3, 2, result)
            if abs(result[0][0] + 1 / 5) > 2e-6 or abs(result[1][0] - 1 / 8) > 2e-6:
                raise AssertionError("Swapped pair attention mixed lane histories")
            if abs(advance(second, 4, 1) + 1 / 12) > 2e-6:
                raise AssertionError("Independent continuation lost paired state")

    if first.resident and first.end == 1 and first.bank is None:
        rewind_tile(first, weights, 32 if wide else 8)
        if wide:
            # One trailing row forces the six retained samples to span
            # two convolution tiles. Rewind crosses their boundary.
            for width in (9, 17):
                rewind_tile(first, weights, width)

    if first.bank is not None:
        # Force a different host address. Only a bank surviving lane destruction
        # can still supply the nonzero projection to the fresh KV history.
        weights[6] = C.addressof(zero)
        with first.lane(1):
            if abs(advance(first, 0, -1) + 0.25) > 2e-6:
                raise AssertionError("Lost retained matrix or reused sequence history")
        weights[6] = C.addressof(output)

    if global_layer is not None:
        # A global layer can cross the shared-score limit. Compare the last
        # grouped tile, the first fallback tile and one scalar continuation.
        weights[12] = weights[13] = C.addressof(zero)

        def tail(width):
            source, result = (vector * 8)(), (vector * 8)()
            inputs = (C.c_void_p * 3)(*[C.addressof(source)] * 3)
            observed = []
            with global_layer.lane(1033):
                position = 0
                while position < 1033:
                    count = min(8 if position < 1016 else width, 1033 - position)
                    for i in range(count):
                        source[i][0] = -1 if (position + i) % 3 == 0 else 1
                    global_layer.attention_rows(weights, inputs, 5, position, result, count)
                    if position >= 1016:
                        observed.extend(row[0] for row in result[:count])
                    position += count
            return observed

        scalar_tail = tail(1)
        if len(set(scalar_tail)) < 3 or tail(8) != scalar_tail:
            raise AssertionError("Global attention lost history at the shared-score boundary")
        if long_prompt and getattr(first.lib, "ifn_small_cuda_attention_tile", lambda: 0)() == 512:
            # Exercise the actual wide projections, including the 2048 flash
            # transition, sliding rollover, and a final scalar continuation.
            def project(stage, layer, width):
                source, result = (vector * width)(), (vector * width)()
                inputs = (C.c_void_p * 3)(*[C.addressof(source)] * 3)
                observed = []
                with stage.lane(2561):
                    for pos in range(0, 2561, width):
                        count = min(width, 2561 - pos)
                        for i in range(count):
                            source[i][0] = 1 if (pos + i) % 17 < 6 else -1
                        stage.attention_rows(weights, inputs, layer, pos, result, count)
                        observed.extend(result[i][0] for i in range(count))
                return observed

            for stage, layer in ((global_layer, 5), (first, 0)):
                if not layer:
                    weights[12] = weights[13] = None
                reference = project(stage, layer, 128)
                if len(set(reference)) < 3 or project(stage, layer, 512) != reference:
                    raise AssertionError(f"Wide projection changed attention at layer {layer}")
        weights[12] = weights[13] = None
        if long_prompt:
            # Positive values in the first 32 slots must drop out one at a
            # time. At 1024, each query still sees exactly 1024 values.
            def window_tail(width):
                observed = []
                with first.lane(1056):
                    source, result = (vector * 8)(), (vector * 8)()
                    inputs = (C.c_void_p * 3)(*[C.addressof(source)] * 3)
                    pos = 0
                    while pos < 1056:
                        count = 8 if pos < 1016 else width
                        for row in source:
                            row[0] = 1 if pos < 32 else -1
                        first.attention_rows(weights, inputs, 0, pos, result, count)
                        if pos >= 1024:
                            observed.extend(row[0] for row in result[:count])
                        pos += count
                return observed

            values = window_tail(8)
            if values != window_tail(1):
                raise AssertionError("Grouped local attention differs from scalar after rollover")
            for i, value in enumerate(values):
                expected = (2 * (31 - i) - 1024) * 0.5 / 1025
                if abs(value - expected) > 2e-5:
                    raise AssertionError("Local window advanced before its query")

            if share and hasattr(first.lib, "ifn_small_cuda_pair_tile_version"):
                # The shorter lane starts one row before tiled decode.
                # Cross the boundary, swap lane order and retire it first.
                def paired_tail(paired, boundary, width):
                    source, result = (vector * width)(), (vector * width)()
                    inputs = (C.c_void_p * 3)(*[C.addressof(source)] * 3)
                    observed = []
                    with first.lane(boundary + 4), second.lane(boundary + 1):
                        first.check(share(second.sequence, first.sequence))
                        for stage, end, sign in ((first, boundary, 1), (second, boundary - 2, -1)):
                            for row in source:
                                row[0] = sign
                            for pos in range(0, end, width):
                                stage.attention_rows(weights, inputs, 0, pos, result, min(width, end - pos))
                        for i in range(3):
                            if paired:
                                source[0][0], source[1][0] = (-1, 1) if i < 2 else (1, -1)
                                if i < 2:
                                    first.attention_pair(second, weights, inputs, 0, boundary + i, boundary - 2 + i, result)
                                    observed.append((result[0][0], result[1][0]))
                                else:
                                    second.attention_pair(first, weights, inputs, 0, boundary - 2 + i, boundary + i, result)
                                    observed.append((result[1][0], result[0][0]))
                            else:
                                observed.append((advance(first, boundary + i, -1), advance(second, boundary - 2 + i, 1)))
                        return observed, advance(first, boundary + 3, -1)

                cases = [(1024, 8)]
                if getattr(first.lib, "ifn_small_cuda_attention_tile", lambda: 0)() == 512:
                    # Only one lane reaches the first compact K/V move. Its
                    # partner reaches it on the third query, in reversed order.
                    cases.append((2560, 512))
                for boundary, width in cases:
                    expected_pair = paired_tail(False, boundary, width)
                    if (not all(a > 0 > b for a, b in expected_pair[0])
                            or paired_tail(True, boundary, width) != expected_pair):
                        raise AssertionError(f"Paired local queries crossed histories at {boundary}")

    # Early queries must not read later keys from a projected chunk.
    signs = [1, -1, 1, 1, -1, -1, 1, -1, 1] * 4
    widths = (8, 1, 7, 2, 6, 3, 5, 4)
    if wide:
        widths += (16, 17, 32)
        signs += [-1, 1, 1, -1] * 16 + [1]
    limit = getattr(first.lib, "ifn_small_cuda_attention_tile", lambda: 32 if wide else 8)()
    oversized = limit + 1
    # Leave enough context for the probe so only the tile limit can reject it.
    with first.lane(oversized):
        source, result = (vector * oversized)(), (vector * oversized)()
        inputs = (C.c_void_p * 3)(*[C.addressof(source)] * 3)
        rows = first.lib.ifn_small_cuda_attention_rows
        rows.argtypes = first.lib.ifn_small_cuda_attention_step.argtypes + [C.c_int]
        if rows(first.sequence, weights, inputs, 0, 0, result, oversized) != 1:
            raise AssertionError("Oversized attention tile accepted")
        advance(first, 0, 1)
    with first.lane(len(signs)):
        scalar = [advance(first, i, sign) for i, sign in enumerate(signs)]
    with first.lane(len(signs)):
        start = 0
        for count in widths:
            source, result = (vector * count)(), (vector * count)()
            for row in range(count):
                source[row][0] = signs[start + row]
            inputs = (C.c_void_p * 3)(*[C.addressof(source)] * 3)
            first.attention_rows(weights, inputs, 0, start, result, count)
            if [x[0] for x in result[:count]] != scalar[start:start + count]:
                raise AssertionError("Grouped attention lost causality")
            start += count
        rows = first.lib.ifn_small_cuda_attention_rows
        for pos, count in ((start, 1), (0, 3), (start, 0), (start, 5)):
            if rows(first.sequence, weights, inputs, 0, pos, result, count) != 1:
                raise AssertionError("Invalid grouped attention accepted")

    # Use the preceding attention result as a tap, so dropped or shared
    # history is observable across temporal chunks and paired lanes.
    taps = C.create_string_buffer(bytes.fromhex("00000000803f0000") * HIDDEN)
    weights[18] = C.addressof(taps)
    with first.lane(len(signs), attention_post=True):
        if first.lib.ifn_small_cuda_attention_post(first.sequence) != 1:
            raise AssertionError("Repeated attention post binding accepted")
        if first.lib.ifn_small_cuda_conv_step(first.sequence, taps, source, 0, 0, 0, result) != 1:
            raise AssertionError("Double convolution accepted")
        start = 0
        for count in widths:
            source, result = (vector * count)(), (vector * count)()
            for row in range(count):
                source[row][0] = signs[start + row]
            inputs = (C.c_void_p * 3)(*[C.addressof(source)] * 3)
            first.attention_rows(weights, inputs, 0, start, result, count)
            for row in result:
                expected = (scalar[start] + (scalar[start - 1] if start else 0)) / math.sqrt(5)
                if abs(row[0] - expected) > 2e-6:
                    raise AssertionError("Lost post-convolution history across attention tiles")
                start += 1
    if share:
        with first.lane(3, True), second.lane(2, True):
            first.check(share(second.sequence, first.sequence))
            advance(first, 0, 1)
            source[0][0], source[1][0] = 1, -1
            first.attention_pair(second, weights, inputs, 0, 1, 0, result)
            if (abs(result[0][0] - (1 / 3 + 0.25) / math.sqrt(5)) > 2e-6 or
                    abs(result[1][0] + 0.25 / math.sqrt(5)) > 2e-6):
                raise AssertionError("Pair post-convolution history crossed lanes")
            if abs(advance(second, 1, 1) + 0.25 / math.sqrt(5)) > 2e-6:
                raise AssertionError("Lost paired history on scalar continuation")


def rewind_tile(stage, original, width):
    """Reject three rows and replay with changed inputs at the oldest live lag."""
    vector = C.c_float * HIDDEN
    lag3 = C.create_string_buffer(bytes.fromhex("803f000000000000") * HIDDEN)
    weights = (C.c_void_p * 24)(*original)
    weights[11] = weights[18] = C.addressof(lag3)
    commit = stage.lib.ifn_small_cuda_sequence_commit
    commit.argtypes = [C.c_void_p, C.c_int, C.c_int]
    keep = width - 3

    def execute(rewind):
        observed = []
        with stage.lane(width + 1, attention_post=True):
            def step(start, count, sign):
                source, result = (vector * count)(), (vector * count)()
                for i in range(count):
                    source[i][0] = sign * (start + i + 1) * (-1 if (start + i) % 3 == 1 else 1)
                inputs = (C.c_void_p * 3)(*[C.addressof(source)] * 3)
                stage.attention_rows(weights, inputs, 0, start, result, count)
                post = vector()
                for i in range(count):
                    stage.convolution(lag3, result[i], 0, start + i, 1, post)
                    observed.append((result[i][0], post[0]))

            if rewind:
                step(0, width, 1)
                if commit(stage.sequence, width, keep - 1) != 1:
                    raise AssertionError("Rewound beyond retained history")
                stage.check(commit(stage.sequence, width, keep))
                del observed[keep:]
            else:
                for i in range(keep):
                    step(i, 1, 1)
            for i in range(keep, width + 1):
                step(i, 1, -1)
        return observed

    expected = execute(False)
    if len(set(expected[keep:])) < 2 or execute(True) != expected:
        raise AssertionError("Grouped history diverged after three rejected rows")


def rewind_boundary(library, gpu, full):
    """Cross the first sliding window, then replay rejected inputs through the oldest lag."""
    vector = C.c_float * HIDDEN
    lag3 = C.create_string_buffer(bytes.fromhex("803f000000000000") * HIDDEN)
    weights = equal_score_weights()
    weights[11] = weights[18] = C.addressof(lag3)
    for layer in ((0, 5) if full else (0,)):
        if layer:
            weights[12] = weights[13] = C.addressof(weights.backing[0])
        stage = CudaAttention(library, gpu, layer, layer + 1, True)
        commit = stage.lib.ifn_small_cuda_sequence_commit
        commit.argtypes = [C.c_void_p, C.c_int, C.c_int]

        def execute(trial, capacity):
            observed = []

            def advance(start, count, reject_from=None):
                source, result = (vector * count)(), (vector * count)()
                inputs = (C.c_void_p * 3)(*[C.addressof(source)] * 3)
                for i, row in enumerate(source):
                    row[0] = 9 if reject_from is not None and start + i >= reject_from else (start + i) % 7 - 3
                stage.attention_rows(weights, inputs, layer, start, result, count)
                post = vector()
                for i in range(count):
                    stage.convolution(lag3, result[i], layer, start + i, 1, post)
                    if reject_from is None or start + i < reject_from:
                        observed.append((result[i][0], post[0]))

            with stage.lane(capacity, attention_post=True):
                pos = 0
                boundaries = [(1025, 1), (2048, 3)]
                if full and capacity > 2049:
                    boundaries.append((limit, 3))
                for end, rejected in boundaries:
                    keep = end - rejected
                    while pos < keep - 1:
                        count = min(tile if full else 8, keep - 1 - pos)
                        advance(pos, count)
                        pos += count
                    stage.check(commit(stage.sequence, pos, pos))
                    if not full:
                        advance(pos, 1)
                        advance(keep, 1)
                        if commit(stage.sequence, end, keep) != 1:
                            raise AssertionError("Compact bank allowed a wrapped rewind")
                        if commit(stage.sequence, end, end) != 1:
                            raise AssertionError("Compact bank allowed a wrapped commit")
                        return
                    if trial and end + 1 == capacity:
                        # Both cursors are valid. Only the allocated row bound rejects this tile.
                        try:
                            advance(pos, capacity - pos + 1)
                        except RuntimeError as error:
                            if not str(error).endswith("error 1"):
                                raise
                        else:
                            raise AssertionError("Write beyond the lane accepted")
                    advance(pos, end - pos if trial else 1, keep)
                    if trial and commit(stage.sequence, end, pos) != 1:
                        raise AssertionError("Reopened committed history")
                    stage.check(commit(stage.sequence, end if trial else keep, keep))
                    for pos in range(keep, end):
                        advance(pos, 1)
                    if trial and commit(stage.sequence, end + 1, end + 1) != 1:
                        raise AssertionError("Committed a row before evaluation")
                    stage.check(commit(stage.sequence, end, end))
                    advance(end, 1)
                    pos = end + 1
                if pos <= limit:
                    stage.check(commit(stage.sequence, pos, pos))
                elif commit(stage.sequence, pos, pos) != 1:
                    raise AssertionError("Exceeded verifier limit")
            return observed

        limit = stage.lib.ifn_small_cuda_verify_capacity() if full else 1024
        if full and limit not in (2048, 32768):
            raise AssertionError(f"Unqualified verifier capacity {limit}")
        tile = getattr(stage.lib, "ifn_small_cuda_attention_tile", lambda: 128)()
        for capacity in sorted({2049, limit + 1} if full else {2049}):
            expected = execute(False, capacity)
            if full and (len(set(expected[-4:])) < 2 or execute(True, capacity) != expected):
                raise AssertionError(f"Incorrect rejected suffix replay at layer {layer}, capacity {capacity}")
    print("Full-history rollback matched" if full else "Compact window rejected overflow")


def run(library, gpu, wide=False, long_prompt=False):
    first = CudaAttention(library, gpu)
    second = CudaAttention(library, gpu)
    vector = C.c_float * HIDDEN
    # Taps [lag3, lag2, lag1, current] in BF16.
    taps = C.create_string_buffer(bytes.fromhex("00000000803f0000") * HIDDEN)

    def advance(sequence, branch, position, value, previous):
        source, out = vector(*([value] * HIDDEN)), vector()
        sequence.convolution(taps, source, 0, position, branch, out)
        expected = (value + previous) / math.sqrt(5)
        if max(abs(x - expected) for x in out) > 1e-6:
            raise AssertionError(f"Incorrect branch {branch} position {position}")

    def reject(sequence, branch, position):
        source, out = vector(), vector()
        status = sequence.lib.ifn_small_cuda_conv_step(
            sequence.sequence, taps, source, 0, position, branch, out)
        if status != 1:  # cudaErrorInvalidValue
            raise AssertionError(f"Expected invalid position or branch, got {status}")

    with first.lane(2):
        reject(first, 0, 1)
        advance(first, 0, 0, 2, 0)
        with second.lane(2):
            advance(second, 0, 0, 7, 0)
            advance(first, 1, 0, 5, 0)
            advance(second, 0, 1, 11, 7)
            reject(second, 0, 2)
        advance(first, 0, 1, 3, 2)
        advance(first, 1, 1, 13, 5)
        reject(first, 0, 1)
    with first.lane(1):
        advance(first, 0, 0, 17, 0)
        reject(first, 0, 1)
    attention_isolation(first, second, wide=wide)
    owner = CudaAttention(library, gpu, 0, 1, True)
    child = CudaAttention(library, gpu, 0, 1)
    share = owner.lib.ifn_small_cuda_sequence_share_dense
    share.argtypes = [C.c_void_p, C.c_void_p]
    # Six permanent children plus the owner leave one attachment free.
    with owner.lane(1), ExitStack() as lanes, child.lane(1):
        for _ in range(6):
            other = CudaAttention(library, gpu, 0, 1)
            lanes.enter_context(other.lane(1))
            owner.check(share(other.sequence, owner.sequence))
        last = CudaAttention(library, gpu, 0, 1)
        with last.lane(1):
            owner.check(share(last.sequence, owner.sequence))
            if share(child.sequence, owner.sequence) != 1:
                raise AssertionError("Ninth dense bank user accepted")
        owner.check(share(child.sequence, owner.sequence))
    attention_isolation(owner, child, share, wide=wide)
    with owner.lane(1), first.lane(1):
        if share(first.sequence, owner.sequence) != 1:
            raise AssertionError("Mismatched layer ranges accepted")
    with child.lane(1):
        with owner.lane(1):
            owner.check(share(child.sequence, owner.sequence))
        advance(child, 0, 0, 5, 0)
    with owner.retain_dense():
        attention_isolation(owner, child, share, CudaAttention(library, gpu, 5, 6, True), wide, long_prompt)
        slot = C.byref(owner.bank)
        with first.lane(1):
            if owner.lib.ifn_small_cuda_dense_bind(first.sequence, slot) != 1:
                raise AssertionError("Retained bank crossed stage boundaries")
        with child.lane(1):
            with owner.lane(1):
                owner.check(share(child.sequence, owner.sequence))
            if owner.lib.ifn_small_cuda_dense_release(slot) != 1:
                raise AssertionError("Released bank while a child still owned it")
            try:
                with owner.lane(1):
                    raise AssertionError("Admitted a new cohort before retirement")
            except RuntimeError as err:
                if not str(err).endswith("error 1"):
                    raise
        with owner.lane(1):
            advance(owner, 0, 0, 5, 0)
    # Constants belong to a bank, never to the history of the first
    # sequence that populated it. Distinguish MLP taps from attention taps.
    with owner.retain_dense(constants=True):
        attention_isolation(owner, child, share, wide=wide)
        with child.lane(1):
            if owner.lib.ifn_small_cuda_dense_bind(child.sequence, C.byref(owner.bank)) != 1:
                raise AssertionError("Changed constant residency across cohorts")
        current = C.create_string_buffer(bytes.fromhex("000000000000803f") * HIDDEN)
        source, out = vector(), vector()
        source[0] = 3
        with owner.lane(1), child.lane(1):
            owner.check(share(child.sequence, owner.sequence))
            child.convolution(current, source, 0, 0, 1, out)
            if abs(out[0] - 6 / math.sqrt(5)) > 1e-6:
                raise AssertionError("Wrong resident MLP taps")
        with owner.lane(1):
            # Changed source proves both banks of taps survive lane teardown.
            owner.convolution(taps, source, 0, 0, 1, out)
            if abs(out[0] - 6 / math.sqrt(5)) > 1e-6:
                raise AssertionError("Lost resident MLP taps")
            owner.convolution(current, source, 0, 0, 0, out)
            if abs(out[0] - 3 / math.sqrt(5)) > 1e-6:
                raise AssertionError("Lost resident attention taps")
    print("Device KV and convolution isolation, ordering, and reset passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--wide-dense", action="store_true")
    parser.add_argument("--long-prompt", action="store_true")
    parser.add_argument("--direct-chunk", action="store_true", help="Run the separate direct BF16 chunk probe")
    parser.add_argument("--rewind-boundary", choices=("full", "compact"))
    args = parser.parse_args()
    if args.rewind_boundary:
        if args.direct_chunk or args.wide_dense or args.long_prompt:
            parser.error("Use --rewind-boundary on its own")
        rewind_boundary(args.library, args.gpu, args.rewind_boundary == "full")
    elif args.direct_chunk:
        if args.wide_dense or args.long_prompt:
            parser.error("Use --direct-chunk on its own")
        direct_chunk_probe(args.library, args.gpu)
    else:
        run(args.library, args.gpu, args.wide_dense, args.long_prompt)
