#!/usr/bin/env python3
"""Exercise the compiled Small prompt scheduler with deterministic host callbacks."""

import argparse
import ctypes as C
from pathlib import Path

from inkling2_small_text import (
    DecodePost, DeviceAttention, DeviceConv, DeviceHead, DeviceRoute, DeviceRows, HIDDEN, LoadExpert,
    LoadLayer, Observe, ProjectionOps, PromptMoE, PromptPost, RoutedExpert, TextWeights, VOCAB,
)


def check_greedy(lib):
    greedy = lib.ifn_small_text_greedy
    greedy.argtypes = [C.POINTER(C.c_float)]
    greedy.restype = C.c_int
    logits = (C.c_float * VOCAB)()
    assert greedy(None) == -1 and greedy(logits) == 0
    for i in (0, *range(8, 16), VOCAB - 3, VOCAB - 2, VOCAB - 1):
        for invalid in (float("nan"), float("inf"), float("-inf")):
            logits[i] = invalid
            assert greedy(logits) == -1
        logits[i] = 1
        assert greedy(logits) == i
        logits[i] = 0
    logits[:] = [-3.0] * VOCAB
    logits[15] = logits[16] = -1.0
    assert greedy(logits) == 15
    # Exercise signed-zero ties within a lane and across the tail.
    logits[:] = [-2.0] * VOCAB
    for first, later in ((15, 16), (7, 15), (9, VOCAB - 1), (VOCAB - 2, VOCAB - 1)):
        logits[first], logits[later] = -0.0, 0.0
        assert greedy(logits) == first
        logits[first] = logits[later] = -2.0


def run(lib, widths, fail_at=None, grouped=False, post=False, mlp=False, fail_project=False, predict=False,
        invalid_row=False, decode=False, fail_decode=False, windows=None, verify=False):
    tile = lib.attention_tile
    total = sum(widths) + 1
    lane = (lib.ifn_small_text_create_post(total, b"cpu-scalar-fp32-v1", 24) if post else
            lib.ifn_small_text_create(total, b"cpu-scalar-fp32-v1", 24, True))
    assert lane
    width_bytes = HIDDEN * 4
    query = C.create_string_buffer(3 * width_bytes)
    ones = C.create_string_buffer(bytes.fromhex("803f") * HIDDEN)
    embed = (C.c_uint16 * HIDDEN)()
    weights = (TextWeights * total)()
    for i in range(total):
        weights[i] = TextWeights(C.addressof(embed), C.addressof(ones),
                                 C.addressof(query), C.addressof(ones), None)
    taps = (C.c_float * (total * 8 * HIDDEN))()
    scratch = (C.c_float * (2 * total * 9 * HIDDEN))()
    output = (C.c_float * (total * HIDDEN))()
    visits, tiles, conv = [], [], []

    @LoadLayer
    def load(_, layer, w):
        visits.append(layer)
        for i in range(24):
            w[i] = C.addressof(query)
        for i in (15, 16, 17, 20):
            w[i] = C.addressof(ones)
        if layer % 2:
            w[12] = None
        return 0

    @DeviceRows
    def rows(_, w, inputs, layer, position, dest, n):
        tiles.append((layer, position, n))
        if (layer, position) == fail_at:
            return 1
        for i in range(n):
            source = inputs[i % 3] + i * width_bytes
            C.memmove(dest + i * width_bytes, source, width_bytes)
            C.c_float.from_address(dest + i * width_bytes + 4 * (position + i)).value += 1
        if invalid_row and layer == 25 and position <= 8 < position + n:
            C.c_float.from_address(dest + (n - 1) * width_bytes).value = float("nan")
        return 0

    @DeviceAttention
    def single(ctx, w, inputs, layer, position, dest):
        return rows(ctx, w, inputs, layer, position, dest, 1)

    @DeviceConv
    def convolution(_, taps, source, layer, position, branch, dest):
        conv.append((layer, position, branch))
        C.memmove(dest, source, width_bytes)
        return 0

    @DeviceRoute
    def route(_, layer, router, bias, source, logits, ids, coeff, dest, grouped):
        C.memmove(dest, source, width_bytes)
        grouped[0] = 1
        return 0

    decoded = []

    @DecodePost
    def decode_row(_, layer, router, bias, source, ids, coeff, dest, grouped, filter_address, position):
        decoded.append((layer, position, filter_address))
        if fail_decode and layer == 25:
            return 1
        # The second stage exercises ordinary fallback, including its convolution.
        if layer >= 24:
            for i in range(8):
                ids[i], coeff[i] = i, float(i == 0)
        else:
            C.memmove(dest, source, width_bytes)
            grouped[0] = 1
        return 0

    @RoutedExpert
    def expert(_, layer, slot, source, dest):
        C.memmove(dest, source, width_bytes)
        return 0

    batches = []

    @PromptMoE
    def project(_, layer, router, bias, rows, count):
        # The scalar route callback is also the identity.
        batches.append((layer, count))
        return 0

    positions = []

    @PromptPost
    def convolved(ctx, layer, router, bias, rows, count, filter_address, position):
        positions.append((layer, position, count, filter_address))
        if fail_project and layer == 25:
            return 1
        return project(ctx, layer, router, bias, rows, count)

    heads = []
    logits = (C.c_float * (VOCAB + 1))()
    logits[VOCAB] = 123

    @DeviceHead
    def head(_, weights, count, source, dest):
        heads.append((count, source, dest))
        C.cast(dest, C.POINTER(C.c_float))[0] = 30
        return 0

    ops = ProjectionOps(head=head, attention=single, attention_rows=rows, convolution=convolution,
                        device_route=route)
    try:
        assert lib.ifn_small_text_attach_taps(lane, taps, len(taps)) == 0
        args = (lane, weights, load, LoadExpert(lambda *_: 1), ops)

        if verify:
            pair_head = C.CFUNCTYPE(C.c_int, *DeviceHead._argtypes_, C.c_int)
            launch = lib.ifn_small_text_verify_grouped
            launch.argtypes = [*lib.ifn_small_text_step.argtypes[:5], pair_head, C.c_size_t,
                               C.c_void_p, C.c_size_t, C.c_void_p, C.c_void_p, PromptPost]
            commit = lib.ifn_small_text_commit
            commit.argtypes = [C.c_void_p, C.c_size_t, C.c_size_t]
            scores = (C.c_float * (2 * VOCAB + 1))()
            scores[-1] = 123

            @pair_head
            def both(_, weights, size, source, dest, n):
                heads.append((size, n))
                scores[0], scores[VOCAB] = 30, -30
                return 0

            def check(n=2, size=C.sizeof(scratch)):
                return launch(*args, both, n, scratch, size, output, scores, convolved)

            assert check(1) and check(3) and check(size=1) and not visits
            if total > 3:
                limit = lib.ifn_small_text_verify_capacity()
                if total > limit:
                    assert check() and not visits
                    return
                assert total == limit
                # Reject one suffix at halfway and another on the penultimate
                # step. The final replay must overwrite the rejected row.
                start = 0
                while start < total:
                    end = start + 2
                    keep = end - int(end in (total // 2, total - 1))
                    assert not check() and check()
                    assert not commit(lane, end, keep)
                    assert positions[-1][:3] == (47, start, 2)
                    start = keep
                assert check() and scores[-1] == 123
                return bytes(taps)
            if fail_project:
                assert check() and positions[-1][:3] == (25, 0, 2)
                assert check() and visits == list(range(26)) and not heads
                return
            assert not check() and check()  # No second evaluation until committed.
            assert not commit(lane, 2, 1)
            assert not check() and not commit(lane, 3, 3)
            assert heads == [(VOCAB, 2)] * 2 and scores[-1] == 123
            assert 22 < scores[0] < 23 and scores[VOCAB] == -scores[0]
            assert positions == [(l, pos, 2, C.addressof(query)) for pos in (0, 1) for l in range(48)]
            return bytes(taps)

        def advance(n, size=C.sizeof(scratch)):
            if predict and n > 1 and n == widths[-1] and start + n == total - 1:
                return lib.ifn_small_text_prompt_post(*args, n, scratch, size, output, convolved, logits)
            if mlp and n > 1:
                return lib.ifn_small_text_prefill_grouped_post(*args, n, scratch, size, output, convolved)
            if grouped and n > 1:
                return lib.ifn_small_text_prefill_grouped(*args, n, scratch, size, output, project)
            return lib.ifn_small_text_prefill(*args, n, scratch, size, output)

        start = 0
        limit = 8192 if lib.layer_major and mlp and post else 128
        assert advance(limit + 1) and advance(1, 1) and not visits
        for width in widths:
            status = advance(width)
            if status:
                if invalid_row:
                    assert visits[-1] == 25 and batches[-1] == (24, width)
                    assert advance(1) and visits[-1] == 25
                    return
                if fail_project:
                    assert positions[-1][:3] == (25, 0, width)
                    assert advance(1) and visits[-1] == 25
                    return
                assert fail_at and tiles[-1][:2] == fail_at
                assert advance(1) and tiles[-1][:2] == fail_at
                return
            if start == 0:
                # The first synthetic row has one live coordinate. At the
                # stage cut the last four archived rows have yet to be
                # written. Check all eight in the finished second frame.
                base = width * 9 * HIDDEN
                assert scratch[base + HIDDEN] == 0  # zero embedding
                for block in range(1, 8):
                    value = scratch[base + (block + 1) * HIDDEN]
                    assert abs(value * value / HIDDEN - 1) < 1e-5, (block, value)
            start += width
        assert not fail_at and not invalid_row and start == total - 1
        if predict:
            assert heads == [(VOCAB, C.addressof(output) + (widths[-1] - 1) * width_bytes, C.addressof(logits))]
            assert 22 < logits[0] < 23 and logits[VOCAB] == 123
        if decode:
            ops.routed = expert
            status = lib.ifn_small_text_step_post(*args, output, None, decode_row)
            if fail_decode:
                assert status and decoded[-1][0] == 25 and advance(1)
                return
            assert not status
            assert decoded == [(l, total - 1, C.addressof(query)) for l in range(48)]
        else:
            assert lib.ifn_small_text_step(*args, Observe(), None, None, output, None) == 0
        assert advance(1)
        widths = widths + [1]
        # Caller-supplied partitions are the oracle for multi-window spans.
        expected = []
        projections = []
        start = 0
        for width, parts in zip(widths, (windows or [[w] for w in widths[:-1]]) + [[1]], strict=True):
            assert sum(parts) == width
            for layer in range(48):
                offset = start
                for count in parts:
                    if count > 1:
                        projections.append((layer, offset, count, C.addressof(query)))
                    expected.extend((layer, offset + i, min(tile, count - i)) for i in range(0, count, tile))
                    offset += count
            start += width
        if mlp:
            assert positions == projections
        if grouped or mlp:
            assert batches == [(l, w) for l, _, w, _ in projections]
        assert visits == list(range(48)) * len(widths)
        assert tiles == expected
        for branch in (0, 1):
            for layer in range(48):
                expected = [] if post and branch == 0 else list(range(total))
                if mlp and branch == 1:
                    expected = [sum(widths[:i]) for i, w in enumerate(widths) if w == 1]
                if decode and branch == 1 and layer < 24:
                    expected.remove(total - 1)
                assert [p for l, p, b in conv if (l, b) == (layer, branch)] == expected
        assert any(taps)
        return bytes(taps)
    finally:
        lib.ifn_small_text_destroy(lane)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("--wide-dense", action="store_true")
    parser.add_argument("--layer-major", action="store_true",
                        help="IFN_SMALL_LONG_PROMPT host with 128-row expert workspace")
    args = parser.parse_args()
    lib = C.CDLL(str(args.library.resolve()))
    check_greedy(lib)
    lib.layer_major = args.layer_major
    lib.attention_tile = 32 if args.wide_dense else 8
    lib.ifn_small_text_create.argtypes = [C.c_size_t, C.c_char_p, C.c_size_t, C.c_bool]
    lib.ifn_small_text_create.restype = C.c_void_p
    lib.ifn_small_text_create_post.argtypes = lib.ifn_small_text_create.argtypes[:3]
    lib.ifn_small_text_create_post.restype = C.c_void_p
    lib.ifn_small_text_destroy.argtypes = [C.c_void_p]
    lib.ifn_small_text_attach_taps.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t]
    lib.ifn_small_text_step.argtypes = [
        C.c_void_p, C.POINTER(TextWeights), LoadLayer, LoadExpert, C.POINTER(ProjectionOps),
        Observe, C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p,
    ]
    lib.ifn_small_text_step_post.argtypes = [
        *lib.ifn_small_text_step.argtypes[:5], C.c_void_p, C.c_void_p, DecodePost]
    lib.ifn_small_text_prefill.argtypes = [
        C.c_void_p, C.POINTER(TextWeights), LoadLayer, LoadExpert, C.POINTER(ProjectionOps),
        C.c_size_t, C.c_void_p, C.c_size_t, C.c_void_p,
    ]
    lib.ifn_small_text_prefill_grouped.argtypes = [*lib.ifn_small_text_prefill.argtypes, PromptMoE]
    lib.ifn_small_text_prefill_grouped_post.argtypes = [*lib.ifn_small_text_prefill.argtypes, PromptPost]
    lib.ifn_small_text_prompt_post.argtypes = [*lib.ifn_small_text_prefill_grouped_post.argtypes, C.c_void_p]
    assert run(lib, [2], post=True, verify=True) == run(lib, [1, 1], post=True)
    run(lib, [2], post=True, verify=True, fail_project=True)
    capacity = lib.ifn_small_text_verify_capacity()
    assert capacity in (128, 256, 1024, 2048)
    run(lib, [capacity], post=True, verify=True)
    assert run(lib, [capacity - 1], post=True, verify=True) == run(lib, [1] * (capacity - 1), post=True)
    baseline = run(lib, [4] * 33 + [1])
    for widths in ([4, 128, 1], [32, 64, 37], [5, 6, 7, 8, 9, 98]):
        assert run(lib, widths) == baseline
    assert run(lib, [5, 128], grouped=True) == baseline
    for post in (False, True):
        assert run(lib, [2, 1, 128, 2], mlp=True, post=post) == baseline
        assert run(lib, [5, 128], mlp=True, post=post, predict=True) == baseline
        run(lib, [13], mlp=True, post=post, fail_project=True)
    for grouped in (False, True):
        assert run(lib, [5, 128], grouped=grouped, post=True) == baseline
        run(lib, [13], (25, 0 if args.wide_dense else 8), grouped=grouped, post=True)
    run(lib, [13], (25, 0 if args.wide_dense else 8), grouped=True)
    run(lib, [13], mlp=True, post=True, invalid_row=True)
    assert run(lib, [5, 128], mlp=True, post=True, decode=True) == baseline
    run(lib, [5], mlp=True, post=True, decode=True, fail_decode=True)
    if args.layer_major:
        for span, parts in ((129, [127, 2]), (133, [128, 5]), (257, [128, 127, 2])):
            expected = run(lib, [3, *parts], mlp=True, post=True, predict=True)
            assert run(lib, [3, span], mlp=True, post=True, predict=True,
                       windows=[[3], parts]) == expected
        # A fault in stage two of a later window must poison the whole lane.
        run(lib, [133], fail_at=(25, 128), mlp=True, post=True, predict=True)
    print("Small native prompt schedule and tap agreement passed")
