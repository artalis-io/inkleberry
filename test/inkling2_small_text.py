#!/usr/bin/env python3
"""Run the standalone Small CPU or CUDA qualification decoder against pinned shards.

Python controls checkpoint views, tier budgets, scheduling and capture.
The 48-layer loop and cached positions execute in native code.
"""

import argparse
from collections import Counter, OrderedDict, defaultdict
from contextlib import ExitStack, contextmanager, nullcontext
import ctypes as C
import hashlib
from functools import lru_cache
from itertools import chain, islice
import json
import math
import mmap
import os
import time
from threading import Event, Lock
from pathlib import Path
import struct
import sys

try:
    import resource
except ImportError:  # Windows has no getrusage.
    resource = None

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from inkling2_small_ranges import mark, stage as trace_stage
from inkling2_small_reference import (
    EXPERTS, HIDDEN, LAYERS, PIN, PROVENANCE, SCHEMA, TOP_K, VOCAB,
    checkpoint_identity, host_memory, probe_steps,
)
from inkling2_small_moe import View

if os.getenv("INKLEBERRY_SMALL_RESIDENT_REPLAY"):
    from inkling2_small_resident_pair import timed as resident_timer
else:
    def resident_timer(name):
        return lambda fn: fn


BYTES = {"BF16": 2, "F32": 4, "U8": 1, "F8_E4M3": 1}
ABORTED = 1
PADDED_VOCAB = 201024
NATIVE_FP4 = "native-nvfp4x4-f32-v1"


def check_native_profile(lib, profile):
    marker = getattr(lib, "ifn_small_cuda_nvfp4x4_version", None)
    version = marker() if marker is not None else None
    if (marker is not None) != (profile == NATIVE_FP4) or (marker is not None and version not in (1, 2)):
        raise ValueError("Mismatched native NVFP4x4 prefill profile")
    return version


class TextWeights(C.Structure):
    _fields_ = [(name, C.c_void_p) for name in
                ("embed_row", "embed_norm", "final_query", "final_norm", "unembed")]


LoadLayer = C.CFUNCTYPE(C.c_int, C.c_void_p, C.c_size_t, C.POINTER(C.c_void_p))
LoadExpert = C.CFUNCTYPE(C.c_int, C.c_void_p, C.c_size_t, C.c_size_t, C.POINTER(View))
ProjectExpert = C.CFUNCTYPE(C.c_int, C.c_void_p, C.POINTER(View), C.c_void_p, C.c_void_p)

ProjectLinear = C.CFUNCTYPE(C.c_int, C.c_void_p, C.c_void_p, C.c_size_t, C.c_void_p,
                            C.c_size_t, C.c_void_p)

DeviceAttention = C.CFUNCTYPE(C.c_int, C.c_void_p, C.POINTER(C.c_void_p), C.POINTER(C.c_void_p),
                             C.c_size_t, C.c_size_t, C.c_void_p)
DeviceRows = C.CFUNCTYPE(C.c_int, *DeviceAttention._argtypes_, C.c_size_t)
DevicePair = C.CFUNCTYPE(C.c_int, C.c_void_p, C.POINTER(C.c_void_p), C.POINTER(C.c_void_p),
                         C.c_size_t, C.c_size_t, C.c_size_t, C.c_void_p)
DeviceConv = C.CFUNCTYPE(C.c_int, C.c_void_p, C.c_void_p, C.c_void_p, C.c_size_t, C.c_size_t,
                        C.c_size_t, C.c_void_p)

RoutedExpert = C.CFUNCTYPE(C.c_int, C.c_void_p, C.c_size_t, C.c_size_t, C.c_void_p, C.c_void_p)
ResidentGroup = C.CFUNCTYPE(C.c_int, C.c_void_p, C.c_size_t, C.POINTER(C.c_size_t),
                            C.c_void_p, C.c_void_p, C.c_void_p, C.POINTER(C.c_int))
DeviceRoute = C.CFUNCTYPE(C.c_int, C.c_void_p, C.c_size_t, C.c_void_p, C.c_void_p,
                         C.c_void_p, C.c_void_p, C.POINTER(C.c_size_t), C.POINTER(C.c_float),
                         C.c_void_p, C.POINTER(C.c_int))
DecodePost = C.CFUNCTYPE(C.c_int, *DeviceRoute._argtypes_[:5], *DeviceRoute._argtypes_[6:],
                         C.c_void_p, C.c_size_t)
PromptMoE = C.CFUNCTYPE(C.c_int, C.c_void_p, C.c_size_t, C.c_void_p, C.c_void_p, C.c_void_p,
                         C.c_size_t)
PromptPost = C.CFUNCTYPE(C.c_int, *PromptMoE._argtypes_, C.c_void_p, C.c_size_t)
DeviceHead = C.CFUNCTYPE(C.c_int, C.c_void_p, C.c_void_p, C.c_size_t, C.c_void_p, C.c_void_p)
DeviceHandoff = C.CFUNCTYPE(C.c_int, C.c_void_p, C.c_void_p, C.c_void_p, C.c_size_t)


class ProjectionOps(C.Structure):
    _fields_ = [("expert", ProjectExpert), ("linear", ProjectLinear),
                ("attention", DeviceAttention), ("convolution", DeviceConv),
                ("routed", RoutedExpert), ("head", DeviceHead), ("handoff", DeviceHandoff),
                ("resident_group", ResidentGroup), ("device_route", DeviceRoute),
                ("attention_rows", DeviceRows)]


Observe = C.CFUNCTYPE(C.c_int, C.c_void_p, C.c_void_p, C.c_void_p,
                     C.POINTER(C.c_size_t), C.c_void_p, C.c_size_t)


class ResidentWeights(C.Structure):
    _fields_ = [(name, C.c_void_p) for name in ("up", "up_scales", "down", "down_scales")] + [
        ("up_outer", C.c_float), ("down_outer", C.c_float), ("nvfp4", C.c_int),
    ]


def reference_rank(source, weights, bias):
    """Replay the router from captured FP32 inputs and original BF16 rows."""
    x = struct.unpack(f"<{HIDDEN}f", source)
    offsets = struct.unpack(f"<{EXPERTS}f", C.string_at(bias, 4 * EXPERTS))
    ranks = []
    for expert, offset in enumerate(offsets):
        raw = C.string_at(weights + expert * 2 * HIDDEN, 2 * HIDDEN)
        expanded = bytearray(4 * HIDDEN)
        expanded[2::4], expanded[3::4] = raw[::2], raw[1::2]
        row = struct.unpack(f"<{HIDDEN}f", expanded)
        dot = math.fsum(a * b for a, b in zip(row, x))
        e = math.exp(-abs(dot))
        ranks.append((1 if dot >= 0 else e) / (1 + e) + offset)
    return ranks


class Route(C.Structure):
    _fields_ = [("ids", C.c_int * 8), ("coefficients", C.c_float * 8), ("missing", C.c_uint)]


class CudaProjections:
    def __init__(self, path, gpu, cleanup):
        self.lib = C.CDLL(str(path.resolve()))
        self.gpu = gpu
        self.cleanup = cleanup
        self.routers = {}
        self.work = C.c_void_p()
        self.lib.ifn_small_cuda_expert_create.argtypes = [C.c_int, C.POINTER(C.c_void_p)]
        self.lib.ifn_small_cuda_expert_destroy.argtypes = [C.c_void_p]
        self.lib.ifn_small_cuda_expert_run.argtypes = [
            C.c_void_p, C.c_void_p, C.c_void_p, C.c_float, C.c_void_p, C.c_void_p,
            C.c_float, C.c_int, C.c_void_p, C.c_void_p,
        ]
        self.lib.ifn_small_cuda_linear.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t,
                                                  C.c_void_p, C.c_size_t, C.c_void_p]
        self.lib.ifn_small_cuda_expert_resident.argtypes = self.lib.ifn_small_cuda_expert_run.argtypes
        self.lib.ifn_small_cuda_head.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t, C.c_void_p, C.c_void_p]
        self.lib.ifn_small_cuda_cache_info.argtypes = [C.c_int, C.POINTER(C.c_size_t)]
        self.lib.ifn_small_cuda_cache_free.argtypes = [C.c_int, C.c_void_p]
        self.lib.ifn_small_cuda_cache_upload.argtypes = [
            C.c_int, C.POINTER(C.c_void_p), C.POINTER(C.c_size_t), C.c_size_t, C.POINTER(C.c_void_p),
        ]
        self.check(self.lib.ifn_small_cuda_expert_create(gpu, C.byref(self.work)))
        cleanup.callback(self.close)

    @staticmethod
    def check(code):
        if code:
            raise RuntimeError(f"CUDA expert projection failed: CUDA error {code}")

    def close(self):
        self.check(self.lib.ifn_small_cuda_expert_destroy(self.work))

    def allocate_source(self, size):
        create = self.lib.ifn_small_cuda_source_create
        create.argtypes = [C.c_int, C.c_size_t, C.POINTER(C.c_void_p)]
        pointer = C.c_void_p()
        self.check(create(self.gpu, size, C.byref(pointer)))
        return pointer.value

    def free_source(self, pointer):
        destroy = self.lib.ifn_small_cuda_source_destroy
        destroy.argtypes = [C.c_int, C.c_void_p]
        self.check(destroy(self.gpu, pointer))

    def linear(self, weights, rows, source, cols, result):
        self.check(self.lib.ifn_small_cuda_linear(self.work, weights, rows, source, cols, result))

    def router_address(self, layer, weights):
        if layer not in self.routers:
            address = C.c_void_p()
            self.check(self.lib.ifn_small_cuda_cache_upload(
                self.gpu, (C.c_void_p * 1)(weights), (C.c_size_t * 1)(2 * EXPERTS * HIDDEN),
                1, C.byref(address)))
            self.cleanup.callback(self.free_router, address)
            self.routers[layer] = address
        return self.routers[layer]

    def resident_router(self, layer, weights, rows, source, cols, result):
        if rows != EXPERTS or cols != HIDDEN:
            raise RuntimeError("Unexpected Small router geometry")
        linear = self.lib.ifn_small_cuda_linear_resident
        linear.argtypes = self.lib.ifn_small_cuda_linear.argtypes
        self.check(linear(self.work, self.router_address(layer, weights), rows, source, cols, result))

    def free_router(self, address):
        self.check(self.lib.ifn_small_cuda_cache_free(self.gpu, address))

    def head(self, weights, rows, source, result):
        self.check(self.lib.ifn_small_cuda_head(self.work, weights, rows, source, result))

    @staticmethod
    def factors(views):
        return [
            struct.unpack("<f", C.string_at(view.amax, 4))[0] / view.denominator
            if view.nvfp4 else 0.0 for view in (views[0], views[1])
        ]

    def project(self, views, source, result):
        first, second = views[0], views[1]
        factors = self.factors(views)
        self.check(self.lib.ifn_small_cuda_expert_run(
            self.work, first.weights, first.scales, factors[0],
            second.weights, second.scales, factors[1], int(first.nvfp4), source, result))


class PinnedVictims:
    """Track only recency and source identity. The stage still owns every slot."""

    def __init__(self):
        self.clock = 0
        self.last = {}
        self.by_size = defaultdict(OrderedDict)
        self.choices = 0

    def touch(self, key, size, pinned):
        self.clock += 1
        self.last[key] = self.clock
        queue = self.by_size[size]
        queue.pop(key, None)
        if key in pinned:
            queue[key] = None

    def forget(self, key, size):
        del self.last[key]
        self.by_size[size].pop(key, None)

    def choose(self, oldest, size, pinned):
        if oldest in pinned:
            return oldest
        queue = self.by_size.get(size)
        while queue:
            candidate = next(iter(queue))
            # Host memory can turn over independently of the GPU.
            if candidate not in pinned:
                queue.popitem(last=False)
                continue
            now = self.clock + 1
            age = now - self.last[candidate]
            # Protect this group's earlier accesses and avoid displacing hot sources.
            if age >= TOP_K and 2 * age >= now - self.last[oldest]:
                self.choices += 1
                return candidate
            break
        return oldest


class SegmentedLRU:
    """Track only eviction order. DeviceExperts owns the actual slots."""

    def __init__(self, limit, match_slots=False):
        self.limit = limit
        self.match_slots = match_slots
        self.protected = OrderedDict()
        self.probation = OrderedDict()
        self.used = 0

    def touch(self, key):
        if key in self.protected:
            self.protected.move_to_end(key)
            return
        size = self.probation.pop(key)
        self.protected[key] = size
        self.used += size
        while self.used > self.limit:
            older, length = self.protected.popitem(last=False)
            self.used -= length
            self.probation[older] = length

    def forget(self, key):
        if key in self.protected:
            self.used -= self.protected.pop(key)
        else:
            del self.probation[key]


@lru_cache(maxsize=LAYERS)
def _expert_keys(layer):
    """Reuse immutable identities across prompts without retaining demand or scores."""
    return tuple((layer, e) for e in range(EXPERTS))


class WindowFrequency:
    """Stage-local eviction order. Scores survive eviction, slots do not."""

    def __init__(self, *, match_slots=False):
        self.match_slots = match_slots
        self.scores = {}
        self.queues = [OrderedDict() for _ in range(32)]
        self.touches = 0

    def reset(self, entries):
        """Forget popularity between joined cohorts. Retain all slots in LRU order."""
        self.scores.clear()
        for queue in self.queues:
            queue.clear()
        self.queues[0].update(dict.fromkeys(entries))
        self.touches = 0

    def touch(self, key, entries, prompt):
        if self.touches >= 65536:
            # Age the bounded layer/expert table and restore LRU ties.
            self.scores = {k: v // 2 for k, v in self.scores.items() if v > 1}
            for queue in self.queues:
                queue.clear()
            for resident in entries:
                self.queues[self.scores.get(resident, 0)][resident] = None
            self.touches = 0
        score = self.scores.get(key, 0)
        self.queues[score].pop(key, None)
        score = min(31, score + (1 if prompt else 4))
        self.scores[key] = score
        self.queues[score][key] = None
        self.touches += 1

    def forget(self, key):
        del self.queues[self.scores.get(key, 0)][key]

    def victim(self, held, newest=False, *, entries=None, reuse_bytes=0):
        if self.match_slots and reuse_bytes:
            # Traverse low scores first. Cross bucket boundaries so a
            # sparse score bucket does not force a fresh allocation.
            candidates = chain.from_iterable(self.queues)
            first = next((k for k in candidates if k not in held), None)
            if first is None:
                raise RuntimeError("Small prompt working set exceeds device budget")
            if entries[first][1] == reuse_bytes:
                return first
            return next((k for k in islice(candidates, 31)
                         if k not in held and entries[k][1] == reuse_bytes), first)
        for queue in self.queues:
            # In a cyclic layer scan the oldest tie can be the very next
            # layer. Reverse only ties and never retire a protected pick.
            for key in reversed(queue) if newest else queue:
                if key not in held:
                    return key
        raise RuntimeError("Small prompt working set exceeds device budget")


def prompt_tiles(gpu, reuse):
    """Report actual tile occupancy. Older probes use only powers of two."""
    widths = getattr(gpu.lib, "ifn_small_cuda_prompt_widths", None)
    if (reuse == 8 or hasattr(gpu.lib, "ifn_small_cuda_dense_rows")) and widths is not None:
        counts = (C.c_ulonglong * 8)()
        widths.argtypes = [C.c_void_p, C.POINTER(C.c_ulonglong)]
        gpu.check(widths(gpu.work, counts))
        return dict(zip(("single", "pair", "triple", "quad", "five", "six", "seven", "octet"), counts))
    counts = (C.c_ulonglong * 3)()
    gpu.check(gpu.lib.ifn_small_cuda_prompt_counts(gpu.work, counts))
    tiles = dict(zip(("single", "pair", "quad"), counts))
    if reuse == 8:
        count = C.c_ulonglong()
        query = gpu.lib.ifn_small_cuda_prompt_octets
        query.argtypes = [C.c_void_p, C.POINTER(C.c_ulonglong)]
        gpu.check(query(gpu.work, C.byref(count)))
        tiles["octet"] = count.value
    return tiles


class ScanBands:
    """Rank only completed prompt layers. DeviceExperts still owns all slots."""

    def __init__(self):
        self.by_key = {}
        self.queues = [OrderedDict() for _ in range(16)]

    def forget(self, key):
        queue = self.by_key.pop(key, None)
        if queue is not None:
            del queue[key]

    def rank(self, key, band):
        self.forget(key)
        queue = self.queues[2 * min(7, band) + int(key[0] >= 40)]
        queue[key] = None
        self.by_key[key] = queue

    def victims(self, layer, fallback):
        # Prefer a matching slot only within a tie. Never skip a colder band.
        first = int(layer >= 40)
        for i in range(len(self.queues)):
            yield self.queues[i ^ first]
        yield fallback


class DeviceExperts:
    def __init__(self, projections, budget, reserve, cleanup, device_route=False,
                 refill_group=False, reuse_slots=False, slot_window=1, prefer_pinned=False, protected_percent=0,
                 prompt_overlap=False, prompt_reuse=1, frequency_cache=False, prefill_only=False, decode_overlap=False,
                 frequency_rows=0, frequency_mru=False):
        self.projections = projections
        self.budget = budget
        self.reserve = reserve
        self.entries = OrderedDict()
        self.resident = self.peak = self.hits = self.misses = self.evictions = self.uploaded = 0
        self.reuse_slots = reuse_slots
        self.slot_window = slot_window
        if not 0 <= protected_percent < 100 or protected_percent and (prefer_pinned or refill_group):
            raise ValueError("Invalid segmented cache configuration")
        if frequency_cache and (protected_percent or prefer_pinned or refill_group or slot_window != 1):
            raise ValueError("Frequency cache requires exclusive victim selection")
        if prefill_only and not frequency_cache:
            raise ValueError("Prefill-only selection requires frequency tracking")
        if frequency_rows < 0 or (frequency_rows and not frequency_cache):
            raise ValueError("Invalid frequency window")
        if frequency_mru and not frequency_cache:
            raise ValueError("MRU tie breaking requires frequency tracking")
        self.frequency_mru = frequency_mru
        self.frequency_rows = frequency_rows
        self.prefill_only = prefill_only
        self.frequency = WindowFrequency() if frequency_cache else None
        self.segments = SegmentedLRU(budget * protected_percent // 100) if protected_percent else None
        self.victims = PinnedVictims() if prefer_pinned else None
        self.reused = self.pinned_uploads = self.lookahead_bytes = 0
        self.mx_uploads = self.mx_pinned_uploads = 0
        self.lookahead = None
        if reuse_slots:
            projections.lib.ifn_small_cuda_cache_overwrite.argtypes = [
                C.c_int, C.c_void_p, C.c_size_t, C.POINTER(C.c_void_p), C.POINTER(C.c_size_t), C.c_size_t]
        # Host intervals. Early resident projection may overlap cache staging.
        self.prompt_route_ns = self.prompt_stage_ns = self.prompt_project_ns = 0
        self.prompt_copy_ns = self.prompt_windows = 0
        self.upload_call_ns = self.prompt_load_ns = self.prompt_evict_ns = self.prompt_pinned_copy_ns = 0
        self.prompt_reuse = prompt_reuse
        if prompt_reuse != 1:
            if not device_route or prompt_reuse not in (2, 4, 8):
                raise ValueError("Prompt reuse requires device routing and two, four or eight rows")
            lib = projections.lib
            lib.ifn_small_cuda_prompt_reuse.argtypes = [C.c_void_p, C.c_int]
            lib.ifn_small_cuda_prompt_counts.argtypes = [C.c_void_p, C.POINTER(C.c_ulonglong)]
            projections.check(lib.ifn_small_cuda_prompt_reuse(projections.work, prompt_reuse))
        self.decode_overlap = decode_overlap
        self.split_groups = 0
        if decode_overlap and (not prompt_overlap or refill_group):
            raise ValueError("Decode overlap requires prompt overlap without rerouting")
        self.ep_peer = self.ep_pool = self.ep_picks = None
        self.prompt_scan = False
        self.scan_recycle = False
        self.scan_keep_rows = 0
        self.scan_rank_tail = 0
        self.scan_keep_pinned = False
        self.scan_cold = OrderedDict()
        self.scan_bands = None
        self.scan_mx_percent = 0
        self.scan_bytes = [0, 0]
        self.scan_dma = False
        self.scan_upload = None
        self.scan_staged = None
        self.staged_bytes = 0
        self.scan_pair = ()
        self.prompt_overlap = prompt_overlap
        self.split_windows = self.early_picks = 0
        if prompt_overlap:
            if not device_route:
                raise ValueError("Prompt overlap requires device routing")
            lib = projections.lib
            lib.ifn_small_cuda_prompt_abort.argtypes = [C.c_void_p]
            lib.ifn_small_cuda_prompt_busy_refills.argtypes = [C.c_void_p]
            lib.ifn_small_cuda_prompt_busy_refills.restype = C.c_ulonglong
        self.decode_peer = None
        self.live = None
        self.finish_stripes = None
        self.peer_groups = self.peer_rows = 0
        self.group_hits = 0
        self.device_route = device_route
        self.refill_group = refill_group
        self.refilled = self.route_misses = 0
        if device_route:
            lib = projections.lib
            lib.ifn_small_cuda_routes_enable.argtypes = [C.c_void_p]
            lib.ifn_small_cuda_route_update.argtypes = [
                C.c_void_p, C.c_int, C.c_int, C.POINTER(ResidentWeights),
            ]
            lib.ifn_small_cuda_route_group.argtypes = [
                C.c_void_p, C.c_int, C.c_void_p, C.c_void_p, C.c_void_p,
                C.POINTER(Route), C.c_void_p, C.c_void_p,
            ]
            if decode_overlap:
                lib.ifn_small_cuda_decode_overlap.argtypes = lib.ifn_small_cuda_route_group.argtypes
                lib.ifn_small_cuda_prompt_project.argtypes = [
                    C.c_void_p, C.c_int, C.POINTER(C.c_int), C.c_void_p, C.c_int]
            projections.check(lib.ifn_small_cuda_routes_enable(projections.work))
        cleanup.callback(self.close)

    def enable_lookahead(self, cleanup):
        if self.segments:
            raise ValueError("Lookahead requires global LRU order")
        from inkling2_small_lookahead import Lookahead
        self.lookahead = Lookahead(self.projections, cleanup)

    def needs_eviction(self, size, free):
        return self.resident + size > self.budget or free < self.reserve + (2 << 20) + size

    def prefer_decode_layers(self, cut):
        # Both prompt stripes have joined. Scalar decode visits only this
        # stage's layers. Keep LRU order within each half, without moving data.
        for key in reversed(list(self.entries)):
            if int(key[0] >= cut) != self.projections.gpu:
                self.entries.move_to_end(key, last=False)

    def local_frequency(self, demand, cut, stage):
        """A solo owner can reuse only its part of the striped prompt."""
        local = [row if int(layer >= cut) == stage else {} for layer, row in enumerate(demand)]
        return self.prompt_frequency(local, match_slots=True)

    @contextmanager
    def prompt_frequency(self, demand, *, match_slots=False):
        """Seed decode scores from both prompts. Only resident slots survive pair exit."""
        if self.segments or self.frequency or self.victims or self.slot_window != 1:
            raise ValueError("Incompatible decode eviction policies")
        counts = WindowFrequency(match_slots=match_slots)
        # One decode hit is four points. Give even the busiest prompt
        # expert room to earn a higher score after the first token.
        for layer, row in enumerate(demand):
            if row:
                keys = _expert_keys(layer)
                for e, n in row.items():
                    counts.scores[keys[e]] = 4 * min(7, math.isqrt(n) // 4)
        for key in self.entries:
            counts.queues[counts.scores.get(key, 0)][key] = None
        self.frequency = counts
        try:
            yield
        finally:
            self.frequency = None
            for queue in counts.queues:
                for key in queue:
                    self.entries.move_to_end(key)

    @contextmanager
    def protect_decode_hits(self, percent=90, *, match_slots=False):
        """Protect second touches for this decode only. Keep real slot ownership unchanged."""
        if self.segments or self.frequency or self.victims or self.slot_window != 1:
            raise ValueError("Incompatible decode eviction policies")
        if not 0 < percent < 100:
            raise ValueError("Invalid decode protection fraction")
        segments = SegmentedLRU(self.resident * percent // 100, match_slots)
        segments.probation.update((k, row[1]) for k, row in self.entries.items())
        self.segments = segments
        try:
            yield
        finally:
            self.segments = None
            # The next prefill owns its usual scan policy. Hand it the
            # surviving slots in probation then protected recency order.
            for queue in (segments.probation, segments.protected):
                for key in queue:
                    self.entries.move_to_end(key)

    def scan_demand(self, picks, counts):
        # Restrict only the retention signal. Uploads, LRU touches, prompt
        # accounting and decode frequency initialization use every pick.
        if self.scan_rank_tail and len(picks) > self.scan_rank_tail * TOP_K:
            return Counter(picks[-self.scan_rank_tail * TOP_K:])
        return counts

    def rank_scan(self, layer, counts, pinned):
        # Both uploaders have joined. Reconsider even unused predictions and
        # stale slots from the last visit. Pinned sources are cheap to reload.
        for expert in range(EXPERTS - 1, -1, -1):
            key = (layer, expert)
            if key in self.entries:
                if self.scan_bands is not None:
                    self.scan_bands.rank(key, counts[expert] // self.scan_keep_rows)
                    continue
                self.scan_cold.pop(key, None)
                if counts[expert] < self.scan_keep_rows or (not self.scan_keep_pinned and key in pinned):
                    self.scan_cold[key] = None

    def evict(self, reuse_bytes=0, pinned=None, held=(), *, scan_layer=None, pool=None):
        order = self.entries
        if self.segments:
            # Under reserve pressure even the protected list may have to shrink.
            order = self.segments.probation or self.segments.protected
        # Grouped refills can hold a selection. The recency list stays
        # current even while frequency determines the prompt victims.
        by_score = self.frequency and (held or not self.prefill_only)
        key = (self.frequency.victim(held, self.frequency_mru and bool(held),
                                     entries=self.entries, reuse_bytes=reuse_bytes)
               if by_score else next(iter(order)))
        if scan_layer is not None:
            # In a cyclic sweep the layer just visited has the longest
            # distance to its next use. Protect every chunk of this layer.
            queues = (self.scan_cold, order) if self.scan_keep_rows else (order,)
            if self.scan_bands is not None:
                queues = self.scan_bands.victims(scan_layer, order)
            key = next((k for queue in queues for k in reversed(queue)
                        if k[0] != scan_layer and k[0] not in self.scan_pair
                        and (pool is None or (k[0] >= 40) == pool)), None)
            if key is None:
                raise RuntimeError("Small scan layer exceeds device budget")
        # Search only probation. The current pair owns every held slot,
        # including freshly selected experts near the end of a short queue.
        if (reuse_bytes and self.segments and self.segments.match_slots
                and self.segments.probation and order[key] != reuse_bytes):
            key = next((k for k in islice(order, 1, 32)
                        if k not in held and order[k] == reuse_bytes), key)
        if self.victims and reuse_bytes:
            key = self.victims.choose(key, reuse_bytes, pinned)
        if reuse_bytes and self.slot_window > 1 and self.entries[key][1] != reuse_bytes:
            # A refill can already own up to TOP_K - 1 freshly touched slots.
            # Keep those out of the scan. On a miss, ordinary LRU still applies.
            limit = min(self.slot_window, len(order) - (TOP_K - 1))
            if limit > 1:
                for candidate in islice(order, 1, limit):
                    if self.entries[candidate][1] == reuse_bytes:
                        key = candidate
                        break
        if key in held:
            queues = (order, self.segments.protected) if self.segments and self.segments.probation else (order,)
            key = next((candidate for queue in queues for candidate in queue if candidate not in held), None)
            if key is None:
                raise RuntimeError("Small active expert selection exceeds budget")
        pointer, size, _, _, _ = self.entries[key]
        if self.device_route:
            self.update_route(key, None)
        if size != reuse_bytes:
            self.projections.check(self.projections.lib.ifn_small_cuda_cache_free(self.projections.gpu, pointer))
        del self.entries[key]
        if self.scan_bands is not None:
            self.scan_bands.forget(key)
        elif self.scan_keep_rows:
            self.scan_cold.pop(key, None)
        if self.frequency:
            self.frequency.forget(key)
        if self.segments:
            self.segments.forget(key)
        if self.victims:
            self.victims.forget(key, size)
        self.resident -= size
        if self.scan_mx_percent:
            self.scan_bytes[key[0] >= 40] -= size
        self.evictions += 1
        return pointer if size == reuse_bytes else None

    def close(self):
        while self.entries:
            self.evict()

    def touch(self, ram, key):
        if self.segments:
            self.segments.touch(key)
        else:
            self.entries.move_to_end(key)
        if self.victims:
            self.victims.touch(key, self.entries[key][1], ram.pinned)
        if ram is not None and key in ram.entries:
            ram.entries.move_to_end(key)

    def access(self, loader, layer, expert, *, prompt=False, held=()):
        key = (layer, expert)
        if key in self.entries:
            self.hits += 1
            self.touch(loader.expert_ram, key)
            if self.frequency:
                self.frequency.touch(key, self.entries, prompt)
        else:
            self.misses += 1
            pending = self.lookahead and self.lookahead.pending
            if pending and (pending[0] != key or key not in loader.expert_ram.entries):
                raise RuntimeError("Small lookahead crossed another RAM lookup")
            views = (View * 2)()
            if prompt:
                load_start = time.perf_counter_ns()
            loader.expert(layer, expert, views)
            if prompt:
                self.prompt_load_ns += time.perf_counter_ns() - load_start
            addresses = [v for i in range(2) for v in (views[i].weights, views[i].scales)]
            sizes = [v for i in range(2) for v in (views[i].weight_bytes, views[i].scale_bytes)]
            if layer >= 40 and hasattr(self.projections.lib, "ifn_small_cuda_mx_scales"):
                validate = self.projections.lib.ifn_small_cuda_mx_scales
                for view in views:
                    self.projections.check(validate(view.scales, view.scale_bytes))
            size = sum(sizes)
            info = C.c_size_t()
            self.projections.check(self.projections.lib.ifn_small_cuda_cache_info(
                self.projections.gpu, C.byref(info)))
            recycled = None
            minimum = self.reserve + (2 << 20)
            # A retired slot of identical size needs no allocation margin.
            recycle_min = self.reserve if prompt and self.prompt_scan and self.scan_recycle else minimum
            chunks = (C.c_void_p * 4)(*addresses)
            lengths = (C.c_size_t * 4)(*sizes)
            # Grow the two pools on demand. At the class limit retire
            # only a matching slot, keeping the global free-space reserve.
            mx = layer >= 40
            limit = self.budget
            if prompt and self.scan_mx_percent:
                share = self.scan_mx_percent if mx else 100 - self.scan_mx_percent
                limit = self.budget * share // 100
                if size > limit:
                    raise RuntimeError("Small expert exceeds its scan pool")
            while not pending and self.entries:
                full = prompt and self.scan_mx_percent and self.scan_bytes[mx] + size > limit
                if not full and not self.needs_eviction(size, info.value):
                    break
                # Only reuse a retired slot within the byte budget and free-space reserve.
                reuse = self.reuse_slots and self.resident <= self.budget and info.value >= recycle_min
                if prompt:
                    evict_start = time.perf_counter_ns()
                recycled = self.evict(size if reuse else 0,
                                      loader.expert_ram.pinned if self.victims else None, held,
                                      scan_layer=layer if prompt and self.prompt_scan else None,
                                      pool=mx if full else None)
                if prompt:
                    self.prompt_evict_ns += time.perf_counter_ns() - evict_start
                if recycled is not None:
                    break
                self.projections.check(self.projections.lib.ifn_small_cuda_cache_info(
                    self.projections.gpu, C.byref(info)))
            self.uploaded += size
            if getattr(self, "trace_uploads", None) is not None:
                self.trace_uploads.append(key)
            pinned = loader.expert_ram is not None and key in loader.expert_ram.pinned
            if pinned:
                self.pinned_uploads += size
            if mx:
                self.mx_uploads += size
                if pinned:
                    self.mx_pinned_uploads += size
            gpu = self.projections
            pointer = C.c_void_p(recycled)
            staged = self.scan_staged if not pinned and getattr(loader, "scan", False) else None
            refill = None if pinned or prompt else getattr(loader, "decode_stage", None)
            copy_start = time.monotonic_ns()
            if pending:
                pointer.value = self.lookahead.consume(key, addresses[0], size)
                self.reused += 1
                self.lookahead_bytes += size
            elif recycled is not None:
                try:
                    if refill is not None:
                        refill(gpu.gpu, size, chunks, lengths, C.byref(pointer))
                    elif staged is not None:
                        gpu.check(staged(gpu.work, size, chunks, lengths, 4, C.byref(pointer)))
                    elif self.scan_dma and getattr(loader, "scan", False):
                        gpu.check(gpu.lib.ifn_small_cuda_scan_overwrite(
                            gpu.work, recycled, size, chunks, lengths, 4))
                    else:
                        gpu.check(gpu.lib.ifn_small_cuda_cache_overwrite(
                            gpu.gpu, recycled, size, chunks, lengths, 4))
                except BaseException:
                    gpu.check(gpu.lib.ifn_small_cuda_cache_free(gpu.gpu, recycled))
                    raise
                self.reused += 1
            elif size > self.budget or info.value < minimum + size:
                return views
            elif refill is not None:
                refill(gpu.gpu, size, chunks, lengths, C.byref(pointer))
            elif self.scan_upload is not None and getattr(loader, "scan", False):
                upload = staged if staged is not None else self.scan_upload
                gpu.check(upload(gpu.work, size, chunks, lengths, 4, C.byref(pointer)))
            else:
                gpu.check(gpu.lib.ifn_small_cuda_cache_upload(
                    gpu.gpu, chunks, lengths, 4, C.byref(pointer)))
            elapsed = time.monotonic_ns() - copy_start
            self.upload_call_ns += elapsed
            if getattr(self, "trace_calls", None) is not None:
                self.trace_calls.append((copy_start, copy_start + elapsed))
            if (staged is not None or refill is not None) and not pending:
                self.staged_bytes += size
            if prompt:
                self.prompt_copy_ns += elapsed
                if pinned:
                    self.prompt_pinned_copy_ns += elapsed
            offsets = (0, sizes[0], sizes[0] + sizes[1], sizes[0] + sizes[1] + sizes[2])
            self.entries[key] = (pointer.value, size, offsets, self.projections.factors(views),
                                 views[0].nvfp4)
            if self.segments:
                self.segments.probation[key] = size
            if self.victims:
                self.victims.touch(key, size, loader.expert_ram.pinned)
            self.resident += size
            if self.scan_mx_percent:
                self.scan_bytes[mx] += size
            self.peak = max(self.peak, self.resident)
            # Register ownership before publication so a failed route
            # update still leaves a discoverable slot for cleanup.
            if self.frequency:
                self.frequency.touch(key, self.entries, prompt)
            if self.device_route:
                self.update_route(key, C.byref(self.descriptor(key)))
        return None

    def project(self, loader, layer, expert, source, result):
        if self.lookahead:
            try:
                return self.project_slot(loader, layer, expert, source, result)
            except BaseException:
                self.lookahead.discard()
                raise
        return self.project_slot(loader, layer, expert, source, result)

    def project_slot(self, loader, layer, expert, source, result):
        transient = self.access(loader, layer, expert)
        if self.lookahead:
            self.lookahead.stage(self, loader.expert_ram, (layer, expert))
        if transient is not None:
            self.projections.project(transient, source, result)
            return
        pointer, _, offsets, factors, nvfp4 = self.entries[layer, expert]
        up, up_scale, down, down_scale = [pointer + offset for offset in offsets]
        self.projections.check(self.projections.lib.ifn_small_cuda_expert_resident(
            self.projections.work, up, up_scale, factors[0], down, down_scale, factors[1],
            int(nvfp4), source, result))

    def descriptor(self, key):
        pointer, _, offsets, factors, nvfp4 = self.entries[key]
        return ResidentWeights(*(pointer + offset for offset in offsets), *factors, nvfp4)

    def update_route(self, key, descriptor):
        self.projections.check(self.projections.lib.ifn_small_cuda_route_update(
            self.projections.work, *key, descriptor))
        if self.live is not None:
            self.live[key[0]][key[1]] = descriptor is not None

    def pair_residency(self, layer):
        # The stripe dispatcher consumes the mask before either uploader
        # can mutate the directory. Suffix verification already maintains it.
        if self.live is not None:
            return self.live[layer]
        flags = (C.c_uint8 * EXPERTS)()
        for expert in range(EXPERTS):
            flags[expert] = (layer, expert) in self.entries
        return flags

    def enable_solo_stripe(self):
        if self.entries or self.live is not None:
            raise ValueError("Enable striped decode before publishing slots")
        lib = self.projections.lib
        lib.ifn_small_cuda_solo_stripe.argtypes = [C.c_void_p, *lib.ifn_small_cuda_route_group.argtypes[:6],
                                                   C.POINTER(C.c_uint8)]
        self.live = [(C.c_uint8 * EXPERTS)() for _ in range(LAYERS)]

    def refill(self, loader, layer, route, source=None):
        # Resolve all slots in the same order as scalar fallback. Inserting a
        # missing expert can evict a later slot even if it was initially hot.
        banks = expert_extents(loader.shards, layer, route.ids[0])
        required = TOP_K * sum(length for _, parts in banks for _, _, length in parts[:2])
        if required > self.budget:
            return False
        free = C.c_size_t()
        gpu = self.projections
        gpu.check(gpu.lib.ifn_small_cuda_cache_info(gpu.gpu, C.byref(free)))
        if free.value + self.resident < self.reserve + required + (2 << 20):
            return False
        # Frequency and probation can evict a just-inserted pick before
        # the next upload. Plain LRU keeps the last eight touches itself.
        protect = self.segments or (self.frequency and not self.prefill_only)
        held = {(layer, expert) for expert in route.ids} if protect else ()
        remote = 0
        if self.decode_peer is not None and source is not None:
            peer = self.ep_peer
            remote = sum(1 << i for i, expert in enumerate(route.ids)
                         if route.missing & (1 << i) and (layer, expert) in peer.entries)
            if remote:
                gpu.check(self.decode_peer(gpu.work, peer.projections.work, C.byref(route), source, remote))
                self.peer_groups += 1
                self.peer_rows += remote.bit_count()
        for i, expert in enumerate(route.ids):
            target = self.ep_peer if remote & (1 << i) else self
            if target.access(loader, layer, expert, held=held) is not None:
                raise RuntimeError("Device capacity changed during Small group refill")
        if any((layer, expert) not in self.entries for i, expert in enumerate(route.ids)
               if not remote & (1 << i)):
            raise RuntimeError("Incomplete Small group refill")
        return True

    @trace_stage(b"ifn_stage_joint")
    def pair(self, loader, layer, weights, bias, rows, count, *, striped=False, parallel=False, temporal=None):
        """One LRU sweep, with separate weighted sums for each row."""
        if count != 2 or (parallel and not striped):
            raise ValueError("Expected two decode rows and striped placement for parallel refill")
        self.decode_rows(loader, layer, weights, bias, rows, count, rows, striped, parallel, temporal)

    def decode_rows(self, loader, layer, weights, bias, rows, count, output, striped, parallel, temporal):
        quad = striped and count == 4 and temporal is not None
        if not quad and (count not in ((1, 2) if striped else (2, 4, 8)) or (count > 2 and temporal is not None)):
            raise ValueError("Invalid decode shape")
        gpu = self.projections
        routes = (Route * count)()
        # The local one-row verification tail can call routed() without a
        # corresponding decode_post(). Keep paired traces out of its accumulator.
        trace = getattr(loader, "temporal_trace", None)
        if trace is None:
            trace = getattr(loader, "continuation", None)
        if trace is not None:
            start = time.monotonic_ns()
            before = self.uploaded + (self.ep_peer.uploaded if striped else 0)
        peer = self.ep_peer if striped else None
        try:
            router = gpu.router_address(layer, weights)
            if count == 1:
                gpu.check(gpu.lib.ifn_small_cuda_solo_stripe(
                    gpu.work, peer.projections.work, layer, router, bias, rows, routes, peer.live[layer]))
            elif striped:
                flags = peer.pair_residency(layer)
                select = gpu.lib.ifn_small_cuda_quad_stripe if quad else gpu.lib.ifn_small_cuda_pair_stripe
                gpu.check(select(gpu.work, peer.projections.work, layer, router, bias, rows, routes, flags))
            elif count == 2:
                gpu.check(gpu.lib.ifn_small_cuda_pair_routes(gpu.work, layer, router, bias, rows, routes))
            else:
                select = gpu.lib.ifn_small_cuda_cohort_routes
                select.argtypes = [*gpu.lib.ifn_small_cuda_route_group.argtypes[:6], C.c_int]
                gpu.check(select(gpu.work, layer, router, bias, rows, routes, count))
            picks = [expert for route in routes for expert in route.ids]
            expected = getattr(loader, "resident_routes", None)
            if expected is not None and picks != expected[layer][1]:
                raise RuntimeError("Pair selections differ from resident replay")
            held = {(layer, expert) for expert in picks}
            order = None
            if striped:
                stripe = (self, peer) if gpu.gpu == 0 else (peer, self)
                targets = [stripe[expert & 1] for expert in picks]
            else:
                targets = [self] * len(picks)
            if trace is not None and striped:
                fill_start = time.monotonic_ns()
            # Shared RAM views must remain valid until both workers return.
            # A RAM miss can evict a view, so keep that case on the owner.
            if (parallel and striped and self.ep_pool and loader.expert_ram
                    and all(key in loader.expert_ram.entries for key in held)
                    and all(any(e & 1 == i and (layer, e) not in cache.entries for e in picks)
                            for i, cache in enumerate(stripe))):
                self.stage_stripes(loader, layer, stripe, picks, held=held)
                loader.parallel_refills += 1
            else:
                for target, expert in zip(targets, picks):
                    if target.access(loader, layer, expert, held=held) is not None:
                        raise RuntimeError("Small paired experts exceed device capacity")
            if striped:
                if trace is not None:
                    # Each uploader owns one device. The owner has joined
                    # both workers here. Never sum their overlapping calls.
                    loader.fill_ns.append([fill_start, time.monotonic_ns(),
                                           stripe[0].trace_calls, stripe[1].trace_calls])
                if self.finish_stripes is None:
                    gpu.check(gpu.lib.ifn_small_cuda_ep_join(gpu.work, peer.projections.work))
                loader.remote_picks += sum(t is peer for t in targets)
            elif sum(route.missing.bit_count() for route in routes) in (0, len(picks)):
                order = (C.c_int * len(picks))(*sorted(range(len(picks)), key=picks.__getitem__))
            if striped and self.finish_stripes is not None:
                post = (None, None, 0, None)
                if temporal is not None:
                    sequence, taps, position = temporal
                    post = (sequence.lib.ifn_small_cuda_mlp_post, sequence.sequence, position, taps)
                gpu.check(self.finish_stripes(gpu.work, peer.projections.work, layer, output, count, *post))
            elif temporal is None:
                gpu.check(gpu.lib.ifn_small_cuda_prompt_project(gpu.work, layer, order, output, count))
            else:
                sequence, taps, position = temporal
                gpu.check(gpu.lib.ifn_small_cuda_prompt_project_post(
                    gpu.work, layer, order, output, count, sequence.lib.ifn_small_cuda_mlp_post,
                    sequence.sequence, position, taps))
            loader.shared_picks += len(picks) - len(held)
            if trace is not None:
                uploaded = self.uploaded + (peer.uploaded if peer else 0) - before
                trace.append([layer, picks, uploaded, time.monotonic_ns() - start, 0])
                if striped:
                    # Both uploaders have joined. Keep actual fills grouped by
                    # route and device without relying on thread arrival order.
                    loader.decode_fills.append([c.trace_uploads for c in stripe])
                    for cache in stripe:
                        cache.trace_uploads = []
                        cache.trace_calls = []
            return routes
        except BaseException:
            try:
                gpu.check(gpu.lib.ifn_small_cuda_prompt_abort(gpu.work))
            finally:
                if peer is not None:
                    gpu.check(gpu.lib.ifn_small_cuda_prompt_abort(peer.projections.work))
            raise

    def prompt(self, loader, layer, weights, bias, rows, count, post=None, *, post_callback=None):
        gpu = self.projections
        start = time.monotonic_ns()
        routes = (Route * count)()
        select = (gpu.lib.ifn_small_cuda_prompt_overlap if self.prompt_overlap and self.ep_peer is None
                  else gpu.lib.ifn_small_cuda_prompt_routes)
        if getattr(loader, "device_rows", False):
            select = gpu.lib.ifn_small_cuda_prompt_device_routes
        select.argtypes = [C.c_void_p, C.c_int, C.c_void_p, C.c_void_p, C.c_void_p,
                           C.POINTER(Route), C.c_int]
        try:
            gpu.check(select(gpu.work, layer, gpu.router_address(layer, weights), bias, rows, routes, count))
            probes = getattr(loader, "route_probes", None)
            if probes:
                for index in range(count):
                    point = (layer, post[2] + index)
                    if point in probes:
                        source = C.string_at(rows + index * HIDDEN * 4, HIDDEN * 4)
                        record = dict(layer=layer, position=point[1], ids=list(routes[index].ids),
                                      coefficients=list(routes[index].coefficients),
                                      rank=reference_rank(source, weights, bias),
                                      inputs=struct.unpack(f"<{HIDDEN}f", source))
                        with probes.pop(point).open("x") as stream:
                            json.dump(record, stream, allow_nan=False)
            selected = time.monotonic_ns()
            staged = self.project_prompt(loader, layer, rows, routes, post, post_callback)
            self.prompt_project_ns += time.monotonic_ns() - staged
            self.prompt_stage_ns += staged - selected
            self.prompt_route_ns += selected - start
            self.prompt_windows += 1
        except BaseException:
            if self.prompt_overlap:
                try:
                    gpu.check(gpu.lib.ifn_small_cuda_prompt_abort(gpu.work))
                finally:
                    if self.ep_peer is not None:
                        gpu.check(gpu.lib.ifn_small_cuda_prompt_abort(self.ep_peer.projections.work))
            raise

    def bind_stripe(self, peer, pool=None):
        lib = self.projections.lib
        lib.ifn_small_cuda_ep_begin.argtypes = [C.c_void_p, C.c_void_p, C.POINTER(C.c_uint8)]
        lib.ifn_small_cuda_ep_join.argtypes = [C.c_void_p, C.c_void_p]
        self.finish_stripes = getattr(lib, "ifn_small_cuda_finish_stripes", None)
        if self.finish_stripes is not None:
            self.finish_stripes.argtypes = [C.c_void_p, C.c_void_p, C.c_int, C.c_void_p, C.c_int,
                                            C.c_void_p, C.c_void_p, C.c_int, C.c_void_p]
        self.ep_picks = getattr(lib, "ifn_small_cuda_ep_picks", None)
        if self.ep_picks is not None:
            self.ep_picks.argtypes = [C.c_void_p, C.c_int, C.c_int]
            self.ep_picks.restype = C.POINTER(C.c_int)
        if pool and self.prompt_scan and getattr(lib, "ifn_small_cuda_scan_overwrite", None):
            lib.ifn_small_cuda_scan_overwrite.argtypes = [
                C.c_void_p, C.c_void_p, C.c_size_t, C.POINTER(C.c_void_p), C.POINTER(C.c_size_t), C.c_size_t]
            lib.ifn_small_cuda_scan_drain.argtypes = [C.c_void_p]
            self.scan_dma = peer.scan_dma = True
            upload = getattr(lib, "ifn_small_cuda_scan_upload", None)
            if upload is not None:
                upload.argtypes = [C.c_void_p, C.c_size_t, C.POINTER(C.c_void_p), C.POINTER(C.c_size_t),
                                   C.c_size_t, C.POINTER(C.c_void_p)]
                self.scan_upload = peer.scan_upload = upload
        self.ep_pool = pool
        self.ep_peer = peer

    def enable_scan_staging(self):
        staged = getattr(self.projections.lib, "ifn_small_cuda_scan_staged", None)
        if self.scan_upload is None or staged is None:
            raise RuntimeError("Small scan staging requires CUDA scan DMA with fresh and staged slots")
        staged.argtypes = self.scan_upload.argtypes
        self.scan_staged = staged

    def stage_stripes(self, loader, layer, stripe, picks, stop=None, prepared=None, *, held=None):
        # Only a fully RAM-resident layer window enters here. No insertions,
        # unpins or eviction until both GPU uploaders have returned. Serialize
        # checkpoint view resolution and replay host recency in route order.
        from types import SimpleNamespace
        ram = loader.expert_ram
        lock = Lock()

        def resolve(index, expert, views):
            if prepared and expert in prepared:
                views[:] = prepared[expert]
                return
            with lock:
                if stop is not None and index != loader.layer_index:
                    loader.next_mx_expert(index, expert, views)
                else:
                    loader.expert(index, expert, views)

        snapshot = SimpleNamespace(expert=resolve, scan=held is None, expert_ram=SimpleNamespace(entries={}, pinned=ram.pinned))

        # A prompt worker must never borrow a decode ring. During decode
        # each stripe exclusively owns its device and the corresponding team.
        if held is not None:
            snapshot.decode_stage = getattr(loader, "decode_stage", None)

        def stage(device):
            cache = stripe[device]
            try:
                upload(device)
            finally:
                if held is None and cache.scan_dma is True:
                    gpu = cache.projections
                    gpu.check(gpu.lib.ifn_small_cuda_scan_drain(gpu.work))

        def upload(device):
            for expert in picks:
                if (expert & 1) == device:
                    # Return only after draining all previously submitted copies.
                    if stop is not None and stop.is_set():
                        break
                    cache = stripe[device]
                    result = (cache.access(snapshot, layer, expert, prompt=True) if held is None
                              else cache.access(snapshot, layer, expert, held=held))
                    if result is not None:
                        raise RuntimeError("Small prompt expert exceeds device budget")

        other = self.ep_pool.submit(stage, 1)
        try:
            stage(0)
        finally:
            other.result()
        if stop is not None:
            # The predictor only submits distinct misses. Scan eviction
            # protects this layer through both workers' final publication.
            picks = tuple(e for e in picks if (layer, e) in stripe[e & 1].entries)
        for expert in picks:
            ram.entries.move_to_end((layer, expert))
        return picks

    def project_prompt(self, loader, layer, rows, routes, post=None, post_callback=None):
        gpu = self.projections
        count = len(routes)
        # Preserve token/slot order for LRU. The stage lock covers all
        # touches and projection.
        stripe = (self, self)
        peer = self.ep_peer
        if peer is None or self.ep_picks is None:
            picks = []
            for route in routes:
                if list(route.ids) != sorted(set(route.ids)) or not 0 <= route.ids[0] <= route.ids[-1] < EXPERTS:
                    raise RuntimeError("Invalid Small prompt route")
                picks.extend(route.ids)
        if peer is not None:
            stripe = (self, peer) if gpu.gpu == 0 else (peer, self)
            flags = (C.c_uint8 * EXPERTS)(*((layer, i) in peer.entries for i in range(EXPERTS)))
            gpu.check(gpu.lib.ifn_small_cuda_ep_begin(gpu.work, peer.projections.work, flags))
        if peer is not None and self.ep_picks is not None:
            # Snapshot before cache updates. Both resident waves can execute
            # while Python prepares the original token-ordered LRU replay.
            ids = self.ep_picks(gpu.work, layer, count)
            if not ids:
                raise RuntimeError("Missing Small prompt selection")
            picks = ids[:count * TOP_K]
        # A protected scan uploads once per expert. Counter preserves first
        # use, so prefetch accounting and RAM checks can share its keys.
        # Keep the original sequence for the trace and last-touch replay.
        scan_counts = Counter(picks) if self.ep_pool and self.prompt_scan else None
        if getattr(loader, "prefetch", None):
            loader.prefetch.observe(layer, scan_counts if scan_counts is not None else picks)
        trace = getattr(loader, "prompt_trace", None)
        if trace is not None:
            trace.write(json.dumps([layer, picks], separators=(",", ":")) + "\n")
        # Hold the entire GPU sweep, but count demand on shorter intervals.
        # Later visits touch an already protected slot without uploading again.
        held = {(layer, expert) for expert in picks} if self.frequency else ()
        selected = picks
        if self.frequency:
            stride = (self.frequency_rows or count) * TOP_K
            selected = [expert for start in range(0, len(picks), stride)
                        for expert in dict.fromkeys(picks[start:start + stride])]
        ram = loader.expert_ram
        reads = (ram.window(loader, layer, selected) if getattr(ram, "reader", None)
                 else nullcontext())
        check = picks
        prepared = {}
        if scan_counts is not None and getattr(ram, "reader", None):
            # The reader is enabled only with full backing capacity. Resolve
            # first-use misses in route order before lending both stripes
            # their stable RAM views. Limited RAM keeps serial eviction.
            missing_ids = [i for i in scan_counts if (layer, i) not in ram.entries]
            if missing_ids:
                with reads:
                    for i in missing_ids:
                        prepared[i] = (View * 2)()
                        loader.expert(layer, i, prepared[i])
                if any((layer, i) not in ram.entries for i in missing_ids):
                    raise RuntimeError("Small scan lost a prepared RAM entry")
        if self.ep_pool and ram and all((layer, i) in ram.entries for i in (scan_counts or set(picks))):
            if scan_counts is not None:
                # The active layer cannot be evicted during a scan. Upload in
                # first-use order and replay only the last touch of each slot.
                # All intervening references are hits, even under pressure.
                check = scan_counts
                self.stage_stripes(loader, layer, stripe, check, prepared=prepared)
                for expert in reversed(dict.fromkeys(reversed(picks))):
                    cache = stripe[expert & 1]
                    cache.touch(ram, (layer, expert))
                    cache.hits += check[expert] - 1
                if self.scan_keep_rows:
                    demand = self.scan_demand(picks, check)
                    for cache in stripe:
                        cache.rank_scan(layer, demand, ram.pinned)
            else:
                self.stage_stripes(loader, layer, stripe, picks)
        else:
            with reads:
                for expert in selected:
                    cache = stripe[expert & 1]
                    if cache.access(loader, layer, expert, prompt=True, held=held) is not None:
                        raise RuntimeError("Small prompt expert exceeds device budget")
        self.hits += len(picks) - len(selected)
        if getattr(loader, "prompt_demand", None) is not None:
            loader.prompt_demand[layer].update(check)
        if any((layer, expert) not in stripe[expert & 1].entries for expert in check):
            raise RuntimeError("Small prompt working set evicted during staging")
        missing = sum(route.missing.bit_count() for route in routes) if self.prompt_overlap and peer is None else 0
        if peer is not None:
            gpu.check(gpu.lib.ifn_small_cuda_ep_join(gpu.work, peer.projections.work))
            order = None
        elif 0 < missing < len(picks):
            # Native selection already partitioned the two ranges.
            self.split_windows += 1
            self.early_picks += len(picks) - missing
            order = None
        else:
            order = (C.c_int * len(picks))(*sorted(range(len(picks)), key=picks.__getitem__))
        types = [C.c_void_p, C.c_int, C.POINTER(C.c_int), C.c_void_p, C.c_int]
        extra = ()
        project = gpu.lib.ifn_small_cuda_prompt_project
        if post is not None:
            sequence, taps, position = post
            project = (gpu.lib.ifn_small_cuda_prompt_device_post if getattr(loader, "device_rows", False)
                       else gpu.lib.ifn_small_cuda_prompt_project_post)
            types.extend([C.c_void_p, C.c_void_p, C.c_int, C.c_void_p])
            extra = (post_callback or sequence.lib.ifn_small_cuda_mlp_post, sequence.sequence, position, taps)
        project.argtypes = types
        tensors = getattr(loader, "expert_capture", None)
        if tensors is not None:
            tensors.write(struct.pack("<II", layer, count))
            tensors.write(C.string_at(rows, count * HIDDEN * 4))
            for route in routes:
                tensors.write(bytes(route.ids))
                tensors.write(bytes(route.coefficients))
        staged = time.monotonic_ns()
        gpu.check(project(gpu.work, layer, order, rows, count, *extra))
        if tensors is not None:
            result = (C.c_float * (count * HIDDEN))()
            read = gpu.lib.ifn_small_cuda_prompt_sum
            read.argtypes = [C.c_void_p, C.c_void_p, C.c_int]
            gpu.check(read(gpu.work, result, count))
            tensors.write(result)
        return staged

    def select(self, loader, layer, weights, bias, source, logits, ids, coefficients, output, grouped, post=None):
        route = Route()
        gpu = self.projections
        select = (gpu.lib.ifn_small_cuda_decode_overlap if self.decode_overlap
                  else gpu.lib.ifn_small_cuda_route_group)
        extra = ()
        project = gpu.lib.ifn_small_cuda_prompt_project if self.decode_overlap else None
        if post is not None:
            if not self.decode_overlap:
                raise ValueError("Decode post requires overlap")
            sequence, taps, position = post
            extra = (sequence.lib.ifn_small_cuda_mlp_post, sequence.sequence, position, taps)
            select = gpu.lib.ifn_small_cuda_decode_post
            project = gpu.lib.ifn_small_cuda_prompt_project_post
        try:
            gpu.check(select(gpu.work, layer, gpu.router_address(layer, weights), bias, source,
                             C.byref(route), logits, output, *extra))
            for i in range(TOP_K):
                ids[i], coefficients[i] = route.ids[i], route.coefficients[i]
            if self.decode_overlap and 0 < route.missing < (1 << TOP_K) - 1:
                self.route_misses += 1
                if not self.refill(loader, layer, route, source):
                    gpu.check(gpu.lib.ifn_small_cuda_prompt_abort(gpu.work))
                    return
                gpu.check(project(gpu.work, layer, None, output, 1, *extra))
                self.split_groups += 1
                grouped[0] = 1
                return
        except BaseException:
            if self.decode_overlap:
                gpu.check(gpu.lib.ifn_small_cuda_prompt_abort(gpu.work))
            raise
        if route.missing:
            self.route_misses += 1
            if self.lookahead:
                self.lookahead.begin(layer, route.ids)
                return
            if not self.refill_group or not self.refill(loader, layer, route):
                return
            # Reuse the qualified grid, including its device-side missing-slot
            # guard. The stage owner holds the cache until completion.
            retry = Route()
            gpu.check(gpu.lib.ifn_small_cuda_route_group(
                gpu.work, layer, gpu.router_address(layer, weights), bias, source,
                C.byref(retry), None, output))
            if retry.missing or bytes(retry.ids) != bytes(route.ids) or (
                    bytes(retry.coefficients) != bytes(route.coefficients)):
                raise RuntimeError("Small expert route changed after refill")
            self.refilled += 1
            grouped[0] = 1
        else:
            self.record_group(loader, [(layer, expert) for expert in route.ids])
            grouped[0] = 1

    def group(self, loader, layer, experts, weights, source, output, grouped):
        keys = [(layer, experts[i]) for i in range(8)]
        if any(key not in self.entries for key in keys):
            return
        descriptors = [self.descriptor(key) for key in keys]
        lib = self.projections.lib
        lib.ifn_small_cuda_expert_group.argtypes = [
            C.c_void_p, C.POINTER(ResidentWeights), C.c_void_p, C.c_void_p, C.c_void_p,
        ]
        self.projections.check(lib.ifn_small_cuda_expert_group(
            self.projections.work, (ResidentWeights * 8)(*descriptors), weights, source, output))
        self.record_group(loader, keys)
        grouped[0] = 1

    def record_group(self, loader, keys):
        self.group_hits += 1
        self.hits += len(keys)
        for key in keys:
            self.touch(loader.expert_ram, key)
            if self.frequency:
                self.frequency.touch(key, self.entries, False)

    def report(self):
        gpu = self.projections
        busy = gpu.lib.ifn_small_cuda_prompt_busy_refills(gpu.work) if self.prompt_overlap else 0
        tiles = prompt_tiles(gpu, self.prompt_reuse) if self.prompt_reuse > 1 else None
        query = getattr(gpu.lib, "ifn_small_cuda_maya_tc_picks", None)
        if query is not None:
            value = C.c_ulonglong()
            query.argtypes = [C.c_void_p, C.POINTER(C.c_ulonglong)]
            gpu.check(query(gpu.work, C.byref(value)))
            tiles["tc_picks"] = value.value
        return dict(split_groups=self.split_groups, prompt_windows=self.prompt_windows, prompt_route_ns=self.prompt_route_ns,
                    prompt_stage_ns=self.prompt_stage_ns, prompt_copy_ns=self.prompt_copy_ns,
                    prompt_load_ns=self.prompt_load_ns, prompt_evict_ns=self.prompt_evict_ns,
                    prompt_pinned_copy_ns=self.prompt_pinned_copy_ns, prompt_project_ns=self.prompt_project_ns,
                    prompt_tiles=tiles, split_windows=self.split_windows, early_picks=self.early_picks, busy_refills=busy,
                    gpu=self.projections.gpu, budget_bytes=self.budget, peak_bytes=self.peak,
                    protected_budget_bytes=self.segments.limit if self.segments else 0,
                    slot_window=self.slot_window, prefer_pinned=self.victims is not None,
                    pinned_victims=self.victims.choices if self.victims else 0,
                    hits=self.hits, misses=self.misses, evictions=self.evictions,
                    expert_upload_bytes=self.uploaded, pinned_upload_bytes=self.pinned_uploads,
                    mxfp8_upload_bytes=self.mx_uploads, mxfp8_pinned_upload_bytes=self.mx_pinned_uploads,
                    staged_upload_bytes=self.staged_bytes, lookahead_bytes=self.lookahead_bytes,
                    group_hits=self.group_hits,
                    route_misses=self.route_misses, refilled_groups=self.refilled, reused_slots=self.reused)


class CudaHandoff:
    def __init__(self, path, source_gpu, destination_gpu, cleanup, *, no_peer_access=False):
        self.lib = C.CDLL(str(path.resolve()))
        self.handle = C.c_void_p()
        self.calls = self.bytes = 0
        create = (self.lib.ifn_small_cuda_handoff_unmapped if no_peer_access
                  else self.lib.ifn_small_cuda_handoff_create)
        create.argtypes = [C.c_int, C.c_int, C.POINTER(C.c_void_p)]
        if not hasattr(self.lib, "ifn_small_cuda_handoff_probe"):
            raise ValueError("Rebuild Small CUDA attention with the peer integrity probe")
        self.lib.ifn_small_cuda_handoff_probe.argtypes = [
            C.c_void_p, C.c_int, C.c_void_p, C.c_void_p, C.c_size_t]
        self.lib.ifn_small_cuda_handoff_destroy.argtypes = [C.c_void_p]
        self.lib.ifn_small_cuda_handoff_copy.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, C.c_size_t]
        CudaProjections.check(create(source_gpu, destination_gpu, C.byref(self.handle)))
        cleanup.callback(self.close)

    def verify(self):
        # Keep sentinel traffic out of the model's transfer accounting.
        size = 5 * HIDDEN * 4
        output = C.create_string_buffer(size)
        pattern = hashlib.shake_256(b"Small peer integrity").digest(size)
        for reverse, expected in enumerate((pattern, pattern[::-1])):
            CudaProjections.check(self.lib.ifn_small_cuda_handoff_probe(
                self.handle, reverse, expected, output, len(expected)))
            if output.raw != expected:
                direction = "reverse" if reverse else "forward"
                raise RuntimeError(f"Small {direction} GPU peer copy corrupted data")

    def close(self):
        CudaProjections.check(self.lib.ifn_small_cuda_handoff_destroy(self.handle))

    @trace_stage(b"ifn_stage_handoff")
    @resident_timer("handoff")
    def copy(self, source, target, size):
        CudaProjections.check(self.lib.ifn_small_cuda_handoff_copy(self.handle, source, target, size))
        self.calls += 1
        self.bytes += size


class CudaAttention:
    def __init__(self, path, gpu, first=0, end=48, resident=False):
        self.lib = C.CDLL(str(path.resolve()))
        self.gpu = gpu
        self.first, self.end, self.resident = first, end, resident
        self.bank = None
        self.sequence = C.c_void_p()
        self.lib.ifn_small_cuda_sequence_create_range.argtypes = [C.c_int] * 5 + [C.POINTER(C.c_void_p)]
        self.lib.ifn_small_cuda_sequence_destroy.argtypes = [C.c_void_p]
        self.lib.ifn_small_cuda_attention_step.argtypes = [
            C.c_void_p, C.POINTER(C.c_void_p), C.POINTER(C.c_void_p), C.c_int, C.c_int, C.c_void_p,
        ]
        self.lib.ifn_small_cuda_conv_step.argtypes = [
            C.c_void_p, C.c_void_p, C.c_void_p, C.c_int, C.c_int, C.c_int, C.c_void_p,
        ]

    @staticmethod
    def check(code):
        if code:
            raise RuntimeError(f"CUDA attention failed: CUDA error {code}")

    @contextmanager
    def retain_dense(self, constants=False):
        if not self.resident or self.sequence or self.bank is not None:
            raise RuntimeError("Retain dense weights only on an idle resident stage")
        self.bind_bank = (self.lib.ifn_small_cuda_dense_bind_constants if constants
                          else self.lib.ifn_small_cuda_dense_bind)
        self.bind_bank.argtypes = [C.c_void_p, C.POINTER(C.c_void_p)]
        self.lib.ifn_small_cuda_dense_release.argtypes = [C.POINTER(C.c_void_p)]
        self.bank = C.c_void_p()
        try:
            yield
        finally:
            self.check(self.lib.ifn_small_cuda_dense_release(C.byref(self.bank)))
            self.bank = None

    @contextmanager
    def lane(self, capacity, attention_post=False):
        if self.sequence:
            raise RuntimeError("CUDA attention fixture supports one active sequence")
        self.check(self.lib.ifn_small_cuda_sequence_create_range(
            self.gpu, capacity, self.first, self.end, self.resident and self.bank is None, C.byref(self.sequence)))
        try:
            if self.bank is not None:
                self.check(self.bind_bank(self.sequence, C.byref(self.bank)))
            if attention_post:
                enable = self.lib.ifn_small_cuda_attention_post
                enable.argtypes = [C.c_void_p]
                self.check(enable(self.sequence))
            yield
        finally:
            sequence, self.sequence = self.sequence, C.c_void_p()
            self.check(self.lib.ifn_small_cuda_sequence_destroy(sequence))

    def attention(self, weights, inputs, layer, position, output):
        self.check(self.lib.ifn_small_cuda_attention_step(
            self.sequence, weights, inputs, layer, position, output))

    def attention_rows(self, weights, inputs, layer, position, output, count, *, device=False):
        rows = (self.lib.ifn_small_cuda_attention_device_rows if device
                else self.lib.ifn_small_cuda_attention_rows)
        rows.argtypes = self.lib.ifn_small_cuda_attention_step.argtypes + [C.c_int]
        self.check(rows(self.sequence, weights, inputs, layer, position, output, count))

    def attention_pair(self, peer, weights, inputs, layer, position, other, output):
        pair = self.lib.ifn_small_cuda_attention_pair
        pair.argtypes = [C.c_void_p, C.c_void_p, C.POINTER(C.c_void_p), C.POINTER(C.c_void_p),
                         C.c_int, C.c_int, C.c_int, C.c_void_p]
        self.check(pair(self.sequence, peer.sequence, weights, inputs, layer, position, other, output))

    def convolution(self, taps, source, layer, position, branch, output):
        self.check(self.lib.ifn_small_cuda_conv_step(
            self.sequence, taps, source, layer, position, branch, output))


class Shards:
    def __init__(self, directory):
        index = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]
        self.tensors = {}
        for name in PIN["shard_sizes"]:
            path = directory / name
            with path.open("rb") as source:
                header_size = struct.unpack("<Q", source.read(8))[0]
                if header_size > 16_000_000:
                    raise RuntimeError(f"Oversized shard header: {name}")
                header = json.loads(source.read(header_size))
            base = 8 + header_size
            size = path.stat().st_size
            for key, row in header.items():
                if key == "__metadata__":
                    continue
                start, end = row["data_offsets"]
                if not 0 <= start <= end <= size - base or key in self.tensors or index.get(key) != name:
                    raise RuntimeError(f"Invalid shard extent for {key}")
                self.tensors[key] = (path, base + start, end - start, row["dtype"], tuple(row["shape"]))
        if set(index) != self.tensors.keys():
            raise RuntimeError("Checkpoint index and shard headers differ")

    def extent(self, key, dtype, shape, index=None):
        path, offset, length, found_type, found_shape = self.tensors["model.llm." + key]
        if (found_type, found_shape, length) != (dtype, shape, math.prod(shape) * BYTES[dtype]):
            raise RuntimeError(f"Unexpected tensor layout: {key}")
        if index is not None:
            if not 0 <= index < shape[0]:
                raise RuntimeError(f"Tensor slice out of range: {key}")
            length //= shape[0]
            offset += index * length
        return path, offset, length

    def read(self, cache, key, dtype, shape, index=None):
        path, offset, length = self.extent(key, dtype, shape, index)
        return cache.address(path, offset), length


class Maps:
    def __init__(self, stack):
        self.stack = stack
        self.maps = {}

    def address(self, path, offset):
        if path not in self.maps:
            with path.open("rb") as source:
                mapped = self.stack.enter_context(mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_COPY))
            self.maps[path] = mapped
        return C.addressof(C.c_ubyte.from_buffer(self.maps[path], offset))


def expert_extents(shards, layer, expert):
    nvfp4 = layer < 40
    factor, block = (2, 16) if nvfp4 else (1, 32)
    banks = []
    for bank, columns in (("w13", HIDDEN), ("w2", 2304)):
        stem = f"layers.{layer}.mlp.experts.{bank}_weight"
        extents = [
            shards.extent(stem, "U8" if nvfp4 else "F8_E4M3",
                               (EXPERTS, HIDDEN, columns // factor), expert),
            shards.extent(stem + "_scale", "F8_E4M3" if nvfp4 else "U8",
                               (EXPERTS, HIDDEN, columns // block), expert),
        ]
        if nvfp4:
            extents.append(shards.extent(stem + "_amax", "F32", (EXPERTS,), expert))
        banks.append((columns, extents))
    return banks


def expert_capacity(shards, first, end):
    """All host payloads in the stage, including the per-expert amax scalars."""
    return EXPERTS * sum(length for layer in range(first, end)
                         for _, parts in expert_extents(shards, layer, 0)
                         for _, _, length in parts)


class ExpertRAM:
    """One loader-owned LRU. Views are borrowed until the next expert request."""

    def __init__(self, budget, pinned_budget=0, allocator=None, *, pin_after=0, pin_layers=(),
                 lazy_pages=False, mapped_pages=False):
        if not 0 <= pinned_budget <= budget or (pinned_budget and allocator is None):
            raise ValueError("Pinned storage requires an allocator and must fit the RAM tier")
        self.budget = budget
        if pin_after < 0 or (pin_after and (not pinned_budget or pin_after + pinned_budget > budget)):
            raise ValueError("Delayed pinning needs space for both pageable and pinned sources")
        self.pin_layers = frozenset(pin_layers)
        self.pin_after = pin_after
        if mapped_pages and lazy_pages:
            raise ValueError("Select one pageable backing")
        self.page_maps = {} if mapped_pages else None
        self.mapped_bytes = 0
        self.lazy_pages = lazy_pages
        self.allow_pin = True
        self.pinned_budget = pinned_budget
        self.allocator = allocator
        self.pinned = {}
        self.locked = self.peak_locked = self.allocations = 0
        self.entries = OrderedDict()
        self.current = None
        self.resident = self.peak_resident = self.hits = self.misses = self.evictions = 0
        self.read_bytes = self.read_ns = 0
        self.pageable_ns = self.pin_ns = self.wait_ns = 0
        self.step_seconds = []
        self.files = ExitStack()
        self.handles = {}
        self.initial_io = self.storage_bytes()
        self.reader = self.upcoming = None
        self.read_depth = 1
        self.pending = []
        self.io_lock = Lock()
        self.prefetched = 0
        if pinned_budget or mapped_pages:
            self.files.callback(self.release_sources)

    @staticmethod
    def storage_bytes():
        path = Path("/proc/self/io")
        if path.exists():
            return int(dict(line.split(":") for line in path.read_text().splitlines())["read_bytes"])
        return None

    def release_source(self, key):
        if key in self.pinned:
            address, size = self.pinned[key]
            self.allocator.free_source(address)
            del self.pinned[key]
            self.locked -= size

    def release_sources(self):
        # Runs after the last borrower has returned and all stage workers joined.
        self.current = None
        self.entries.clear()
        if self.page_maps is not None:
            # Drop the owner's references. Outstanding views on error
            # paths keep their mapping alive until their last release.
            self.page_maps.clear()
        self.resident = 0
        with ExitStack() as cleanup:
            for key in self.pinned:
                cleanup.callback(self.release_source, key)

    def read(self, path, offset, length, target=None):
        with self.io_lock:
            if path not in self.handles:
                self.handles[path] = self.files.enter_context(path.open("rb", buffering=0))
            fd = self.handles[path].fileno()
            mapped = self.page_maps is not None and target is None
            if mapped:
                if path not in self.page_maps:
                    # Private, as in Maps.address. ctypes needs an exportable
                    # buffer. No writable file descriptor or weight copy.
                    self.page_maps[path] = mmap.mmap(fd, 0, access=mmap.ACCESS_COPY)
                source = self.page_maps[path]
                if offset < 0 or length <= 0 or offset + length > len(source):
                    raise RuntimeError(f"Short mapped expert read: {path.name}")
                self.mapped_bytes += length
        if mapped:
            # Only advise this range. Residency and physical reads remain
            # OS decisions. Pinned targets still go through preadv below.
            start = offset - offset % mmap.PAGESIZE
            source.madvise(mmap.MADV_WILLNEED, start, offset + length - start)
            return memoryview(source)[offset:offset + length]
        data = target
        if data is None:
            start = time.perf_counter_ns()
            data = bytearray(length)
            with self.io_lock:
                self.pageable_ns += time.perf_counter_ns() - start
        remaining = memoryview(data)
        if remaining.nbytes != length or remaining.itemsize != 1:
            raise ValueError("Invalid expert read target")
        started = time.monotonic_ns()
        try:
            while remaining:
                count = os.preadv(fd, [remaining], offset)
                if not count:
                    raise RuntimeError(f"Short expert read: {path.name}")
                with self.io_lock:
                    self.read_bytes += count
                offset += count
                remaining = remaining[count:]
        finally:
            with self.io_lock:
                self.read_ns += time.monotonic_ns() - started
        return data

    def enable_reads(self, capacity, depth=1):
        if depth not in (1, 2, 4, 8):
            raise ValueError("Invalid Small prompt read depth")
        # A first encounter is predictable only when the RAM bank cannot evict.
        if self.budget >= capacity:
            from concurrent.futures import ThreadPoolExecutor
            self.read_depth = depth
            self.reader = self.files.enter_context(ThreadPoolExecutor(max_workers=depth))

    @contextmanager
    def window(self, loader, layer, picks):
        if self.upcoming is not None:
            raise RuntimeError("Nested Small read window")
        self.upcoming = ((loader, (layer, expert)) for expert in dict.fromkeys(picks)
                         if (layer, expert) not in self.entries)
        try:
            for _ in range(self.read_depth):
                self.schedule()
            yield
            if self.pending:
                raise RuntimeError("Incomplete Small read window")
        finally:
            self.upcoming = None
            if self.pending:
                # Join all writes before releasing any unpublished destination.
                # Preserve the original window failure if a later read also failed.
                from concurrent.futures import wait
                try:
                    wait([future for _, _, future in self.pending])
                finally:
                    if any(not f.done() for _, _, f in self.pending):
                        self.reader.shutdown(wait=True)
                    with ExitStack() as cleanup:
                        for key, _, _ in self.pending:
                            cleanup.callback(self.release_source, key)
                        self.pending.clear()

    def committed_bytes(self):
        return self.resident + sum(size for _, size, _ in self.pending)

    def schedule(self):
        item = next(self.upcoming, None)
        if item is None:
            return
        loader, key = item
        banks = loader.expert_extents(*key)
        size = sum(n for _, _, extents in banks for _, _, n in extents)
        if self.committed_bytes() + size > self.budget:
            raise RuntimeError("Small read exceeds host budget")
        try:
            targets = self.targets(key, banks, size)
            self.pending.append((key, size, self.reader.submit(self.read_banks, targets)))
        except BaseException:
            # Submission may have queued the read before raising.
            self.reader.shutdown(wait=True)
            self.release_source(key)
            raise

    @contextmanager
    def pageable_prompt(self):
        # Keep existing pinned sources. Only first-touch allocation changes.
        previous, self.allow_pin = self.allow_pin, False
        try:
            yield
        finally:
            self.allow_pin = previous

    def targets(self, key, banks, size):
        # Only the stage owner allocates pinned memory. The reader fills the
        # final cache buffers directly, including the pageable amax scalars.
        payload = sum(n for _, _, extents in banks for _, _, n in extents[:2])
        view = None
        if (self.allow_pin and (not self.pin_layers or key[0] in self.pin_layers)
                and self.committed_bytes() >= self.pin_after and size <= self.budget
                and payload <= self.pinned_budget - self.locked):
            start = time.perf_counter_ns()
            address = self.allocator.allocate_source(payload)
            self.pin_ns += time.perf_counter_ns() - start
            self.pinned[key] = (address, payload)
            self.locked += payload
            self.peak_locked = max(self.peak_locked, self.locked)
            self.allocations += 1
            view = memoryview((C.c_ubyte * payload).from_address(address)).cast("B")
        elif self.lazy_pages and payload:
            # One anonymous mapping per expert. The views own it through
            # eviction and preadv faults pages in as it fills them.
            start = time.perf_counter_ns()
            view = memoryview(mmap.mmap(-1, payload, access=mmap.ACCESS_COPY))
            with self.io_lock:
                self.pageable_ns += time.perf_counter_ns() - start
        result = []
        for _, _, extents in banks:
            row = []
            for i, extent in enumerate(extents):
                target = None
                if view is not None and i < 2:
                    target, view = view[:extent[2]], view[extent[2]:]
                row.append((*extent, target))
            result.append(row)
        return result

    def read_banks(self, targets):
        return [[self.read(*part) for part in row] for row in targets]

    def banks(self, key, banks):
        size = sum(n for _, _, extents in banks for _, _, n in extents)

        def load():
            if self.upcoming is not None:
                if not self.pending or self.pending[0][:2] != (key, size):
                    raise RuntimeError("Unexpected Small read order")
                start = time.perf_counter_ns()
                result = self.pending[0][2].result()
                self.wait_ns += time.perf_counter_ns() - start
                self.pending.pop(0)
                self.prefetched += size
                return result
            try:
                return self.read_banks(self.targets(key, banks, size))
            except BaseException:
                self.release_source(key)
                raise

        value = self.get(key, size, load)
        if self.upcoming is not None and len(self.pending) < self.read_depth:
            self.schedule()
        return value

    def get(self, key, size, load):
        self.current = None
        if key in self.entries:
            self.hits += 1
            self.entries.move_to_end(key)
            return self.entries[key][1]
        self.misses += 1
        if size <= self.budget:
            while self.resident + size > self.budget:
                victim, (removed, _) = self.entries.popitem(last=False)
                self.release_source(victim)
                self.resident -= removed
                self.evictions += 1
        value = load()
        if size <= self.budget:
            self.entries[key] = (size, value)
            self.resident += size
            self.peak_resident = max(self.peak_resident, self.resident)
        else:
            self.current = value
        return value

    def counters(self):
        """Quiescent snapshot. Reader time can overlap the stage owner's work."""
        # Include all worker threads. A fault is not a storage byte count.
        usage = resource.getrusage(resource.RUSAGE_SELF) if resource is not None else None
        return dict(hits=self.hits, misses=self.misses, evictions=self.evictions,
                    process_major_faults=usage.ru_majflt if usage is not None else None,
                    process_minor_faults=usage.ru_minflt if usage is not None else None,
                    **({"mapped_bytes": self.mapped_bytes} if self.page_maps is not None else {}),
                    pread_bytes=self.read_bytes, pread_ns=self.read_ns,
                    pageable_ns=self.pageable_ns, pin_ns=self.pin_ns, wait_ns=self.wait_ns,
                    process_storage_read_bytes=self.storage_bytes())

    def report(self):
        storage = self.storage_bytes()
        return dict(budget_bytes=self.budget, hits=self.hits, misses=self.misses,
                    evictions=self.evictions, peak_resident_payload_bytes=self.peak_resident,
                    prefetched_bytes=self.prefetched, pread_payload_bytes=self.read_bytes,
                    **({"mapped_payload_bytes": self.mapped_bytes} if self.page_maps is not None else {}),
                    pread_seconds=self.read_ns / 1e9, pageable_seconds=self.pageable_ns / 1e9,
                    pin_seconds=self.pin_ns / 1e9, wait_seconds=self.wait_ns / 1e9,
                    pinned_budget_bytes=self.pinned_budget, peak_pinned_bytes=self.peak_locked,
                    pinned_allocations=self.allocations, pin_after_bytes=self.pin_after,
                    native_step_seconds=self.step_seconds,
                    process_storage_read_bytes=(None if storage is None else storage - self.initial_io))


class PromptPrefetch:
    """One outstanding striped upload during this layer's attention.

    Only previous demand with stable RAM backing is eligible. The stage
    owner yields both caches until join, before routing can read either
    descriptor table. The executor must be distinct from the stripe pool.
    """
    MIN_ROWS = 8192

    def __init__(self, executor, caches, *, yield_to_route=False, next_mx=False, first_window=False):
        if first_window and (not yield_to_route or next_mx):
            raise ValueError("First-window staging requires same-layer router cutoff")
        self.first = {} if first_window else None
        if next_mx and not yield_to_route:
            raise ValueError("Cross-layer staging requires the router cutoff")
        self.next_mx = next_mx
        self.ahead = ()
        self.stop = Event() if yield_to_route else None
        self.executor = executor
        self.caches = caches
        self.history = {}
        self.layer = self.future = None
        self.uploads = ()
        self.reset(0)

    def require_idle(self):
        if self.layer is not None or self.ahead or self.future is not None:
            raise RuntimeError("Unfinished Small prefetch")

    def reset(self, prompt_rows):
        self.require_idle()
        self.previous = None
        # Short transitions showed high miss amplification. Do not
        # speculate or carry selection history across those requests.
        self.enabled = prompt_rows >= self.MIN_ROWS
        if not self.enabled:
            self.history.clear()
            if self.first is not None:
                self.first.clear()
        elif self.first is not None:
            # Seed the next request from each first window. A short tail
            # remains useful within this request but must not replace it.
            self.history = self.first.copy()
        self.stats = dict(upload_bytes=0, unused_bytes=0, uploads=0, unused=0, wait_ns=0)
        if self.stop is not None:
            self.stats["deferred"] = 0
        if self.next_mx:
            self.stats.update(early_uploads=0, early_bytes=0)

    def start(self, loader, layer):
        if self.layer == layer:  # Further attention tiles in the same window.
            return
        if self.layer is not None or layer != loader.layer_index:
            raise RuntimeError("Small prefetch crossed a layer boundary")
        self.layer = layer
        self.target = layer
        if self.next_mx:
            # Consecutive windows of this layer retain their experts.
            # Use that attention time for the next MXFP8 layer instead.
            if self.enabled and self.previous == layer and 39 <= layer < 47:
                self.target += 1
            if self.ahead and self.target != self.previous + 1:
                raise RuntimeError("Skipped prefetched Small layer")
        self.uploads = tuple(e for e in self.history.get(self.target, ())
                             if (self.target, e) in loader.expert_ram.entries
                             and (self.target, e) not in self.caches[e & 1].entries)
        if self.next_mx:
            protect = self.target != layer and (self.uploads or self.ahead)
            for cache in self.caches:
                cache.scan_pair = (layer, self.target) if protect else ()
        if self.uploads:
            if self.stop is not None:
                self.stop.clear()
            self.future = self.executor.submit(self.caches[0].stage_stripes,
                                               loader, self.target, self.caches, self.uploads, self.stop)

    def join(self):
        if self.future is not None:
            start = time.monotonic_ns()
            if self.stop is not None:
                self.stop.set()
            completed = self.future.result()
            if self.stop is not None:
                self.stats["deferred"] += len(self.uploads) - len(completed)
                self.uploads = completed
            self.stats["wait_ns"] += time.monotonic_ns() - start
            self.future = None

    def observe(self, layer, picks):
        if layer != self.layer or self.future is not None:
            raise RuntimeError("Unfenced Small prompt prefetch")
        if not self.enabled:
            self.layer = None
            return
        first_window = self.previous != layer
        self.previous = layer
        if self.target != layer:
            self.ahead += self.uploads
            self.stats["early_uploads"] += len(self.uploads)
            self.stats["early_bytes"] += sum(self.caches[e & 1].entries[self.target, e][1]
                                             for e in self.uploads)
            self.uploads = ()
        elif self.ahead:
            # Account only once, against actual demand at the destination.
            self.uploads = self.ahead + self.uploads
            self.ahead = ()
        selected = dict.fromkeys(picks)
        for e in self.uploads:
            cache = self.caches[e & 1]
            size = cache.entries[layer, e][1]
            # Count demand hits/misses separately from speculative traffic.
            cache.misses -= 1
            self.stats["uploads"] += 1
            self.stats["upload_bytes"] += size
            if e not in selected:
                self.stats["unused"] += 1
                self.stats["unused_bytes"] += size
        self.history[layer] = tuple(selected)
        if self.first is not None and first_window:
            self.first[layer] = self.history[layer]
        self.layer = None


class Loader:
    def __init__(self, shards, output, expert_ram=None):
        self.shards = shards
        self.output = output
        self.error = None
        self.expert_ram = expert_ram
        self.cuda_attention = []
        self.attention_post = False
        self.layer_files = ExitStack()
        self.layer_maps = Maps(self.layer_files)
        self.prefetch = None
        self.layer_views = {}
        self.routes = {}
        self.probe = None
        self.load_layer = LoadLayer(self.checked(self.layer))
        self.load_expert = LoadExpert(self.checked(self.expert))
        self.observe = Observe(self.checked(self.capture_layer))

    @contextmanager
    def lane(self, library, capacity, profile, cut):
        self.require_healthy()
        try:
            with self._lane(library, capacity, profile, cut) as lane:
                yield lane
        except BaseException as error:
            self.error = error
            raise

    @contextmanager
    def _lane(self, library, capacity, profile, cut):
        with ExitStack() as cleanup:
            for attention in self.cuda_attention:
                cleanup.enter_context(attention.lane(capacity, self.attention_post))
            if self.attention_post:
                create = library.ifn_small_text_create_post
                create.argtypes = [C.c_size_t, C.c_char_p, C.c_size_t]
                create.restype = C.c_void_p
                lane = create(capacity, profile, cut)
            else:
                lane = library.ifn_small_text_create(capacity, profile, cut, bool(self.cuda_attention))
            if not lane:
                raise RuntimeError("Could not allocate the native Small lane")
            cleanup.callback(library.ifn_small_text_destroy, lane)
            yield lane

    def require_healthy(self):
        if self.error is not None:
            raise RuntimeError("Small driver failed; discard the worker") from self.error

    def step(self, execute, *args):
        self.require_healthy()
        try:
            if self.expert_ram is not None:
                started = time.monotonic_ns()
            status = execute(*args)
            if self.expert_ram is not None:
                self.expert_ram.step_seconds.append((time.monotonic_ns() - started) / 1e9)
            if status and self.error is None:
                self.error = RuntimeError(f"Native Small execution failed: {status}")
            return status
        except BaseException as error:
            self.error = error
            raise

    def commit_target(self, seal, lane, end, keep):
        # Device cursors advance independently. A later failure is irreversible.
        self.require_healthy()
        try:
            for stage in self.cuda_attention:
                commit = stage.lib.ifn_small_cuda_sequence_commit
                commit.argtypes = [C.c_void_p, C.c_int, C.c_int]
                stage.check(commit(stage.sequence, end, keep))
            if seal(lane, end, keep):
                raise RuntimeError("Target commit failed")
        except BaseException as error:
            self.error = error
            raise

    def checked(self, function):
        def invoke(_ctx, *args):
            try:
                function(*args)
                return 0
            except Exception as error:
                self.error = error
                return ABORTED
        return invoke

    @trace_stage(b"ifn_stage_layer")
    @resident_timer("layer")
    def layer(self, layer, out):
        self.layer_index = layer
        # With direct mapped experts, release old expert pages after each
        # layer as before. The explicit RAM tier reads experts via preadv,
        # so only immutable layer metadata and dense weights need mappings.
        if self.expert_ram is None:
            self.layer_files.close()
            self.layer_maps = Maps(self.layer_files)
        elif layer in self.layer_views:
            views = self.layer_views[layer]
            C.memmove(out, views, C.sizeof(views))
            return
        base = f"layers.{layer}."
        dynamic = layer % 6 == 5
        tap = "static_w" if dynamic else "weight"
        tap_shape = (4, 1024) if dynamic else (1024, 1, 4)
        attention = [
            ("wq_du.weight", (6144, HIDDEN)), ("wk_dv.weight", (1024, HIDDEN)),
            ("wv_dv.weight", (1024, HIDDEN)), ("wr_du.weight", (768, HIDDEN)),
            ("gate_attn.weight", (6144, HIDDEN)), ("attn_sink_proj.weight", (48, HIDDEN)),
            ("wo_ud.weight", (HIDDEN, 6144)), ("q_l2_clip.scale", (48, 128)),
            ("rel_l2_clip.scale", (48, 16)), ("rel_logits_proj.proj", (16, 1024)),
            (f"k_sconv.{tap}", tap_shape), (f"v_sconv.{tap}", tap_shape),
            ("k_sconv.weight_proj", (32, HIDDEN)) if dynamic else None,
            ("v_sconv.weight_proj", (32, HIDDEN)) if dynamic else None,
        ]
        fields = [(base + "attn." + item[0], "BF16", item[1]) if item else None for item in attention]
        fields.append((f"attn_res.attn_queries.{layer - 1}", "F32",
                       (3, HIDDEN) if dynamic else (HIDDEN,)) if layer else None)
        norms = ("q_input_norm", "k_input_norm", "v_input_norm") if dynamic else ("attn_norm",)
        fields.extend((base + norm + ".weight", "BF16", (HIDDEN,)) for norm in norms)
        if not dynamic:
            fields.extend((None, None))
        fields.extend([
            (base + "attn_sconv.weight", "BF16", (HIDDEN, 1, 4)),
            (f"attn_res.mlp_queries.{layer}", "F32", (HIDDEN,)),
            (base + "mlp_norm.weight", "BF16", (HIDDEN,)),
            (base + "mlp_sconv.weight", "BF16", (HIDDEN, 1, 4)),
            (base + "mlp.gate.weight", "BF16", (EXPERTS, HIDDEN)),
            (base + "mlp.gate.bias", "F32", (EXPERTS,)),
        ])
        for i, field in enumerate(fields):
            out[i] = self.shards.read(self.layer_maps, *field)[0] if field else None

        if self.expert_ram is not None:
            self.layer_views[layer] = (C.c_void_p * len(fields))(*out[:len(fields)])

    def expert(self, layer, expert, out):
        if layer != self.layer_index:
            raise RuntimeError("Expert requested outside the current layer")
        banks = self.expert_extents(layer, expert)
        if self.expert_ram is None:
            self.expert_views(banks, out, None)
        else:
            buffers = self.expert_ram.banks((layer, expert), banks)
            self.expert_views(banks, out, buffers)

    def next_mx_expert(self, layer, expert, out):
        # No file mapping or checkpoint read on a speculative layer.
        key = (layer, expert)
        if (layer != self.layer_index + 1 or not 40 <= layer < 48 or
                self.expert_ram is None or key not in self.expert_ram.entries):
            raise RuntimeError("Next MX expert requires resident RAM")
        self.expert_views(self.expert_extents(layer, expert), out, self.expert_ram.entries[key][1])

    def expert_extents(self, layer, expert):
        banks = []
        for bank, (columns, extents) in zip(("w13", "w2"), expert_extents(self.shards, layer, expert)):
            denominator = 0.0
            if layer < 40:
                stem = f"layers.{layer}.mlp.experts.{bank}_weight"
                pointer, _ = self.shards.read(
                    self.layer_maps, stem + "_outer_scale_denominator", "F32", (1,))
                denominator = struct.unpack("<f", C.string_at(pointer, 4))[0]
            banks.append((columns, denominator, extents))
        return banks

    def expert_views(self, banks, out, buffers):
        for slot, (columns, denominator, extents) in enumerate(banks):
            if buffers is None:
                addresses = [self.layer_maps.address(path, offset) for path, offset, _ in extents]
            else:
                addresses = [C.addressof(C.c_ubyte.from_buffer(data)) for data in buffers[slot]]
            lengths = [extent[2] for extent in extents]
            nvfp4 = len(extents) == 3
            if not nvfp4:
                addresses.append(0)
                lengths.append(0)
            out[slot] = View(*addresses, *lengths, 1, HIDDEN, columns, denominator, nvfp4)

    def save(self, name, address, count):
        with (self.output / f"{self.probe}.{name}.f32").open("xb") as target:
            target.write(C.string_at(address, 4 * count))

    def capture_layer(self, hidden, router, ids, weights, layer):
        label = f"{layer:02d}"
        self.routes[self.probe][label] = list(ids[:TOP_K])
        for name, address, count in (("layer", hidden, HIDDEN), ("router", router, EXPERTS),
                                     ("weights", weights, TOP_K)):
            self.save(f"{name}-{label}", address, count)


def trace_cases(path):
    cases = json.loads(path.read_text())
    if not isinstance(cases, dict) or not cases:
        raise ValueError("Expected a mapping from case names to prompt and continuation IDs")
    for name, case in cases.items():
        if not isinstance(case, dict) or set(case) != {"prompt", "continuation"}:
            raise ValueError(f"{name}: expected prompt and continuation arrays")
        for tokens in case.values():
            if (not isinstance(tokens, list) or not tokens or
                    any(type(token) is not int or not 0 <= token < VOCAB for token in tokens)):
                raise ValueError(f"{name}: invalid token IDs")
        if sum(map(len, case.values())) > 1024:
            raise ValueError(f"{name}: more than 1024 positions")
    return cases


def record_routes(cases, library, loader, profile, cut):
    for case, phases in cases.items():
        capacity = sum(map(len, phases.values()))
        routes = []
        observer = Observe(loader.checked(
            lambda _hidden, _router, ids, _weights, layer: routes.append(
                {"layer": layer, "experts": list(ids[:TOP_K])})))
        position = 0
        with loader.lane(library, capacity, profile, cut) as lane:
            for phase, tokens in (
                ("prompt", phases["prompt"]), ("continuation", phases["continuation"])
            ):
                for token in tokens:
                    routes.clear()
                    with ExitStack() as stack:
                        maps = Maps(stack)
                        embed, _ = loader.shards.read(maps, "embed.weight", "BF16", (PADDED_VOCAB, HIDDEN), token)
                        norm, _ = loader.shards.read(maps, "embed_norm.weight", "BF16", (HIDDEN,))
                        text = TextWeights(embed, norm, None, None, None)
                        status = loader.step(library.ifn_small_text_step,
                            lane, C.byref(text), loader.load_layer, loader.load_expert, loader.projection_ops,
                            observer, None, None, None, None)
                    if status or len(routes) != 48:
                        if loader.error:
                            raise loader.error
                        raise RuntimeError(f"{case} position {position}: incomplete routing, status {status}")
                    print(json.dumps({"case": case, "phase": phase, "position": position,
                                      "token": token, "layers": routes}, separators=(",", ":")),
                          file=loader.trace, flush=True)
                    position += 1


@contextmanager
def token_step(args, library, loader, lane, *, taps=None, inspect=None, dense_rows=None, peer=None):
    if dense_rows is None:
        dense_rows = args.prefill_width > 1
    if taps is not None:
        attach = library.ifn_small_text_attach_taps
        attach.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t]
        if attach(lane, taps, len(taps)):
            raise RuntimeError("Cannot attach target history")
    library.ifn_small_text_greedy.argtypes = [C.POINTER(C.c_float)]
    library.ifn_small_text_greedy.restype = C.c_int
    logits = (C.c_float * VOCAB)()
    final = (C.c_float * HIDDEN)()
    with ExitStack() as stack:
        text = Maps(stack)
        shards = loader.shards
        norm, _ = shards.read(text, "embed_norm.weight", "BF16", (HIDDEN,))
        head, _ = shards.read(text, "unembed.weight", "BF16", (PADDED_VOCAB, HIDDEN))
        query, _ = shards.read(text, "attn_res.output_query", "F32", (HIDDEN,))
        final_norm, _ = shards.read(text, "norm.weight", "BF16", (HIDDEN,))

        quad = getattr(args, "suffix_quad", False)
        capacity = max(args.target_width, args.prefill_width, 4 if quad else 2 if peer else 1)
        if capacity > 1:
            scratch = (C.c_float * (2 * capacity * 9 * HIDDEN))()
            finals = (C.c_float * (capacity * HIDDEN))()
            # Copy the callback table per lane. Its loader retains every callback.
            ops = ProjectionOps.from_buffer_copy(loader.projection_ops)
            if not dense_rows:
                ops.attention_rows = DeviceRows()

        @resident_timer("embedding")
        def rows(inputs):
            weights = (TextWeights * len(inputs))()
            for i, token in enumerate(inputs):
                embed, _ = shards.read(text, "embed.weight", "BF16", (PADDED_VOCAB, HIDDEN), token)
                weights[i] = TextWeights(embed, norm, query, final_norm, head)
            return weights

        def step(token, predict):
            if isinstance(token, list):
                if not 1 <= len(token) <= args.prefill_width or capacity == 1:
                    raise ValueError("Invalid prefill chunk")
                call = library.ifn_small_text_prefill
                extra = ()
                if getattr(args, "prompt_moe", False) and len(token) > 1 and dense_rows:
                    call = (library.ifn_small_text_prefill_grouped_post if args.prompt_post
                            else library.ifn_small_text_prefill_grouped)
                    extra = (loader.prompt_moe,)
                if predict:
                    if not (args.prompt_last and args.prompt_post and extra):
                        raise ValueError("Invalid predicting prompt window")
                    call = library.ifn_small_text_prompt_post
                    extra += (logits,)
                if loader.step(call, lane, rows(token), loader.load_layer, loader.load_expert,
                               ops, len(token), scratch, C.sizeof(scratch), finals, *extra):
                    raise loader.error or RuntimeError("Small prefill failed")
            else:
                embed, _ = shards.read(text, "embed.weight", "BF16", (PADDED_VOCAB, HIDDEN), token)
                weights = TextWeights(embed, norm, query, final_norm, head)
                call = library.ifn_small_text_step
                common = (lane, C.byref(weights), loader.load_layer, loader.load_expert, loader.projection_ops)
                outputs = (final if predict or taps is not None else None, logits if predict else None)
                if getattr(args, "decode_post", False) and predict:
                    status = loader.step(library.ifn_small_text_step_post, *common, *outputs, loader.decode_post)
                else:
                    status = loader.step(call, *common, Observe(), None, None, *outputs)
                if status:
                    if loader.error:
                        raise loader.error
                    raise RuntimeError(f"Native Small generation failed: {status}")
            if not predict:
                return None
            if inspect is not None:
                inspect(logits)
            token_id = library.ifn_small_text_greedy(logits)
            if not 0 <= token_id < VOCAB:
                raise RuntimeError("Invalid Small logits")
            return token_id

        suffix = getattr(args, "suffix_target", None)
        if not suffix and peer is None and (taps is None or args.target_width == 1):
            yield step
            return

        width = 4 if quad else 2 if peer or suffix else args.target_width
        scores = ((C.c_float * VOCAB) * width)()
        device = loader.head_device
        heads = device.lib.ifn_small_cuda_head_rows
        heads.argtypes = device.lib.ifn_small_cuda_head.argtypes + [C.c_int]
        head_type = C.CFUNCTYPE(C.c_int, *heads.argtypes)

        @head_type
        @resident_timer("head")
        def project(_ctx, weights, rows, source, result, count):
            return heads(device.work, weights, rows, source, result, count)

        @resident_timer("greedy")
        def winners(count):
            ids = [library.ifn_small_text_greedy(scores[i]) for i in range(count)]
            if any(not 0 <= t < VOCAB for t in ids):
                raise RuntimeError("Invalid grouped logits")
            return ids

        if peer:
            other, other_loader, other_inspect, grouped = peer

            @resident_timer("attention")
            def attention(weights, inputs, layer, position, peer_position, output):
                stage = int(layer >= args.layer_cut)
                loader.cuda_attention[stage].attention_pair(
                    other_loader.cuda_attention[stage], weights, inputs, layer, position,
                    peer_position, output)

            paired = DevicePair(loader.checked(attention))
            run = library.ifn_small_text_pair_grouped if grouped else library.ifn_small_text_pair
            extra = (loader.pair_moe,) if grouped else ()
            run.argtypes = library.ifn_small_text_step.argtypes[:5] + [
                head_type, C.c_void_p, DevicePair, DeviceConv, C.c_void_p,
                C.c_size_t, C.c_void_p, C.c_void_p] + ([PromptMoE] if grouped else [])

            @trace_stage(b"ifn_pair_step")
            def decode_pair(left, right):
                if loader.step(run, lane, rows((left, right)), loader.load_layer, loader.load_expert,
                               loader.projection_ops, project, other, paired,
                               other_loader.projection_ops.convolution, scratch, C.sizeof(scratch),
                               finals, scores, *extra):
                    raise loader.error or other_loader.error or RuntimeError("Small decode pair failed")
                if inspect:
                    inspect(scores[0])
                if other_inspect:
                    other_inspect(scores[1])
                return winners(2)

            yield step, decode_pair
            return

        # Only the prefill window owns device frame rows. Verification
        # consumes host frames even when both temporal rows share a launch.
        target_ops = ops
        if args.continue_tc:
            def temporal(weights, inputs, layer, position, output, count):
                owner = int(layer >= args.layer_cut)
                loader.cuda_attention[owner].attention_rows(weights, inputs, layer, position,
                                                           output, count, device=False)

            target_ops = ProjectionOps.from_buffer_copy(ops)
            target_ops.attention_rows = DeviceRows(loader.checked(temporal))
        run = library.ifn_small_text_verify
        run.argtypes = library.ifn_small_text_step.argtypes[:5] + [
            head_type, C.c_size_t, C.c_void_p, C.c_size_t, C.c_void_p, C.c_void_p]
        grouped_run = None
        if suffix or getattr(args, "verify_grouped", False):
            grouped_run = library.ifn_small_text_verify_grouped
            grouped_run.argtypes = [*run.argtypes, PromptPost]
        seal = library.ifn_small_text_commit
        seal.argtypes = [C.c_void_p, C.c_size_t, C.c_size_t]

        def evaluate(inputs):
            if not 1 <= len(inputs) <= width:
                raise ValueError("Invalid target width")
            # A final single bonus row still takes the original path.
            joint = grouped_run is not None and (len(inputs) == 2 or (quad and len(inputs) == 4))
            extra = (loader.prompt_moe,) if joint else ()
            if loader.step(grouped_run if joint else run, lane, rows(inputs), loader.load_layer, loader.load_expert,
                           target_ops, project, len(inputs), scratch, C.sizeof(scratch),
                           finals, scores, *extra):
                raise loader.error or RuntimeError("Grouped target failed")
            return winners(len(inputs))

        def commit(end, keep, retained):
            loader.commit_target(seal, lane, end, keep)
            for i in range(retained):
                inspect(scores[i])

        yield step, evaluate, commit


def expert_traffic(start, end):
    """Difference cumulative stage counters at two quiescent boundaries."""
    fields = ("hits", "misses", "evictions", "expert_upload_bytes", "group_hits",
              "route_misses", "refilled_groups", "reused_slots", "pinned_upload_bytes", "staged_upload_bytes",
              "mxfp8_upload_bytes", "mxfp8_pinned_upload_bytes",
              "lookahead_bytes", "pinned_victims", "prompt_windows", "prompt_route_ns",
              "prompt_stage_ns", "prompt_copy_ns", "prompt_project_ns",
              "prompt_load_ns", "prompt_evict_ns", "prompt_pinned_copy_ns")
    result = []
    for before, after in zip(start, end, strict=True):
        delta = {key: after[key] - before[key] for key in fields}
        if before["gpu"] != after["gpu"] or min(delta.values()) < 0:
            raise ValueError("Inconsistent Small expert counter snapshots")
        result.append(dict(gpu=after["gpu"], **delta))
    return result


def ram_traffic(before, after):
    return {k: after[k] - v if v is not None and after[k] is not None else None
            for k, v in before.items()}


def prompt_swap_bytes(status=Path("/proc/self/status")):
    """Linux process snapshot, distinct from the loader's RAM tier counters."""
    if status.exists():
        for line in status.read_text().splitlines():
            if line.startswith("VmSwap:"):
                _, amount, unit = line.split()
                if unit != "kB" or not amount.isdecimal():
                    raise ValueError("Malformed VmSwap")
                return int(amount) * 1024
    return None


@contextmanager
def decode_staging(path, cpus):
    lib = C.CDLL(str(path.resolve()))
    ptr = C.c_void_p
    lib.ifn_stage_open.argtypes = [C.POINTER(ptr), C.POINTER(C.c_int)]
    lib.ifn_stage_upload.argtypes = [ptr, C.c_int, C.c_size_t, ptr, ptr, C.POINTER(ptr)]
    lib.ifn_stage_close.argtypes = [ptr]
    stage = ptr()
    if lib.ifn_stage_open(C.byref(stage), (C.c_int * 7)(*cpus)):
        raise RuntimeError("Cannot initialize decode staging workers or CUDA buffers")

    def upload(*args):
        error = lib.ifn_stage_upload(stage, *args)
        if error:
            raise RuntimeError(f"Decode staging failed with CUDA error {error}")

    try:
        yield upload
    finally:
        if lib.ifn_stage_close(stage):
            raise RuntimeError("Failed to release decode staging resources")


def paired_staging(stack, path, cpus):
    # The scalar helper can service either GPU, but is single-owner.
    # Allocate independent teams and charge both pairs of rings.
    teams = [stack.enter_context(decode_staging(path, cpus[i:i + 7])) for i in (0, 7)]

    def upload(device, *args):
        if device not in (0, 1):
            raise ValueError("Unexpected decode stage device")
        teams[device](device, *args)

    return upload


def start_stripe_trace(owner, caches):
    owner.decode_fills = []
    owner.fill_ns = []
    for cache in caches:
        cache.trace_uploads = []
        cache.trace_calls = []
    return dict(striped=True, decode_fills=owner.decode_fills, fill_ns=owner.fill_ns,
                pinned=list(owner.expert_ram.pinned), demand=owner.prompt_demand)


def end_stripe_trace(owner, caches):
    del owner.decode_fills, owner.fill_ns
    for cache in caches:
        cache.trace_uploads = None
        del cache.trace_calls


@contextmanager
def trace_mtp(loader, caches, path):
    """Trace only two-row target visits. The scalar tail uses the local path."""
    loader.temporal_trace = []
    try:
        extra = start_stripe_trace(loader, caches)
        try:
            initial = [list(c.entries) for c in caches]
            yield
            with path.open("x") as stream:
                json.dump(dict(initial=initial, routes=loader.temporal_trace, width=2, **extra), stream)
        finally:
            end_stripe_trace(loader, caches)
    finally:
        del loader.temporal_trace


def generate(args, library, loader, profile, caches, refill=None):
    from inkling2_small_verify import first_token
    from inkling2_small_tc_pair import rank_prompt

    energy = os.getenv("INKLEBERRY_SMALL_ENERGY") == "1"
    if energy:
        from inkling2_small_energy import board_delta, meter
    results = []
    capture = os.getenv("INKLEBERRY_SMALL_CAPTURE_MOE") == "1"
    if capture and not (args.prompt_post and args.logit_digest and args.generate == 1):
        raise ValueError("Expert capture requires prompt post and a single digested prediction")
    continuation_trace = os.getenv("INKLEBERRY_SMALL_TRACE_CONTINUATION") == "1"
    solo_stripe = getattr(args, "solo_stripe", False)
    if continuation_trace and solo_stripe and not args.tc_rank_prompt:
        raise ValueError("Solo stripe replay requires ranked prompt demand")
    if continuation_trace and not (args.continue_tc and args.decode_post and len(caches) == 2):
        raise ValueError("Continuation trace requires dual-device TC and decode post")
    decode_capture = os.getenv("INKLEBERRY_SMALL_CAPTURE_DECODE") == "1"
    if decode_capture and not (args.device_route and args.logit_digest and not args.decode_post
                               and args.generate > 1 and args.prompt_moe and args.cuda_attention):
        raise ValueError("Decode capture requires digested device routing with a separate CUDA convolution")
    trace_enabled = capture or decode_capture or os.getenv("INKLEBERRY_SMALL_TRACE_PROMPT") == "1"
    points = os.getenv("INKLEBERRY_SMALL_ROUTE_PROBE")
    if points and not (trace_enabled and args.prompt_post and args.long_prefill):
        raise ValueError("Route probes require traced long prompt postprocessing")
    save_logits = trace_enabled and args.long_prefill and args.logit_digest
    eos = json.loads((args.model / "config.json").read_text()).get("eos_token_id", [])
    if isinstance(eos, int):
        eos = [eos]
    for run in range(args.repeat):
        prompt = args.prompts[run % len(args.prompts)]
        if args.tc_rank_prompt:
            loader.prompt_demand = [Counter() for _ in range(48)]
        if loader.prefetch:
            loader.prefetch.reset(len(prompt))
        before = [cache.report() for cache in caches]
        ram = loader.expert_ram
        if ram:
            initial = ram.counters()
        digest = hashlib.sha256() if args.logit_digest else None

        prefilling = True

        def record(scores):
            digest.update(scores)
            if save_logits and prefilling:
                with (args.output / f"logits-{run}.f32").open("xb") as file:
                    file.write(scores)

        energy_context = meter(os.environ["CUDA_VISIBLE_DEVICES"]) if energy else nullcontext()
        with (energy_context as read_energy,
              loader.lane(library, len(prompt) + args.generate, profile, args.layer_cut) as lane,
              token_step(args, library, loader, lane, inspect=record if digest else None) as step):
            target = None
            if getattr(args, "suffix_target", None):
                from inkling2_small_suffix import SuffixTarget
                if trace_enabled or continuation_trace:
                    raise ValueError("Suffix qualification excludes tracing")
                target = SuffixTarget(args.suffix_target, library, loader.cuda_attention, prompt, args.generate,
                                      adaptive=args.suffix_adaptive, consensus=args.suffix_consensus, quad=args.suffix_quad,
                                      auto_width=args.suffix_auto_width, cost_width=args.suffix_cost_width)
                step, evaluate, commit = step
            # Diagnostic only. Trace I/O is inside TTFT, so never use these
            # runs as performance samples.
            trace = ((args.output / f"prompt-{run}.jsonl").open("x")
                     if trace_enabled else nullcontext())
            tensors = ((args.output / "experts.bin").open("xb") if capture and run == 0 else nullcontext())
            if points:
                loader.route_probes = {
                    (layer, position): args.output / f"router-{run}-{layer}-{position}.json"
                    for layer, position in (map(int, pair.split(":")) for pair in points.split(","))
                }
            if args.continue_tc:
                before_calls, before_bytes = loader.handoff.calls, loader.handoff.bytes
            if args.long_prefill:
                swap_before = prompt_swap_bytes()
            with trace as loader.prompt_trace, tensors as loader.expert_capture, mark(b"ifn_prompt"):
                if energy:
                    start_mj = read_energy()
                start = time.monotonic()
                if run and args.frequency_reset:
                    # Charge rebuilding the queues to TTFT. No device slot moves.
                    for cache in caches:
                        cache.frequency.reset(cache.entries)
                with ram.pageable_prompt() if getattr(args, "pin_decode", False) else nullcontext():
                    tokens = [first_token(step, prompt, args.prefill_width, args.prompt_last)]
                    if target:
                        commit(len(prompt), len(prompt), 0)
                    if loader.prefetch:
                        # Both descriptor tables must be back with the owner
                        # before exposing the decode rings or changing policy.
                        loader.prefetch.require_idle()
                ttft = time.monotonic() - start
                if energy:
                    ready_mj = read_energy()
                prefilling = False
                if args.long_prefill:
                    body = loader.head_start - start
                    if args.continue_tc:
                        if loader.handoff.calls != before_calls:
                            raise RuntimeError("Unexpected host frame handoff during TC prefill")
                        first_digest = digest.hexdigest()
                    swap_ready = prompt_swap_bytes()
            if points and loader.route_probes:
                raise ValueError("Route probe outside prompt")
            loader.prompt_trace = loader.expert_capture = None
            boundary = [cache.report() for cache in caches]
            if ram:
                ready = ram.counters()
            latencies = []
            if continuation_trace:
                # Local replay partitions by layer owner. Seed it with the
                # same ranking as the live first step, outside the timer.
                initial_keys = []
                for cache in caches:
                    keys = OrderedDict.fromkeys(cache.entries)
                    if args.tc_rank_prompt:
                        rank_prompt(keys, loader.prompt_demand)
                    initial_keys.append(list(keys))
                extra = dict(width=1, **start_stripe_trace(loader, caches)) if solo_stripe else {}
                loader.continuation = []
            records = ((args.output / f"decode-{run}.bin").open("xb") if decode_capture else nullcontext())
            decode_step = trace_stage(b"ifn_scalar_step")(step) if args.continue_tc else step
            phase = b"ifn_warm_decode" if run == 1 and os.getenv("PROFILE_WARM") == "1" else b"ifn_decode"
            if solo_stripe:
                loader.remote_picks = loader.shared_picks = loader.parallel_refills = 0
            with records as loader.decode_trace, mark(phase), ExitStack() as scoped:
                if refill is not None:
                    loader.decode_stage = refill
                    scoped.callback(delattr, loader, "decode_stage")
                if energy:
                    decode_mj = read_energy()
                while len(tokens) < args.generate:
                    if tokens[-1] in eos:
                        break
                    start = time.monotonic()
                    if not latencies and args.decode_local_lru:
                        for stage, cache in enumerate(caches):
                            if args.tc_rank_prompt:
                                rank_prompt(cache.entries, loader.prompt_demand)
                            if solo_stripe:
                                if args.tc_prompt_frequency:
                                    scoped.enter_context(cache.prompt_frequency(loader.prompt_demand, match_slots=True))
                                continue
                            cache.prefer_decode_layers(args.layer_cut)
                            if args.tc_protect_hits:
                                scoped.enter_context(cache.protect_decode_hits(95))
                            elif args.tc_prompt_frequency:
                                scoped.enter_context(cache.local_frequency(loader.prompt_demand, args.layer_cut, stage))
                    if target:
                        if target.cost:
                            initial_uploads = sum(c.uploaded for c in caches)
                        emitted = target.advance(tokens[-1], args.generate - len(tokens), eos,
                                                 decode_step, evaluate, commit)
                        tokens.extend(emitted)
                        if target.cost:
                            uploaded = sum(c.uploaded for c in caches) - initial_uploads
                            target.uploads.append(uploaded)
                            target.observed.append(time.monotonic() - start)
                            target.cost.observe(target.offered, 1 + len(target.events[-1][0]), emitted,
                                                target.observed[-1], uploaded)
                    else:
                        tokens.append(decode_step(tokens[-1], True))
                    latencies.append(time.monotonic() - start)
                if (args.tc_protect_hits or args.tc_prompt_frequency) and latencies:
                    # Include cache teardown in the final interval.
                    drain = time.monotonic()
                    scoped.close()
                    latencies[-1] += time.monotonic() - drain
                if energy:
                    end_mj = read_energy()
            loader.decode_trace = None
            frames = target.frames if target else len(latencies)
            if args.continue_tc and (loader.handoff.calls - before_calls != frames or
                                     loader.handoff.bytes - before_bytes != frames * 5 * HIDDEN * 4):
                raise RuntimeError("Unexpected scalar frame handoff count")
            after = [cache.report() for cache in caches]
            results.append(dict(tokens=tokens, prefill_seconds=ttft, decode_seconds=latencies,
                                expert_tiers=expert_traffic(before, after),
                                prefill_expert_tiers=expert_traffic(before, boundary),
                                decode_expert_tiers=expert_traffic(boundary, after)))
            if energy:
                results[-1]["prefill_board_mj"] = board_delta(start_mj, ready_mj)
                if latencies:
                    results[-1]["decode_board_mj"] = board_delta(decode_mj, end_mj)
            if args.maya_tc:
                counts = [end["prompt_tiles"]["tc_picks"] - start_report["prompt_tiles"]["tc_picks"]
                          for start_report, end in zip(before, boundary, strict=True)]
                if sum(counts) != (48 if args.mx_tc else 40) * len(prompt) * TOP_K:
                    raise RuntimeError("Incomplete Maya TC prefill dispatch")
                results[-1]["tc_picks"] = counts
            if loader.prefetch:
                results[-1]["prefetch"] = loader.prefetch.stats
            if continuation_trace:
                with (args.output / f"continuation-{run}.json").open("x") as stream:
                    json.dump(dict(initial=initial_keys, routes=loader.continuation, **extra), stream)
                if solo_stripe:
                    end_stripe_trace(loader, caches)
                loader.continuation = None
                results[-1]["continuation_trace"] = True
            if args.decode_peer:
                results[-1]["peer_cumulative"] = [[c.peer_groups, c.peer_rows] for c in caches]
            if solo_stripe:
                results[-1]["solo_remote"] = loader.remote_picks
                results[-1]["solo_parallel"] = loader.parallel_refills
            if decode_capture:
                results[-1]["decode_capture"] = True
            if trace_enabled:
                results[-1]["prompt_trace"] = True
            if args.long_prefill:
                results[-1]["prompt_body_seconds"] = body
                results[-1]["prompt_swap_bytes"] = [swap_before, swap_ready]
                if args.continue_tc:
                    results[-1]["prefill_logits_sha256"] = first_digest
                    results[-1]["decode_swap_bytes"] = [swap_ready, prompt_swap_bytes()]
            if ram:
                results[-1]["prefill_ram"] = ram_traffic(initial, ready)
                results[-1]["decode_ram"] = ram_traffic(ready, ram.counters())
            if digest:
                results[-1]["logits_sha256"] = digest.hexdigest()
            if target:
                if target.cost:
                    results[-1].update(cost_uploads=target.uploads, cost_seconds=target.observed)
                results[-1]["suffix_events"] = target.events
                results[-1]["step_seconds"] = results[-1].pop("decode_seconds")
            if loader.handoff:
                loader.handoff.verify()
            print(f"Generation {run + 1}: {len(tokens)} output tokens, {sum(latencies):.3f}s decode", flush=True)
    write_generation(args, library, loader, results)


def generate_interleaved(args, library, loaders, profile, caches, refill=None):
    """Two private histories, one owner for both cards and striped expert scratch."""
    from inkling2_small_verify import first_token
    from inkling2_small_tc_pair import alternate, rank_prompt

    eos = json.loads((args.model / "config.json").read_text()).get("eos_token_id", [])
    if isinstance(eos, int):
        eos = [eos]
    owner, child = loaders
    ram = owner.expert_ram
    if ram is not child.expert_ram:
        raise ValueError("Interleaved histories require a shared RAM tier")
    tracing = os.getenv("INKLEBERRY_SMALL_TRACE_CONTINUATION") == "1"
    if tracing and args.tc_interleave not in ("joint", "stripe"):
        raise ValueError("Interleaved continuation trace requires joint decode")
    energy = os.getenv("INKLEBERRY_SMALL_ENERGY") == "1"
    if energy:
        from inkling2_small_energy import board_delta, meter
    replay = os.getenv("INKLEBERRY_SMALL_RESIDENT_REPLAY")
    if replay:
        from inkling2_small_resident_pair import ResidentPair
        if tracing or energy or args.tc_interleave != "stripe" or not args.tc_protect_hits or refill is None:
            raise ValueError("Resident replay requires staged protected stripes without tracing or energy")
    handoff = owner.handoff
    runs = []
    for iteration in range(args.repeat):
        if (tracing or args.tc_rank_prompt) and args.tc_interleave == "stripe":
            owner.prompt_demand = child.prompt_demand = [Counter() for _ in range(48)]
        prompts = args.prompts[iteration*2:iteration*2+2] if args.prompt_turnover else args.prompts
        with ExitStack() as stack:
            lanes = [stack.enter_context(loader.lane(library, len(p) + args.generate, profile, args.layer_cut))
                     for loader, p in zip(loaders, prompts, strict=True)]
            for a, b in zip(owner.cuda_attention, child.cuda_attention, strict=True):
                share = a.lib.ifn_small_cuda_sequence_share_dense
                share.argtypes = [C.c_void_p, C.c_void_p]
                a.check(share(b.sequence, a.sequence))
            digests = [hashlib.sha256() for _ in lanes]
            owner.shared_picks = owner.remote_picks = owner.parallel_refills = 0
            peer = ((lanes[1], child, digests[1].update, args.tc_interleave in ("joint", "stripe"))
                    if args.tc_interleave != "scalar" else None)
            left = stack.enter_context(token_step(args, library, owner, lanes[0], inspect=digests[0].update,
                                                  peer=peer))
            right = stack.enter_context(token_step(args, library, child, lanes[1], inspect=digests[1].update))
            single, paired = left if peer else (left, None)
            steps = (single, right)
            calls, size = handoff.calls, handoff.bytes
            before = [c.report() for c in caches]
            swap = [prompt_swap_bytes()]
            records = []
            if ram:
                initial_ram = ram.counters()
            if energy:
                read_energy = stack.enter_context(meter(os.environ["CUDA_VISIBLE_DEVICES"]))
                start_mj = read_energy()
            start = time.monotonic()
            trace_pair = tracing and args.tc_interleave == "stripe"
            prompt_lanes = []
            for step, prompt, digest in zip(steps, prompts, digests, strict=True):
                if trace_pair:
                    resident = [list(c.entries) for c in caches]
                    previous = [d.copy() for d in owner.prompt_demand]
                    for cache in caches:
                        cache.trace_uploads = []
                owner.prefetch.reset(len(prompt))
                begin = time.monotonic()
                token = first_token(step, prompt, args.prefill_width, True)
                ready = time.monotonic()
                boundary = [c.report() for c in caches]
                picks = [v["prompt_tiles"]["tc_picks"] - u["prompt_tiles"]["tc_picks"]
                         for u, v in zip(before, boundary)]
                if min(picks) < 0 or sum(picks) != 48 * len(prompt) * TOP_K or handoff.calls != calls:
                    raise RuntimeError("Incomplete independent TC prompt")
                records.append(dict(tokens=[token], prefill_seconds=ready - begin, ttft=ready - start,
                                    prefill_logits_sha256=digest.hexdigest(), tc_picks=picks,
                                    prefill_expert_tiers=expert_traffic(before, boundary)))
                if trace_pair:
                    prompt_lanes.append(dict(resident=resident, uploads=[c.trace_uploads for c in caches],
                                             demand=[a - b for a, b in zip(owner.prompt_demand, previous, strict=True)]))
                    for cache in caches:
                        cache.trace_uploads = None
                before = boundary
            swap.append(prompt_swap_bytes())
            if tracing:
                initial = [list(c.entries) for c in caches]
                extra = {}
                if args.tc_interleave == "stripe":
                    extra = dict(prompt_lanes=prompt_lanes, **start_stripe_trace(owner, caches))
                owner.continuation = []
            if ram:
                ready_ram = ram.counters()
            if energy:
                ready_mj = read_energy()
            decode_start = time.monotonic()
            for cache in caches:
                if args.tc_rank_prompt:
                    rank_prompt(cache.entries, owner.prompt_demand)
                elif args.tc_interleave != "stripe":
                    cache.prefer_decode_layers(args.layer_cut)
            # Profile one warm decode, with both prompt stages outside the range.
            with ExitStack() as decode:
                if refill is not None:
                    for current in loaders:
                        current.decode_stage = refill
                        decode.callback(delattr, current, "decode_stage")
                if args.tc_protect_hits:
                    for cache in caches:
                        decode.enter_context(cache.protect_decode_hits(match_slots=args.tc_match_slots))
                elif args.tc_prompt_frequency:
                    for cache in caches:
                        decode.enter_context(cache.prompt_frequency(owner.prompt_demand, match_slots=args.tc_match_slots))
                if replay:
                    paired = ResidentPair(Path(replay) / f"continuation-{iteration}.json", args.generate - 1,
                                          owner, caches, refill, paired)
                with mark(b"ifn_decode") if iteration == 1 else nullcontext():
                    paired_steps = alternate(steps, records, args.generate, eos, start, paired)
            end = time.monotonic()
            if energy:
                end_mj = read_energy()
            if ram:
                final_ram = ram.counters()
            swap.append(prompt_swap_bytes())
            count = sum(len(r["tokens"]) - 1 for r in records)
            if handoff.calls - calls != count or handoff.bytes - size != count * 5 * HIDDEN * 4:
                raise RuntimeError("Unexpected interleaved handoff traffic")
            handoff.verify()
            for record, digest in zip(records, digests):
                record["logits_sha256"] = digest.hexdigest()
            after = [c.report() for c in caches]
            runs.append(dict(lanes=records, paired_steps=paired_steps, wall_seconds=end - start, decode_seconds=end - decode_start,
                             swap_bytes=swap, decode_expert_tiers=expert_traffic(before, after)))
            if replay:
                if paired_steps != args.generate - 1 or len(paired.samples) != paired_steps:
                    raise RuntimeError("Incomplete resident replay")
                runs[-1]["oracle_ns"] = paired.samples
                runs[-1]["resident_callbacks_ns"] = paired.breakdown
            if energy:
                runs[-1]["prefill_board_mj"] = board_delta(start_mj, ready_mj)
                if count:
                    runs[-1]["decode_board_mj"] = board_delta(ready_mj, end_mj)
            if ram:
                runs[-1]["prefill_ram"] = ram_traffic(initial_ram, ready_ram)
                runs[-1]["decode_ram"] = ram_traffic(ready_ram, final_ram)
            if args.tc_interleave in ("joint", "stripe"):
                tiles = {key: sum(v["prompt_tiles"][key] - u["prompt_tiles"][key]
                                  for u, v in zip(before, after)) for key in ("single", "pair", "tc_picks")}
                if (tiles["pair"] != owner.shared_picks or tiles["tc_picks"] or
                        tiles["single"] + 2 * tiles["pair"] != 2 * 48 * TOP_K * paired_steps):
                    raise RuntimeError("Unexpected joint expert dispatch")
                runs[-1]["shared_picks"] = owner.shared_picks
                runs[-1]["decode_tiles"] = tiles
                if args.tc_interleave == "stripe":
                    runs[-1]["remote_picks"] = owner.remote_picks
                    if args.tc_parallel_refill:
                        runs[-1]["parallel_refills"] = owner.parallel_refills
                if tracing:
                    if count != paired_steps * 2:
                        raise ValueError("Joint replay requires equal output lengths")
                    with (args.output / f"continuation-{iteration}.json").open("x") as stream:
                        json.dump(dict(initial=initial, routes=owner.continuation, width=2, **extra), stream)
                    owner.continuation = None
                    if trace_pair:
                        end_stripe_trace(owner, caches)
                    runs[-1]["continuation_trace"] = True
            if args.decode_peer:
                runs[-1]["peer_cumulative"] = [[c.peer_groups, c.peer_rows] for c in caches]
            print(f"Interleave {iteration + 1}: {count} transitions in {end - decode_start:.3f}s", flush=True)
    write_generation(args, library, owner, runs)


def numerical_settings(args, library, loader):
    numerical = {}
    if hasattr(library, "ifn_small_text_attention_tile"):
        numerical["attention_tile"] = library.ifn_small_text_attention_tile()
    if getattr(args, "frame_mode", 0):
        numerical["frame_mode"] = {1: "resident", 2: "checked", 3: "device_rows"}[args.frame_mode]
    if hasattr(library, "ifn_small_frame_shadow"):
        numerical["frame_shadow"] = True
    if getattr(args, "fixed_gemm", False):
        gemm_profile = "lt-128col-nosplit-v1"
        if getattr(args, "wide_lt", False):
            gemm_profile = "lt-128-1024col-cut512-nosplit-v1"
        numerical["expert_gemm"] = dict(profile=gemm_profile, algorithms=args.fixed_algorithms)
        if args.maya_tc == NATIVE_FP4:
            numerical["mx_gemm"] = numerical.pop("expert_gemm")
            plan = ("lt-e2m1x4-128-1024col-cut128-nosplit-v1" if args.native_version == 2
                    else "lt-e2m1x4-128col-nosplit-v1")
            numerical["expert_gemm"] = dict(profile=plan,
                                             tile_rows=library.ifn_small_text_prompt_rows() // 4)
    if getattr(args, "flash", False):
        numerical["attention_profile"] = "maya-flash-f16-f32kv-v1"
        if getattr(args, "flash_group", None):
            numerical["flash_group"] = args.flash_group
    if getattr(args, "dense_tc", False):
        numerical["dense_profile"] = ("bf16-rn-direct-f32-v1" if args.dense_parts == 1
                                          else f"bf16x3-k{args.dense_parts}-f32-v1")
    if getattr(args, "dense_chunk", None):
        numerical["dense_chunk"] = args.dense_chunk
    if args.mapped_pages:
        numerical["pageable_backing"] = "private-shard-willneed-v1"
    if args.prompt_prefetch:
        numerical["prompt_prefetch"] = ("next-mx-yield-v1" if args.prefetch_next_mx else
                                         "previous-window-yield-v1" if args.prefetch_yield
                                         else "previous-window-ram-v1")
        numerical["prefetch_min_rows"] = PromptPrefetch.MIN_ROWS
        if args.prefetch_first_window:
            numerical["prefetch_seed"] = "previous-first-window-v1"
    if args.prompt_scan:
        numerical["prompt_eviction"] = "previous-layer-mru-v1"
        if args.scan_recycle:
            numerical["scan_recycle"] = "reserve-only-v1"
        if args.scan_keep_rows:
            numerical["scan_keep_rows"] = args.scan_keep_rows
        if args.scan_format_bands:
            numerical["scan_format_bands"] = "eight-by-format-v1"
        if args.scan_rank_tail:
            numerical["scan_rank_tail"] = args.scan_rank_tail
        if args.scan_stage:
            numerical["scan_stage_mib"] = 128
        if args.scan_mx_percent:
            numerical["scan_mx_percent"] = args.scan_mx_percent
    if args.prompt_ep:
        numerical["expert_placement"] = "prompt-even-odd-" + args.prompt_ep
    if getattr(args, "ep_sum", False):
        numerical["expert_reduction"] = "stripe-f32-v1"
    if args.cuda_attention and hasattr(loader.cuda_attention[0].lib, "ifn_small_cuda_decode_tile_version"):
        version = loader.cuda_attention[0].lib.ifn_small_cuda_decode_tile_version()
        numerical["decode_attention"] = f"contiguous-query-tile-v{version}"
    if args.continue_tc:
        numerical["continuation"] = "scalar-layer-owner-v1"
        if args.decode_stage:
            pins = 12 if args.tc_interleave or args.solo_stripe or args.verify_striped else 6
            numerical["decode_stage"] = dict(cpus=args.stage_cpus, pinned_mib=pins,
                                             chunk_mib=1,
                                             sha256=hashlib.sha256(args.decode_stage.read_bytes()).hexdigest())
        if args.decode_peer:
            numerical["decode_peer"] = "mixed-remote-hits-v1"
        if args.decode_local_lru:
            numerical["decode_eviction"] = ("stripe-lru-v1" if args.tc_interleave == "stripe"
                                             else "remote-layers-first-v1")
    if args.tc_rank_prompt:
        numerical["decode_eviction"] = ("stripe-prompt-count-lru-v1" if args.tc_interleave
                                         else "local-prompt-count-lru-v1")
    if args.tc_prompt_frequency:
        numerical["decode_eviction"] = "stripe-prompt-sqrt-lfu7-v1"
    if args.tc_protect_hits:
        numerical["decode_eviction"] = ("stripe-prompt-count-slru90-v1" if args.tc_interleave
                                         else "local-prompt-count-slru95-v1")
    if getattr(args, "solo_stripe", False):
        numerical["continuation"] = "scalar-stripe-v1"
        numerical["decode_eviction"] = ("stripe-prompt-sqrt-lfu7-match32-v1" if args.tc_prompt_frequency
                                         else "stripe-lru-v1")
    elif args.tc_match_slots and args.tc_interleave is None:
        numerical["decode_eviction"] = "local-prompt-sqrt-lfu7-match32-v1"
    elif args.tc_match_slots:
        numerical["decode_eviction"] = ("stripe-prompt-sqrt-lfu7-match32-v1" if args.tc_prompt_frequency
                                         else "stripe-prompt-count-slru90-match32-v1")
    if args.maya_tc:
        numerical["prefill_profile"] = args.maya_tc
        if args.mx_tc:
            operand = "residual" if args.maya_tc == "maya-nvfp4-residual-f32-v1" else "f16"
            numerical["mx_profile"] = f"mxfp8-shift12-{operand}-f32-v1"
        numerical["expert_window_rows"] = library.ifn_small_text_prompt_rows()
    if args.tc_interleave:
        numerical["tc_interleave"] = args.tc_interleave
        if args.tc_parallel_refill:
            numerical["tc_parallel_refill"] = True
        if args.tc_interleave in ("dense", "joint", "stripe"):
            tile = getattr(loader.cuda_attention[0].lib, "ifn_small_cuda_pair_tile_version", None)
            numerical["tc_pair_attention"] = "legacy" if tile is None else f"private-query-v{tile()}"
    if args.prompt_rotation:
        numerical["prompt_rounds"] = args.repeat // len(args.prompts)
    return numerical


def write_generation(args, library, loader, results):
    from inkling2_small_verify import cache_settings

    numerical = numerical_settings(args, library, loader)
    name = "interleaved.json" if args.tc_interleave else "generation.json"
    if getattr(args, "suffix_target", None):
        name = "suffix.json"
        numerical["continuation"] = ("suffix2-16-cost-v1" if args.suffix_cost_width else
                                     "suffix2-16-width15of16-v1" if args.suffix_auto_width else
                                     "suffix2-16-quad-v1" if args.suffix_quad else
                                     "suffix2-16-consensus-v1" if args.suffix_consensus else
                                     "suffix4-14of16-v1" if args.suffix_adaptive else "suffix4-stripe-v1")
    if any("oracle_ns" in row for row in results):
        name = "resident-diagnostic.json"
        numerical["diagnostic"] = "future-picks-v1"
    (args.output / name).write_text(json.dumps(
        dict(PROVENANCE, **numerical, profile=args.profile, generate=args.generate, cache=cache_settings(args),
             prompt_ids=args.prompt_ids, alternate_prompt_ids=args.alternate_prompt_ids,
             prompts=args.prompts, prompt_turnover=args.prompt_turnover,
             layer_cut=args.layer_cut, prefill_width=args.prefill_width,
             resident_dense=args.resident_dense, resident_router=args.resident_router, device_route=args.device_route,
             device_head=args.device_head, refill_group=args.refill_group,
             expert_lookahead=args.expert_lookahead,
             reuse_slots=args.reuse_slots, expert_pinned_mib=args.expert_pinned_mib, runs=results),
        indent=2) + "\n")


def check_attention_tile(host, cuda, *, continuation=False):
    tile = getattr(cuda, "ifn_small_cuda_decode_tile_version", None)
    if tile is not None and (tile() not in (1, 2, 3) or not continuation):
        raise ValueError("Decode tile experiment requires TC continuation")
    rows = getattr(host, "ifn_small_text_attention_tile", lambda: None)()
    device = getattr(cuda, "ifn_small_cuda_attention_tile", lambda: None)()
    if rows != device or rows not in (None, 64, 128, 512):
        raise ValueError("Host and CUDA attention tiles differ")


def fixed_algorithms(device, enabled, wide=False):
    version = getattr(device.lib, "ifn_small_cuda_wide_lt_version", None)
    if (version is not None) != wide or (wide and (not enabled or version() != 1)):
        raise ValueError("Wide GEMM requires matching --wide-lt and CUDA build")
    get_id = getattr(device.lib, "ifn_small_cuda_fixed_algorithm", None)
    if (get_id is not None) != enabled:
        raise ValueError("Fixed GEMM requires matching --fixed-gemm and CUDA build")
    if enabled:
        ids = [get_id(device.work, i) for i in range(2)]
        if min(ids) < 0:
            raise ValueError("Invalid fixed GEMM algorithm")
        return ids


def check_flash_profile(library, enabled):
    version = getattr(library, "ifn_small_cuda_flash_version", None)
    group = getattr(library, "ifn_small_cuda_flash_group", None)
    if ((version is not None) != enabled or (enabled and version() != 1)
            or (group is not None and (not enabled or group() != 512))):
        raise ValueError("Flash attention profile and CUDA library differ")
    return 512 if group is not None else None


def check_dense_profile(library, enabled, expected=32):
    parts = getattr(library, "ifn_small_cuda_dense_parts", None)
    if (parts is not None) != enabled or (enabled and parts() != expected):
        raise ValueError("Dense tensor-core profile and attention library differ")
    chunk = getattr(library, "ifn_small_cuda_dense_chunk", None)
    if chunk is not None:
        if not enabled or expected != 1 or chunk() != 128 or library.ifn_small_cuda_attention_tile() != 512:
            raise ValueError("Unexpected Small direct dense chunk")
        return 128


def run(args):
    if sys.byteorder != "little":
        raise RuntimeError("The Small CPU fixture requires little endian")
    available = host_memory()
    if available < 24 * 2**30:
        raise RuntimeError("The Small CPU fixture requires 24 GiB available RAM")
    if args.expert_ram_mib and args.expert_ram_mib << 20 > available:
        raise RuntimeError("The expert RAM budget exceeds available host memory")
    with mark(b"ifn_checkpoint_index"):
        identity = checkpoint_identity(args.model)
        if json.loads(args.verified.read_text()) != dict(sha256=PIN["sha256"], files=identity):
            raise RuntimeError("Expected the pinned, unchanged checkpoint verification receipt")
        shards = Shards(args.model)
    library = C.CDLL(str(args.library.resolve()))
    args.frame_mode = (library.ifn_small_text_frame_mode()
                       if hasattr(library, "ifn_small_text_frame_mode") else 0)
    if (args.frame_mode or hasattr(library, "ifn_small_frame_shadow")) and not (
            args.long_prefill and args.cuda_gpu == 0 and args.second_gpu == 1
            and args.layer_cut == 24 and args.prompt_post and args.attention_post):
        raise ValueError("Frame experiment requires two-device 24/24 long prefill with both post callbacks")
    if args.frame_mode and (args.frame_mode not in (1, 2, 3) or
                            any(not 2 <= len(p) <= args.prefill_width for p in args.prompts)):
        raise ValueError("Resident frames require a single predicting window per prompt")
    if args.frame_mode == 3 and (not args.prompt_ep or os.getenv("INKLEBERRY_SMALL_ROUTE_PROBE")
                                 or os.getenv("INKLEBERRY_SMALL_CAPTURE_MOE") == "1"):
        raise ValueError("Device frame rows require striped prompt experts without host row capture")
    if args.continue_tc and args.frame_mode != 3:
        raise ValueError("TC continuation requires device frame rows")
    if args.prompt_prefetch and args.frame_mode != 3:
        raise ValueError("Prompt prefetch requires device rows")
    library.ifn_small_text_create.argtypes = [C.c_size_t, C.c_char_p, C.c_size_t, C.c_bool]
    library.ifn_small_text_create.restype = C.c_void_p
    library.ifn_small_text_destroy.argtypes = [C.c_void_p]
    library.ifn_small_text_step.argtypes = [C.c_void_p, C.POINTER(TextWeights), LoadLayer,
                                            LoadExpert, C.POINTER(ProjectionOps), Observe, C.c_void_p] + [C.c_void_p] * 3

    if args.decode_post:
        library.ifn_small_text_step_post.argtypes = [
            *library.ifn_small_text_step.argtypes[:5], C.c_void_p, C.c_void_p, DecodePost]
    if args.prefill_width > 1:
        library.ifn_small_text_prefill.argtypes = library.ifn_small_text_step.argtypes[:5] + [
            C.c_size_t, C.c_void_p, C.c_size_t, C.c_void_p]
    if args.prompt_post:
        library.ifn_small_text_prefill_grouped_post.argtypes = [
            *library.ifn_small_text_prefill.argtypes, PromptPost]
        if args.prompt_last:
            library.ifn_small_text_prompt_post.argtypes = [
                *library.ifn_small_text_prefill_grouped_post.argtypes, C.c_void_p]
    elif args.prompt_moe:
        library.ifn_small_text_prefill_grouped.argtypes = [
            *library.ifn_small_text_prefill.argtypes, PromptMoE]
    profile = args.profile.encode("ascii")
    cases = trace_cases(args.trace_cases) if args.trace_cases else None
    args.output.mkdir()
    with ExitStack() as cleanup:
        gpu_ids = [args.cuda_gpu] if args.second_gpu is None else [args.cuda_gpu, args.second_gpu]
        with mark(b"ifn_device_setup"):
            projections = [CudaProjections(args.cuda_projections, gpu, cleanup) for gpu in gpu_ids
                           if args.cuda_projections]
            args.fixed_algorithms = [fixed_algorithms(d, args.fixed_gemm, args.wide_lt) for d in projections]
            if args.fixed_gemm and len(set(map(tuple, args.fixed_algorithms))) != 1:
                raise ValueError("Different fixed GEMM algorithms across GPUs")
            for device in projections:
                version = getattr(device.lib, "ifn_small_cuda_ep_sum_version", None)
                if (version is not None) != args.ep_sum or (version is not None and version() != 1):
                    raise ValueError("Striped reduction requires matching --ep-sum and CUDA build")
                validate = getattr(device.lib, "ifn_small_cuda_mx_scales", None)
                if (validate is not None) != args.mx_tc:
                    raise ValueError("MXFP8 TC requires matching --mx-tc and CUDA build")
                if validate is not None:
                    validate.argtypes = [C.c_void_p, C.c_size_t]
                native_version = check_native_profile(device.lib, args.maya_tc)
                if native_version != getattr(args, "native_version", native_version):
                    raise ValueError("Different native plans across devices")
                args.native_version = native_version
                if hasattr(device.lib, "ifn_small_cuda_maya_tc_picks") != bool(args.maya_tc):
                    raise ValueError("Maya TC requires matching --maya-tc and CUDA build")
                if args.maya_tc:
                    if library.ifn_small_text_prompt_rows() != device.lib.ifn_small_cuda_maya_rows():
                        raise ValueError("Host and CUDA expert window sizes differ")
                    limbs = device.lib.ifn_small_cuda_maya_limbs()
                    if limbs != (2 if args.maya_tc == "maya-nvfp4-residual-f32-v1" else 1):
                        raise ValueError("Mismatched Maya TC precision")
            ranges = [(0, 48)] if len(gpu_ids) == 1 else [(0, args.layer_cut), (args.layer_cut, 48)]
            attention = [CudaAttention(args.cuda_attention, gpu, *owned, args.resident_dense)
                         for gpu, owned in zip(gpu_ids, ranges) if args.cuda_attention]
            for stage in attention:
                check_attention_tile(library, stage.lib, continuation=args.continue_tc)
                args.dense_chunk = check_dense_profile(stage.lib, args.dense_tc, args.dense_parts)
                args.flash_group = check_flash_profile(stage.lib, args.flash)
            if args.retain_dense:
                for stage in attention:
                    cleanup.enter_context(stage.retain_dense(args.resident_constants))
            budgets = [args.expert_vram_mib, (args.expert_vram_mib if args.second_vram_mib is None
                                             else args.second_vram_mib)]
            reserve = args.reserve_vram_mib << 20
            caches = [DeviceExperts(p, budget << 20, reserve, cleanup, args.device_route,
                                    args.refill_group, args.reuse_slots or args.compare_reuse, args.slot_window,
                                    args.prefer_pinned_victim, args.protected_percent, args.prompt_overlap,
                                    args.prompt_reuse, args.frequency_cache, args.frequency_prefill_only,
                                    args.decode_overlap, frequency_rows=args.frequency_rows,
                                    frequency_mru=args.frequency_mru)
                      for p, budget in zip(projections, budgets) if args.expert_vram_mib is not None]
        if args.prompt_ep:
            from concurrent.futures import ThreadPoolExecutor
            pool = cleanup.enter_context(ThreadPoolExecutor(max_workers=1)) if args.prompt_ep == "parallel" else None
            for cache, peer in zip(caches, reversed(caches)):
                cache.prompt_scan = args.prompt_scan
                cache.scan_recycle = args.scan_recycle
                # Temporal stripes retain hot experts even on pinned backing.
                cache.scan_keep_pinned = getattr(args, "verify_striped", False)
                cache.scan_keep_rows = 4 if cache.scan_keep_pinned else args.scan_keep_rows
                cache.scan_rank_tail = args.scan_rank_tail
                if args.scan_format_bands:
                    cache.scan_bands = ScanBands()
                cache.scan_mx_percent = args.scan_mx_percent
                cache.bind_stripe(peer, pool)
                if args.solo_stripe:
                    cache.enable_solo_stripe()
                if args.decode_peer:
                    cache.decode_peer = cache.projections.lib.ifn_small_cuda_decode_peer
                    cache.decode_peer.argtypes = [C.c_void_p, C.c_void_p, C.POINTER(Route),
                                                  C.c_void_p, C.c_uint]
                if args.scan_stage:
                    cache.enable_scan_staging()
                cleanup.callback(setattr, cache, "ep_peer", None)
        if args.pipeline:
            from inkling2_small_pipeline import benchmark
            benchmark(args, library, profile, shards, projections, attention, caches, bind, token_step)
            if checkpoint_identity(args.model) != identity:
                raise RuntimeError("Checkpoint changed during the pipeline run")
            return
        ram = None
        if args.expert_ram_mib is not None:
            # Two 32 MiB slots per GPU come out of the existing pin allowance.
            pin_mib = args.expert_pinned_mib - (128 if args.scan_stage else 0)
            ram = ExpertRAM(args.expert_ram_mib << 20, pin_mib << 20,
                            projections[0] if args.expert_pinned_mib else None,
                            pin_after=args.pin_after_mib << 20, pin_layers=args.pin_layers,
                            lazy_pages=args.lazy_pages, mapped_pages=args.mapped_pages)
            cleanup.callback(ram.files.close)
            if args.prompt_reads:
                ram.enable_reads(expert_capacity(shards, 0, 48), args.prompt_read_depth)
        if args.expert_lookahead:
            for cache in caches:
                cache.enable_lookahead(cleanup)
        handoff = None
        if args.second_gpu is not None:
            handoff = CudaHandoff(args.cuda_attention, *gpu_ids, cleanup, no_peer_access=args.no_peer_access)
            handoff.verify()
        capture(args, identity, shards, library, profile, cases, ram, projections, attention, caches, handoff)


def bind(args, shards, ram, cuda, attention, caches, handoff):
    loader = Loader(shards, args.output, ram)
    loader.handoff = handoff
    loader.cuda_attention = attention
    loader.device_rows = getattr(args, "frame_mode", 0) == 3
    loader.attention_post = args.attention_post
    loader.head_device = cuda[0 if args.head_on_first else -1] if args.device_head else None

    split_head = None
    if getattr(args, "split_head", False):
        split_head = cuda[0].lib.ifn_small_cuda_split_head
        split_head.argtypes = [C.c_void_p, *cuda[0].lib.ifn_small_cuda_head.argtypes]

    @trace_stage(b"ifn_stage_head")
    def head(weights, rows, source, result):
        if args.long_prefill:
            loader.head_start = time.monotonic()
        if split_head is not None:
            return cuda[0].check(split_head(cuda[0].work, cuda[1].work, weights, rows, source, result))
        return loader.head_device.head(weights, rows, source, result)

    def owner(layer):
        return int(args.second_gpu is not None and layer >= args.layer_cut)

    def linear(weights, rows, source, cols, result):
        device = cuda[owner(loader.layer_index)]
        if args.resident_router:
            device.resident_router(loader.layer_index, weights, rows, source, cols, result)
        else:
            device.linear(weights, rows, source, cols, result)

    @trace_stage(b"ifn_stage_device_attention")
    def device_attention(weights, inputs, layer, position, output):
        attention[owner(layer)].attention(weights, inputs, layer, position, output)

    @trace_stage(b"ifn_stage_attention")
    def device_rows(weights, inputs, layer, position, output, count):
        if loader.prefetch:
            loader.prefetch.start(loader, layer)
        attention[owner(layer)].attention_rows(weights, inputs, layer, position, output, count,
                                                device=loader.device_rows)

    @trace_stage(b"ifn_stage_device_convolution")
    @resident_timer("convolution")
    def device_convolution(taps, source, layer, position, branch, output):
        # The ordered sum is complete here for both grouped and scalar fallback.
        trace = getattr(loader, "decode_trace", None)
        if trace is not None and branch == 1:
            trace.write(C.string_at(source, HIDDEN * 4))
        attention[owner(layer)].convolution(taps, source, layer, position, branch, output)

    @trace_stage(b"ifn_stage_routed")
    def routed(layer, expert, source, output):
        cache = caches[owner(layer)]
        trace = getattr(loader, "continuation", None)
        if trace is not None:
            before = cache.uploaded
            start = time.monotonic_ns()
        cache.project(loader, layer, expert, source, output)
        if trace is not None:
            # An ungrouped route continues in eight scalar callbacks.
            trace[-1][3] += time.monotonic_ns() - start
            trace[-1][2] += cache.uploaded - before
            trace[-1][4] += 1

    def resident_group(layer, experts, weights, source, output, grouped):
        caches[owner(layer)].group(loader, layer, experts, weights, source, output, grouped)

    def device_route(layer, weights, bias, source, logits, ids, coefficients, output, grouped):
        caches[owner(layer)].select(loader, layer, weights, bias, source, logits, ids,
                                    coefficients, output, grouped)
        trace = getattr(loader, "decode_trace", None)
        if trace is not None:
            trace.write(struct.pack("<I8i8f", layer, *ids[:TOP_K], *coefficients[:TOP_K]))
            trace.write(C.string_at(source, HIDDEN * 4))

    @trace_stage(b"ifn_stage_decode_post")
    def decode_post(layer, weights, bias, source, ids, coefficients, output, grouped, taps, position):
        stage = owner(layer)
        if caches[stage].live is not None:
            route = caches[stage].decode_rows(loader, layer, weights, bias, source, 1, output,
                                              True, True, (attention[stage], taps, position))[0]
            for i in range(TOP_K):
                ids[i], coefficients[i] = route.ids[i], route.coefficients[i]
            grouped[0] = 1
            return
        trace = getattr(loader, "continuation", None)
        if trace is not None:
            before = caches[stage].uploaded
            start = time.monotonic_ns()
        caches[stage].select(loader, layer, weights, bias, source, None, ids, coefficients, output,
                             grouped, (attention[stage], taps, position))
        if trace is not None:
            elapsed = time.monotonic_ns() - start
            trace.append([layer, ids[:TOP_K], caches[stage].uploaded - before, elapsed, 0])

    if getattr(args, "decode_post", False):
        extra = [C.c_void_p, C.c_void_p, C.c_int, C.c_void_p]
        for cache in caches:
            lib = cache.projections.lib
            lib.ifn_small_cuda_decode_post.argtypes = [*lib.ifn_small_cuda_decode_overlap.argtypes, *extra]
            lib.ifn_small_cuda_prompt_project_post.argtypes = [*lib.ifn_small_cuda_prompt_project.argtypes, *extra]
        loader.decode_post = DecodePost(loader.checked(decode_post))

    def prompt_moe(layer, weights, bias, rows, count):
        caches[owner(layer)].prompt(loader, layer, weights, bias, rows, count)

    @trace_stage(b"ifn_stage_experts")
    def prompt_post(layer, weights, bias, rows, count, taps, position):
        if loader.prefetch:
            loader.prefetch.join()
        stage = owner(layer)
        if native_group and position and (not suffix or hasattr(loader, "decode_stage")):
            if count == 4 and args.suffix_quad:
                caches[stage].decode_rows(loader, layer, weights, bias, rows, count, rows,
                                          True, True, (attention[stage], taps, position))
                return
            # One request, two temporal rows. Keep decode expert arithmetic
            # and advance one convolution history in position order.
            caches[stage].pair(loader, layer, weights, bias, rows, count,
                               striped=striped_verify, parallel=striped_verify,
                               temporal=(attention[stage], taps, position))
        else:
            caches[stage].prompt(loader, layer, weights, bias, rows, count, (attention[stage], taps, position))

    suffix = getattr(args, "suffix_target", None)
    native_group = (suffix or getattr(args, "verify_grouped", False)) and args.continue_tc
    striped_verify = native_group and (suffix or getattr(args, "verify_striped", False))
    if native_group:
        loader.shared_picks = 0
    if native_group or getattr(args, "tc_interleave", None) in ("joint", "stripe"):
        for cache in caches:
            lib = cache.projections.lib
            lib.ifn_small_cuda_pair_routes.argtypes = lib.ifn_small_cuda_route_group.argtypes[:6]
            if striped_verify or args.tc_interleave == "stripe":
                lib.ifn_small_cuda_pair_stripe.argtypes = [C.c_void_p, *lib.ifn_small_cuda_pair_routes.argtypes,
                                                           C.POINTER(C.c_uint8)]
                if suffix and args.suffix_quad:
                    lib.ifn_small_cuda_quad_stripe.argtypes = lib.ifn_small_cuda_pair_stripe.argtypes

        def pair_moe(layer, weights, bias, rows, count):
            spans = getattr(loader, "resident_spans", None)
            if spans is not None:
                begin = time.monotonic_ns()
            caches[owner(layer)].pair(loader, layer, weights, bias, rows, count,
                                      striped=args.tc_interleave == "stripe", parallel=args.tc_parallel_refill)
            if spans is not None:
                spans.append(time.monotonic_ns() - begin)

        loader.pair_moe = PromptMoE(loader.checked(pair_moe))
    elif getattr(args, "joint_decode", False):
        loader.pair_moe = PromptMoE(loader.checked(prompt_moe))
    if args.prompt_post:
        loader.prompt_moe = PromptPost(loader.checked(prompt_post))
    elif args.prompt_moe:
        loader.prompt_moe = PromptMoE(loader.checked(prompt_moe))
    loader.projection_ops = (ProjectionOps(
        ProjectExpert(loader.checked(cuda[0].project)) if cuda else ProjectExpert(),
        ProjectLinear(loader.checked(linear)) if cuda else ProjectLinear(),
        DeviceAttention(loader.checked(device_attention)) if attention else DeviceAttention(),
        DeviceConv(loader.checked(device_convolution)) if attention else DeviceConv(),
        RoutedExpert(loader.checked(routed)) if caches else RoutedExpert(),
        DeviceHead(loader.checked(head if args.long_prefill else loader.head_device.head)) if args.device_head else DeviceHead(),
        DeviceHandoff(loader.checked(handoff.copy)) if handoff else DeviceHandoff(),
        ResidentGroup(loader.checked(resident_group)) if args.resident_group else ResidentGroup(),
        DeviceRoute(loader.checked(device_route)) if args.device_route else DeviceRoute(),
        DeviceRows(loader.checked(device_rows)) if attention else DeviceRows(),
    ) if cuda or attention else None)
    return loader


def capture(args, identity, shards, library, profile, cases, ram, cuda, attention, caches, handoff):
    loader = bind(args, shards, ram, cuda, attention, caches, handoff)
    producer = ("inkleberry-small-cuda-split-fixture" if handoff else
                "inkleberry-small-cuda-attention-fixture" if attention else
                "inkleberry-small-cuda-projections-fixture" if cuda else "inkleberry-small-cpu-fixture")

    def report_tiers():
        if caches or handoff:
            transfer = dict(calls=handoff.calls, peer_bytes=handoff.bytes) if handoff else None
            if args.frame_mode:
                if not args.continue_tc and handoff.calls:
                    raise RuntimeError("Unexpected host frame handoff")
                rows = library.ifn_small_text_prompt_rows()
                requests = args.repeat * (2 if args.tc_interleave else 1)
                lengths = [len(args.prompts[i % len(args.prompts)]) for i in range(requests)]
                transfer = dict(transport="native-frames", callback_calls=0,
                                planned_peer_bytes=5 * HIDDEN * 4 * sum(lengths),
                                planned_calls=sum((n + rows - 1) // rows for n in lengths))
                if args.continue_tc:
                    transfer.update(callback_calls=handoff.calls, callback_bytes=handoff.bytes)
            (args.output / "device-tiers.json").write_text(json.dumps(
                dict(experts=[cache.report() for cache in caches],
                     ram=ram.report() if ram else None,
                     handoff=transfer),
                indent=2) + "\n")

    if args.generate:
        try:
            if args.verify_mtp:
                from inkling2_small_verify import qualify
                settings = numerical_settings(args, library, loader) if args.continue_tc else None
                with ExitStack() as session:
                    # Placement belongs to the verifier, not its independent greedy reference.
                    stage = None
                    if args.decode_stage:
                        stage = settings.pop("decode_stage")
                        loader.decode_stage = paired_staging(session, args.decode_stage, args.stage_cpus)
                        session.callback(delattr, loader, "decode_stage")
                    qualify(args, library, loader, profile, token_step, caches, native=settings,
                            stage=stage, trace=trace_mtp if args.trace_mtp else None)
            else:
                with ExitStack() as session:
                    if args.tc_interleave:
                        states = [CudaAttention(args.cuda_attention, a.gpu, a.first, a.end)
                                  for a in attention]
                        child = bind(args, shards, ram, cuda, states, caches, handoff)
                        session.callback(child.layer_files.close)
                    refill = None
                    if args.decode_stage:
                        if args.solo_stripe or args.tc_interleave:
                            refill = paired_staging(session, args.decode_stage, args.stage_cpus)
                        else:
                            refill = session.enter_context(decode_staging(args.decode_stage, args.stage_cpus))
                    if args.prompt_prefetch:
                        from concurrent.futures import ThreadPoolExecutor
                        if not ram.reader:
                            raise ValueError("Prompt prefetch requires non-evicting RAM")
                        # Prompt workers never borrow the decode rings. Drain
                        # them on error before closing the mapped weights.
                        executor = session.enter_context(ThreadPoolExecutor(max_workers=1))
                        loader.prefetch = PromptPrefetch(executor, caches, yield_to_route=args.prefetch_yield,
                                                         next_mx=args.prefetch_next_mx,
                                                         first_window=args.prefetch_first_window)
                    if args.tc_interleave:
                        child.prefetch = loader.prefetch
                        generate_interleaved(args, library, (loader, child), profile, caches, refill)
                    else:
                        generate(args, library, loader, profile, caches, refill)
        finally:
            loader.layer_files.close()
        if checkpoint_identity(args.model) != identity:
            raise RuntimeError("Checkpoint changed during the native run")
        report_tiers()
        return
    if cases is not None:
        try:
            with (args.output / "routes.partial.jsonl").open("x") as trace:
                loader.trace = trace
                record_routes(cases, library, loader, profile, args.layer_cut)
        finally:
            loader.layer_files.close()
        if checkpoint_identity(args.model) != identity:
            raise RuntimeError("Checkpoint changed during the native run")
        (args.output / "manifest.json").write_text(json.dumps(
            dict(PROVENANCE, producer=producer,
                 mode="teacher-forced-routing", profile=args.profile, layer_cut=args.layer_cut, cases=cases), indent=2) + "\n")
        if ram is not None:
            (args.output / "expert-cache.json").write_text(json.dumps(ram.report(), indent=2) + "\n")
        report_tiers()
        (args.output / "routes.partial.jsonl").rename(args.output / "routes.jsonl")
        return
    try:
        for case in PIN["cases"]:
            with loader.lane(library, 4, profile, args.layer_cut) as lane:
                for phase, tokens in probe_steps(case):
                    probe = f'{case["name"]}.{phase}'
                    for i, token in enumerate(tokens):
                        capture = i == len(tokens) - 1
                        loader.probe = probe if capture else None
                        if capture:
                            loader.routes[probe] = {}
                        with ExitStack() as stack:
                            text = Maps(stack)
                            embed, _ = shards.read(text, "embed.weight", "BF16", (PADDED_VOCAB, HIDDEN), token)
                            norm, _ = shards.read(text, "embed_norm.weight", "BF16", (HIDDEN,))
                            head = final_query = final_norm = 0
                            if capture:
                                head, _ = shards.read(text, "unembed.weight", "BF16", (PADDED_VOCAB, HIDDEN))
                                final_query, _ = shards.read(text, "attn_res.output_query", "F32", (HIDDEN,))
                                final_norm, _ = shards.read(text, "norm.weight", "BF16", (HIDDEN,))
                            weights = TextWeights(embed, norm, final_query, final_norm, head)
                            embedding, final, logits = (C.c_float * HIDDEN)(), (C.c_float * HIDDEN)(), (C.c_float * VOCAB)()
                            observer = loader.observe if capture else Observe()
                            status = loader.step(library.ifn_small_text_step,
                                lane, C.byref(weights), loader.load_layer, loader.load_expert, loader.projection_ops, observer, None,
                                embedding if capture else None, final if capture else None, logits if capture else None)
                        if status:
                            if loader.error:
                                raise loader.error
                            raise RuntimeError(f"Native Small step failed: {probe}, status {status}")
                        if capture:
                            for name, values in (("embedding", embedding), ("final", final), ("logits", logits)):
                                loader.save(name, C.addressof(values), len(values))
                            print(f"{probe}: top token {max(range(VOCAB), key=logits.__getitem__)}", flush=True)
    finally:
        loader.layer_files.close()
    if checkpoint_identity(args.model) != identity:
        raise RuntimeError("Checkpoint changed during the native run")
    if ram is not None:
        (args.output / "expert-cache.json").write_text(json.dumps(ram.report(), indent=2) + "\n")
    report_tiers()
    with (args.output / "manifest.json").open("x") as target:
        json.dump(dict(PROVENANCE, schema_version=SCHEMA, experts=loader.routes,
                       producer=producer, mode="cached", dtype="float32", profile=args.profile, layer_cut=args.layer_cut),
                  target, indent=2)
        target.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "verified", "library", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--trace-cases", type=Path)
    parser.add_argument("--ep-sum", action="store_true", help="Experimental FP32 sum per GPU before peer return")
    parser.add_argument("--wide-lt", action="store_true", help="Use qualified SM120 wide GEMM tiles above 512 rows")
    parser.add_argument("--fixed-gemm", action="store_true",
                        help="Fix one cuBLASLt algorithm per expert projection")
    parser.add_argument("--flash", action="store_true",
                        help="Experimental FP16 tensor-core attention with FP32 KV storage")
    parser.add_argument("--mx-tc", action="store_true",
                        help="Experimental tensor-core prefill on the final eight MXFP8 layers")
    parser.add_argument("--dense-parts", type=int, choices=(1, 8, 32), default=32,
                        help="1 for direct rounded BF16, 8 or 32 for split BF16x3")
    parser.add_argument("--dense-tc", action="store_true",
                        help="Experimental BF16 dense prefill")
    parser.add_argument("--maya-tc", choices=("maya-nvfp4-f16-f32-v1", "maya-nvfp4-residual-f32-v1", NATIVE_FP4),
                        help="Experimental Small expert prefill arithmetic (FP16, residual FP16 or native NVFP4x4)")
    parser.add_argument("--profile", default="cpu-scalar-fp32-v1")
    parser.add_argument("--cuda-projections", type=Path, help="qualification CUDA projection library")
    parser.add_argument("--cuda-attention", type=Path, help="qualification CUDA sequence library")
    parser.add_argument("--cuda-gpu", type=int, default=0)
    parser.add_argument("--expert-ram-mib", type=int)
    parser.add_argument("--expert-vram-mib", type=int)
    parser.add_argument("--expert-pinned-mib", type=int, default=0,
                        help="Page-locked subset of the expert RAM budget, split evenly in pipeline mode")
    parser.add_argument("--pin-decode", action="store_true",
                        help="Reserve bounded pinning for experts first loaded during decode")
    parser.add_argument("--pin-layers", type=int, nargs="+", default=(), choices=range(48),
                        help="Restrict pinned expert RAM to these zero-based model layers")
    parser.add_argument("--pin-after-mib", type=int, default=0,
                        help="Start pinning after this much RAM is resident (total MiB, half per stage)")
    parser.add_argument("--second-gpu", type=int)
    parser.add_argument("--no-peer-access", action="store_true",
                        help="Skip explicit CUDA peer mapping in a fresh dual-GPU process")
    parser.add_argument("--second-vram-mib", type=int)
    parser.add_argument("--reserve-vram-mib", type=int, default=8192)
    parser.add_argument("--device-route", action="store_true")
    parser.add_argument("--prompt-moe", action="store_true",
                        help="Group prompt expert projections across the prefill window")
    parser.add_argument("--prompt-reuse", type=int, choices=(1, 2, 4, 8), default=1,
                        help="Equal-expert row limit (8 requires both MMA projections)")
    parser.add_argument("--prefetch-first-window", action="store_true",
                        help="Seed same-layer prefetch with the preceding prompt's first window")
    parser.add_argument("--prefetch-next-mx", action="store_true", help="Stage next MX layer in later attention windows")
    parser.add_argument("--prefetch-yield", action="store_true", help="Stop speculative uploads at the router fence")
    parser.add_argument("--prompt-prefetch", action="store_true", help="Stage prior picks during attention")
    parser.add_argument("--scan-recycle", action="store_true",
                        help="Apply the extra 2 MiB scan margin only to new allocations")
    parser.add_argument("--scan-format-bands", action="store_true",
                        help="Prefer matching slots within eight prompt frequency bands on solo stripes")
    parser.add_argument("--scan-rank-tail", type=int, default=0,
                        help="Use the last N rows of each expert window only for scan retention")
    parser.add_argument("--scan-keep-rows", type=int, default=0,
                        help="Prefer retaining pageable experts used by at least this many window rows")
    parser.add_argument("--scan-stage", action="store_true", help="Reserve 128 MiB of pins for two GPU upload rings")
    parser.add_argument("--scan-mx-percent", type=int, default=0,
                        help="Split striped scan VRAM by weight format (MXFP8 percentage, zero shares all slots)")
    parser.add_argument("--prompt-scan", action="store_true", help="Protect current layer and evict newest other slots")
    parser.add_argument("--prompt-ep", choices=("serial", "parallel"), help="Stripe long prompt experts over GPUs 0/1")
    parser.add_argument("--prompt-overlap", action="store_true",
                        help="Project resident prompt picks during missing expert uploads")
    parser.add_argument("--frequency-cache", action="store_true",
                        help="Age per-window expert frequencies and favor scalar decode accesses")
    parser.add_argument("--frequency-reset", action="store_true",
                        help="Clear frequency history between solo requests or pipeline cohorts")
    parser.add_argument("--frequency-mru", action="store_true",
                        help="Evict newest unprotected ties during frequency-scored group admission")
    parser.add_argument("--frequency-rows", type=int, default=0, choices=(16, 32, 64, 128),
                        help="Credit each expert once per group of prompt rows within a sweep")
    parser.add_argument("--frequency-prefill-only", action="store_true",
                        help="Use frequency for prompt windows and LRU for scalar eviction")
    parser.add_argument("--protected-percent", type=int, default=0,
                        help="Protect reused experts up to this percentage of each GPU expert budget")
    parser.add_argument("--reuse-slots", action="store_true",
                        help="Overwrite exact-size LRU victims after device retirement")
    parser.add_argument("--slot-window", type=int, default=1,
                        help="Search up to this many oldest slots for an exact size match (1-64)")
    parser.add_argument("--prefer-pinned-victim", action="store_true",
                        help="Prefer older exact-size slots backed by pinned expert RAM")
    parser.add_argument("--expert-lookahead", action="store_true",
                        help="Overlap the next pinned route miss with resident projections")
    parser.add_argument("--refill-group", action="store_true")
    parser.add_argument("--resident-router", action="store_true")
    parser.add_argument("--resident-group", action="store_true")
    parser.add_argument("--prompt-post", action="store_true",
                        help="Convolve grouped prompt expert rows on the producer stream")
    parser.add_argument("--resident-constants", action="store_true",
                        help="Keep immutable scales, bias and convolution taps in the retained dense bank")
    parser.add_argument("--prompt-last", action="store_true",
                        help="Predict from the last grouped prompt row instead of a separate scalar pass")
    parser.add_argument("--attention-post", action="store_true",
                        help="Apply attention convolution on the device before returning each row")
    parser.add_argument("--decode-post", action="store_true",
                        help="Chain scalar grouped expert reduction and sequence convolution on GPU")
    parser.add_argument("--decode-overlap", action="store_true",
                        help="Project resident scalar picks while loading missing experts")
    parser.add_argument("--prompt-read-depth", type=int, default=1, choices=(1, 2, 4, 8),
                        help="Maximum outstanding expert reads per eligible stage")
    parser.add_argument("--mapped-pages", action="store_true",
                        help="Borrow pageable expert ranges from private checkpoint mappings")
    parser.add_argument("--lazy-pages", action="store_true",
                        help="Fill anonymous pageable RAM directly on expert reads")
    parser.add_argument("--prompt-reads", action="store_true",
                        help="Read grouped prompt experts ahead when the stage fits in host RAM")
    parser.add_argument("--resident-dense", action="store_true")
    parser.add_argument("--retain-dense", action="store_true",
                        help="Keep immutable attention matrices across generation requests")
    parser.add_argument("--long-prefill", action="store_true",
                        help="Measure one prediction up to 8192 tokens, or 32768 with the extended probe")
    parser.add_argument("--decode-peer", action="store_true",
                        help="delegate peer-resident misses on mixed scalar routes after TC prefill")
    parser.add_argument("--decode-local-lru", action="store_true",
                        help="Evict off-stage experts first at the striped prompt to scalar decode boundary")
    parser.add_argument("--tc-match-slots", action="store_true",
                        help="Search up to 32 eviction candidates during protected or frequency decode")
    parser.add_argument("--tc-protect-hits", action="store_true",
                        help="Protect demand-ranked decode hits (95%% solo, 90%% striped pairs)")
    parser.add_argument("--tc-prompt-frequency", action="store_true",
                        help="Seed decode frequency scores from prompt demand")
    parser.add_argument("--tc-rank-prompt", action="store_true",
                        help="Initialize decode LRU by increasing prompt demand")
    parser.add_argument("--tc-parallel-refill", action="store_true",
                        help="Refill the two stripes concurrently for RAM-resident paired decode misses")
    parser.add_argument("--tc-interleave", choices=("scalar", "dense", "joint", "stripe"),
                        help="Keep two TC histories live for round-robin, paired dense or joint expert decode")
    parser.add_argument("--continue-tc", action="store_true",
                        help="Measure scalar decode from the experimental striped TC prompt history")
    parser.add_argument("--device-head", action="store_true")
    parser.add_argument("--split-head", action="store_true",
                        help="Split the scalar vocabulary projection across two exclusive devices")
    parser.add_argument("--head-on-first", action="store_true",
                        help="Place the solo generation output head on the first of two GPUs")
    parser.add_argument("--generate", type=int, default=0)
    parser.add_argument("--prompt-ids", type=int, nargs="+")
    parser.add_argument("--alternate-prompt-ids", type=int, nargs="+")
    parser.add_argument("--extra-prompt-ids", type=int, nargs="+", action="append", default=[],
                        help="Supply twice for four inputs, or once per additional input with --prompt-turnover")
    parser.add_argument("--prompt-turnover", action="store_true",
                        help="Consume distinct inputs once, one full cohort per iteration")
    parser.add_argument("--prompt-rotation", action="store_true",
                        help="Cycle distinct solo prefill prompts for complete rounds with warm experts")
    parser.add_argument("--mtp-reference", type=Path,
                        help="Verify one MTP run per request against a separate greedy generation.json")
    parser.add_argument("--verify-mtp", type=Path, help="CUDA draft library for verification")
    parser.add_argument("--logit-digest", action="store_true",
                        help="Hash all post-softcap predictions for independent/pipeline comparison")
    parser.add_argument("--prefill-width", type=int, default=1,
                        choices=(1, 2, 3, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 21800, 32768),
                        help="CUDA prompt chunk size (above 128 build host and CUDA with -DIFN_SMALL_WIDE_PROMPT)")
    experiment = parser.add_mutually_exclusive_group()
    parser.add_argument("--joint-prompt", type=int, nargs="?", const=4, choices=(2, 4),
                        help="Group two or four independent 128-row expert windows in the Small probe")
    parser.add_argument("--pipeline-requests", type=int, choices=(2, 4, 8), default=2)
    experiment.add_argument("--compare-reuse", action="store_true",
                            help="Bracket exact-size expert allocation reuse with fresh allocations")
    parser.add_argument("--mixed-workers", type=int, choices=(2, 4),
                        help="Bound active mixed requests, including their queued time in TTFT")
    parser.add_argument("--joint-decode", action="store_true",
                        help="Compare joint expert projection against two paired dense controls")
    experiment.add_argument("--compare-decode", action="store_true",
                            help="Bracket independent paired decode with pipelined scalar controls")
    experiment.add_argument("--compare-prefill", action="store_true",
                            help="Interleave single-row controls around pipeline prompt chunks")
    parser.add_argument("--verify-frequency", action="store_true",
                        help="Use the solo prompt-frequency queues in staged striped MTP decode")
    parser.add_argument("--trace-mtp", action="store_true",
                        help="Capture staged striped verification routes and uploads for offline analysis")
    parser.add_argument("--verify-striped", action="store_true",
                        help="Keep prompt stripes for paired MTP targets, retaining slots with 4+ prompt selections")
    parser.add_argument("--verify-grouped", action="store_true",
                        help="Share the expert window across two consecutive MTP target rows")
    parser.add_argument("--draft-token-only", action="store_true",
                        help="Return only the GPU-selected draft ID for cached width-two verification")
    parser.add_argument("--draft-reuse", action="store_true",
                        help="Cache complete eight-row draft context tiles between proposals")
    experiment.add_argument("--draft-prefix", action="store_true",
                            help="Compute only draft predictions consumed by each target block")
    experiment.add_argument("--compare-draft", action="store_true",
                            help="Bracket draft prefixes with full seven-output MTP controls")
    experiment.add_argument("--compare-dense", action="store_true",
                            help="Bracket shared temporal projections with per-row MTP controls")
    parser.add_argument("--target-width", type=int, choices=range(1, 5), default=1,
                        help="Temporal verification rows including the anchor (1 = serial oracle)")
    parser.add_argument("--pipeline", choices=("serial", "overlap", "mixed"))
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--layer-cut", type=int, choices=range(6, 49, 6), default=48)
    parser.add_argument("--solo-stripe", action="store_true",
                        help="Split one scalar route across two staged expert owners")
    parser.add_argument("--decode-stage", type=Path)
    parser.add_argument("--stage-cpus", type=int, nargs="+")
    args = parser.parse_args()
    args.suffix_target = os.getenv("INKLEBERRY_SMALL_SUFFIX_TARGET")
    args.suffix_adaptive = os.getenv("INKLEBERRY_SMALL_SUFFIX_ADAPTIVE") == "1"
    args.suffix_consensus = os.getenv("INKLEBERRY_SMALL_SUFFIX_CONSENSUS") == "1"
    args.suffix_quad = os.getenv("INKLEBERRY_SMALL_SUFFIX_QUAD") == "1"
    args.suffix_auto_width = os.getenv("INKLEBERRY_SMALL_SUFFIX_AUTO_WIDTH") == "1"
    args.suffix_cost_width = os.getenv("INKLEBERRY_SMALL_SUFFIX_COST_WIDTH") == "1"
    if args.suffix_cost_width and (not args.suffix_quad or args.suffix_auto_width):
        parser.error("Cost policy requires four-row lookup without the 15/16 gate")
    if args.suffix_auto_width and not args.suffix_quad:
        parser.error("Automatic width requires four-row lookup")
    if args.suffix_quad and not args.suffix_consensus:
        parser.error("Four-row lookup requires consensus")
    if args.suffix_consensus and (not args.suffix_target or args.suffix_adaptive):
        parser.error("Consensus requires the suffix target without adaptive gating")
    if args.suffix_adaptive and not args.suffix_target:
        parser.error("Adaptive suffix evaluation requires the suffix target")
    if args.suffix_target and not (args.solo_stripe and args.decode_stage and args.logit_digest
                                   and args.continue_tc and args.no_peer_access and args.prompt_last
                                   and not args.verify_mtp and not args.tc_interleave and not args.split_head):
        parser.error("Suffix target requires digested striped scalar continuation and parallel refill")
    if bool(args.decode_stage) != bool(args.stage_cpus):
        parser.error("--decode-stage and --stage-cpus must be used together")
    if args.decode_stage:
        teams = 2 if args.tc_interleave or args.solo_stripe or args.verify_striped else 1
        if args.verify_mtp:
            if not args.verify_striped or args.expert_pinned_mib != 0:
                parser.error("Staged MTP needs striped verification and zero permanently pinned experts")
        elif not ((args.tc_rank_prompt or args.solo_stripe) and args.logit_digest):
            parser.error("Staged generation requires ranked decode and logit digests")
        if not (args.continue_tc and args.no_peer_access
                and not (args.decode_peer or args.expert_lookahead or args.pipeline)
                and (args.tc_interleave == "stripe" and args.tc_parallel_refill if args.tc_interleave
                     else not args.prompt_prefetch or args.prefetch_yield)
                and 0 <= args.expert_pinned_mib <= 61432 - 6 * teams
                and len(set(args.stage_cpus)) == len(args.stage_cpus) == 7 * teams
                and all(0 <= cpu < 1024 for cpu in args.stage_cpus)):
            parser.error("Staging requires ranked scalar or parallel striped decode, "
                         "seven distinct CPU IDs and 6 MiB pin headroom per team")
    if args.expert_ram_mib is not None and args.expert_ram_mib < 0:
        parser.error("--expert-ram-mib must be nonnegative")
    if (args.second_gpu is not None and
            (args.second_gpu == args.cuda_gpu or args.layer_cut >= 48 or not args.cuda_attention
             or not args.cuda_projections or args.expert_vram_mib is None)):
        parser.error("Two GPUs require a real layer cut, CUDA attention/projections and a VRAM budget")
    if args.no_peer_access and (args.second_gpu is None or args.pipeline or not args.generate):
        parser.error("--no-peer-access requires dual-GPU generation with a native handoff")
    if args.second_vram_mib is not None and args.second_gpu is None:
        parser.error("--second-vram-mib requires --second-gpu")
    if any(n is not None and n < 0 for n in (args.expert_vram_mib, args.second_vram_mib,
                                             args.reserve_vram_mib, args.cuda_gpu, args.second_gpu)):
        parser.error("GPU indices and memory budgets must be nonnegative")
    if ((args.device_head or args.expert_vram_mib is not None) and not args.cuda_projections) or (
            args.resident_dense and not args.cuda_attention):
        parser.error("Requested device residency requires the corresponding CUDA library")
    if args.split_head and not (args.solo_stripe and args.device_head and args.long_prefill
                                and args.continue_tc and not args.head_on_first and not args.tc_interleave
                                and not args.pipeline and not args.verify_mtp and args.generate > 1
                                and args.cuda_gpu == 0 and args.second_gpu == 1):
        parser.error("--split-head requires scalar striped continuation on GPUs 0 and 1")
    if args.head_on_first and (not args.device_head or args.second_gpu is None or not args.generate
                               or args.pipeline or args.verify_mtp):
        parser.error("--head-on-first requires solo two-GPU generation with --device-head and no MTP")
    if args.prompt_read_depth != 1 and not args.prompt_reads:
        parser.error("--prompt-read-depth requires --prompt-reads")
    if args.mapped_pages and (args.lazy_pages or not args.long_prefill or not args.prompt_reads
                              or not hasattr(mmap, "MADV_WILLNEED")):
        parser.error("--mapped-pages requires long prompt reads, madvise and no anonymous backing")
    if args.lazy_pages and not args.expert_ram_mib:
        parser.error("--lazy-pages requires an expert RAM cache")
    if args.prompt_reads and not (args.prompt_moe and args.expert_ram_mib and args.generate):
        parser.error("--prompt-reads requires grouped generation and an expert RAM cache")
    if args.retain_dense and (not args.resident_dense or not args.generate or args.compare_dense):
        parser.error("--retain-dense requires --resident-dense and generation without dense comparison")
    if args.resident_router and not (args.cuda_attention and args.cuda_projections):
        parser.error("--resident-router requires CUDA attention and projections")
    if args.expert_pinned_mib and (args.expert_vram_mib is None or
                                   not 0 < args.expert_pinned_mib <= (args.expert_ram_mib or 0)):
        parser.error("Pinned expert sources require a VRAM cache and must fit the RAM budget")
    if args.pin_decode and (not args.expert_pinned_mib or not args.generate or args.generate < 2
                            or args.pipeline or args.tc_interleave or args.pin_after_mib or args.pin_layers
                            or not (args.logit_digest or args.mtp_reference)):
        parser.error("--pin-decode needs bounded pins and digested solo or MTP decode without other pin policies")
    if args.pin_layers and not args.expert_pinned_mib:
        parser.error("--pin-layers requires --expert-pinned-mib")
    if args.pin_after_mib and (args.pin_after_mib < 0 or not args.expert_pinned_mib
                              or args.pin_after_mib + args.expert_pinned_mib > args.expert_ram_mib):
        parser.error("Delayed pinning requires pinned sources and must fit the RAM budget")
    if args.reuse_slots and args.expert_vram_mib is None:
        parser.error("--reuse-slots requires an expert VRAM budget")
    if args.frequency_reset and not args.pipeline and not (
            args.prompt_turnover and args.generate and args.logit_digest
            and not (args.verify_mtp or args.tc_interleave or args.continue_tc)):
        parser.error("--frequency-reset requires digested solo turnover or the pipeline")
    if args.frequency_prefill_only or args.frequency_rows or args.frequency_mru or args.frequency_reset:
        args.frequency_cache = True
    if args.frequency_cache and (not args.prompt_moe or not args.reuse_slots
                                 or not (args.logit_digest or args.mtp_reference)
                                 or args.protected_percent or args.prefer_pinned_victim or args.slot_window != 1):
        parser.error("--frequency-cache needs --prompt-moe, --reuse-slots and digests or MTP reference without other victim policies")
    if args.protected_percent and not (0 < args.protected_percent < 100 and args.reuse_slots
                                       and args.logit_digest and not args.prefer_pinned_victim
                                       and not args.expert_lookahead and not args.refill_group):
        parser.error("Segmented LRU requires 1–99%, reuse and digests without pin preference, lookahead or refill")
    if args.prefer_pinned_victim and not (args.reuse_slots and args.expert_pinned_mib
                                          and args.logit_digest and not args.expert_lookahead):
        parser.error("Pinned victim selection requires reuse, pinned RAM and logit digests without lookahead")
    if not 1 <= args.slot_window <= 64:
        parser.error("--slot-window must be in [1, 64]")
    if args.slot_window > 1 and (not args.reuse_slots or args.expert_lookahead):
        parser.error("A wider --slot-window requires --reuse-slots without --expert-lookahead")
    if args.expert_lookahead and not (args.device_route and args.reuse_slots and args.expert_pinned_mib
                                      and args.logit_digest and not args.refill_group):
        parser.error("Lookahead needs device routing, reused slots, pinned RAM, logit digests and no group refill")
    if args.prefetch_first_window and (not args.prefetch_yield or args.prefetch_next_mx):
        parser.error("--prefetch-first-window requires --prefetch-yield without --prefetch-next-mx")
    if args.prefetch_next_mx and not args.prefetch_yield:
        parser.error("--prefetch-next-mx requires --prefetch-yield")
    if args.prefetch_yield and not args.prompt_prefetch:
        parser.error("--prefetch-yield requires --prompt-prefetch")
    if args.decode_peer and not (args.decode_local_lru and args.no_peer_access and args.decode_post
                                 and not args.frequency_cache and not args.expert_lookahead):
        parser.error("--decode-peer requires local LRU, unmapped peers and decode post")
    if args.decode_local_lru and not args.continue_tc:
        parser.error("--decode-local-lru requires --continue-tc")
    native_verify = bool(args.continue_tc and args.verify_mtp)
    if args.verify_frequency and not (args.verify_striped and args.decode_stage and not args.trace_mtp
                                      and args.slot_window == 1 and args.reuse_slots and args.layer_cut == 24):
        parser.error("--verify-frequency requires untraced staged stripes with 24/24 and slot reuse")
    if args.trace_mtp and not (args.verify_striped and args.decode_stage):
        parser.error("--trace-mtp requires staged striped MTP verification")
    if args.verify_striped and not (native_verify and args.verify_grouped and args.no_peer_access):
        parser.error("--verify-striped requires grouped native MTP and unmapped transfers")
    if native_verify and not (args.maya_tc == NATIVE_FP4 and args.mtp_reference
            and args.target_width == 2 and args.draft_token_only and args.decode_local_lru
            and args.decode_post and not (args.prompt_prefetch or args.tc_rank_prompt or args.tc_interleave
                                          or args.decode_peer or args.scan_keep_rows)
            and args.prefill_width in (128, 1024, 2048) and args.generate == 128):
        parser.error("Native MTP needs 128+128, 896+128 or 1920+128, independent control, local LRU and token-only verification")
    if args.continue_tc and not (args.long_prefill and args.generate > 1 and args.ep_sum
                                 and args.dense_parts == 1 and args.prompt_scan and args.prompt_reads
                                 and args.prompt_ep == "parallel" and args.device_route and args.decode_overlap
                                 and (args.logit_digest or native_verify) and not args.pipeline):
        parser.error("--continue-tc needs striped scan prefill and scalar CUDA decode")
    prompt_run = args.generate == 1 or args.continue_tc
    if args.prompt_prefetch and not (args.prompt_scan and args.prompt_ep == "parallel" and args.prompt_reads
                                     and args.expert_ram_mib and prompt_run and args.ep_sum
                                     and not args.verify_mtp and not args.expert_lookahead and not args.pipeline):
        parser.error("--prompt-prefetch requires parallel scan, summed experts and RAM reads for one prediction or --continue-tc")
    if args.scan_recycle and not (args.scan_keep_rows and args.reuse_slots
                                  and (args.generate == 1 or (args.continue_tc and args.solo_stripe))):
        parser.error("--scan-recycle requires scan retention, slot reuse and one prediction or striped solo continuation")
    if args.scan_keep_rows and not (0 < args.scan_keep_rows <= 16384 and args.prompt_scan
                                     and args.prompt_ep == "parallel" and args.prompt_reads
                                     and prompt_run and not args.verify_mtp and not args.pipeline
                                     and not args.scan_stage and not args.scan_mx_percent):
        parser.error("--scan-keep-rows needs 1..16384, parallel scan and RAM reads for one prediction or --continue-tc")
    if args.scan_format_bands and not (args.solo_stripe and args.scan_recycle and args.scan_rank_tail
                                        and args.continue_tc and args.tc_prompt_frequency
                                        and not args.expert_pinned_mib):
        parser.error("--scan-format-bands requires unpinned striped frequency decode with scan recycling and tail")
    if args.scan_rank_tail and not (args.solo_stripe and 0 < args.scan_keep_rows <= args.scan_rank_tail <= 32768):
        parser.error("--scan-rank-tail requires solo stripes and a positive retention cutoff within the tail")
    if args.scan_stage and not (args.prompt_scan and args.prompt_ep == "parallel" and args.prompt_reads
                                and args.reuse_slots and args.generate == 1 and not args.verify_mtp
                                and not args.pipeline and args.expert_pinned_mib > 128):
        parser.error("--scan-stage requires parallel scan, RAM reads, reuse, >128 MiB pins and one prediction")
    if args.scan_mx_percent and not (0 < args.scan_mx_percent < 100 and args.prompt_scan
                                     and args.reuse_slots and args.generate == 1 and not args.verify_mtp):
        parser.error("--scan-mx-percent requires 1..99, scan slot reuse and one prediction")
    if args.prompt_scan and (not args.prompt_ep or args.protected_percent or args.prefer_pinned_victim
                             or args.slot_window != 1):
        parser.error("--prompt-scan requires striped prefill without other victim policies")
    if args.prompt_ep and not (args.long_prefill and args.cuda_projections and args.prompt_overlap
                               and args.prompt_reuse == 4 and args.cuda_gpu == 0 and args.second_gpu == 1
                               and args.layer_cut == 24 and not args.frequency_cache):
        parser.error("--prompt-ep requires long 24/24 overlapped CUDA prefill on GPUs 0/1 with four-row reuse")
    residual = args.maya_tc == "maya-nvfp4-residual-f32-v1"
    fixed_mx = args.maya_tc in ("maya-nvfp4-f16-f32-v1", NATIVE_FP4) and args.mx_tc and args.fixed_gemm
    # The combined diagnostic changes expert arithmetic relative to the
    # direct BF16 control. Keep the one-axis experiments separately gated.
    combined = args.ep_sum and args.dense_parts == 1 and fixed_mx
    if args.maya_tc == NATIVE_FP4 and (not combined or args.wide_lt or not args.no_peer_access):
        parser.error("Native NVFP4x4 requires direct dense, summed fixed MX prefill and --no-peer-access without --wide-lt")
    if args.wide_lt and not combined:
        parser.error("--wide-lt requires single-component summed expert prefill")
    if args.ep_sum and not (args.prompt_ep and args.mx_tc and args.fixed_gemm and
                            (combined or (args.dense_parts == 8 and residual))):
        parser.error("--ep-sum requires fixed striped all-layer K8 residual or direct BF16 with FP16 experts")
    if args.dense_parts == 1 and not (args.fixed_gemm and args.flash and args.mx_tc
                                      and (combined or residual)):
        parser.error("Direct BF16 requires fixed fused all-layer residual experts or summed FP16 experts")
    if args.dense_parts == 8 and not (args.fixed_gemm and args.flash):
        parser.error("--dense-parts 8 requires fixed GEMM and fused attention")
    if args.mx_tc and args.fixed_gemm != args.flash:
        parser.error("Combined MXFP8 experiments require both fixed GEMM and fused attention")
    if args.fixed_gemm and (not args.dense_tc or not args.prompt_ep or not prompt_run):
        parser.error("--fixed-gemm requires striped dense TC prefill and one prediction or --continue-tc")
    if args.flash and (not args.dense_tc or not args.prompt_ep or not prompt_run):
        parser.error("--flash requires striped dense TC prefill and one prediction or --continue-tc")
    if args.mx_tc and (not (residual or fixed_mx) or not args.prompt_ep or not prompt_run):
        parser.error("--mx-tc requires striped residual or fixed FP16 prefill with a single prediction or --continue-tc")
    if args.dense_tc and (not (residual or fixed_mx) or not args.long_prefill
                          or args.prefill_width < 16 or not args.cuda_attention):
        parser.error("--dense-tc requires compatible CUDA long prefill with at least 16 rows")
    if args.maya_tc and not (args.cuda_projections and args.long_prefill and args.prompt_overlap
                             and args.prompt_reuse == 4 and args.prefill_width > 1):
        parser.error("--maya-tc requires long CUDA prefill with overlap and four-row reuse")
    if args.prompt_reuse > 1 and not args.prompt_moe:
        parser.error("--prompt-reuse requires --prompt-moe")
    if args.prompt_last and not args.prompt_post:
        parser.error("--prompt-last requires --prompt-post")
    if args.prompt_post and not (args.prompt_moe and args.cuda_attention and
                                 (args.logit_digest or args.mtp_reference)):
        parser.error("--prompt-post requires grouped prompts, CUDA attention and digests or an MTP control")
    if args.resident_constants and not (args.retain_dense and (args.logit_digest or args.mtp_reference)):
        parser.error("--resident-constants requires --retain-dense and digests or an MTP control")
    if args.attention_post and not (args.cuda_attention and (args.logit_digest or args.mtp_reference)):
        parser.error("--attention-post requires CUDA attention and digests or an MTP control")
    if args.decode_post and (args.compare_decode or args.pipeline == "mixed"):
        parser.error("--decode-post is for scalar decode, including overlapping pipeline stages")
    if args.decode_post and not (args.decode_overlap and args.attention_post and args.prompt_post):
        parser.error("--decode-post requires --decode-overlap, --attention-post and --prompt-post")
    if args.decode_overlap and not (args.prompt_overlap and (args.logit_digest or args.mtp_reference)):
        parser.error("--decode-overlap requires --prompt-overlap and digests or an MTP control")
    if args.prompt_overlap and not args.prompt_moe:
        parser.error("--prompt-overlap requires --prompt-moe")
    if args.prompt_moe and (not args.device_route or args.prefill_width < 2 or args.expert_lookahead
                            or args.compare_dense or args.refill_group):
        parser.error("--prompt-moe requires device routing and prompt chunks without lookahead, dense comparison or refill")
    if args.refill_group and not args.device_route:
        parser.error("--refill-group requires --device-route")
    if args.device_route and not (args.resident_router and args.expert_vram_mib is not None):
        parser.error("--device-route requires resident routers and a device expert cache")
    if args.resident_group and args.expert_vram_mib is None:
        parser.error("--resident-group requires a device expert cache")
    if args.generate < 0 or args.repeat < 1:
        parser.error("Expected nonnegative generation length and a positive repeat count")
    context_limit = 4096 if args.cuda_attention else 1024
    if args.prefill_width > 1024 and not (args.long_prefill and args.attention_post):
        parser.error("Layer-major spans require --long-prefill and --attention-post")
    if args.long_prefill:
        if (not args.cuda_attention or not args.device_head or not args.prompt_last or not prompt_run
                or args.pipeline or not (native_verify or args.logit_digest)):
            parser.error("--long-prefill needs solo CUDA prompt-last, device head, digests and --generate 1 or --continue-tc")
        context_limit = 32769
    if args.alternate_prompt_ids and not args.generate:
        parser.error("--alternate-prompt-ids requires generation")
    if args.mtp_reference and (not args.verify_mtp or args.compare_dense or args.compare_draft):
        parser.error("--mtp-reference requires --verify-mtp without an in-process comparison")
    if args.prompt_rotation:
        if (args.prompt_turnover or not args.long_prefill or args.generate != 1
                or not args.prompt_ids or not args.alternate_prompt_ids or args.tc_interleave):
            parser.error("--prompt-rotation needs distinct solo long prefill inputs and --generate 1")
    elif args.prompt_turnover:
        if not (args.generate and args.logit_digest and args.prompt_ids and args.alternate_prompt_ids):
            parser.error("--prompt-turnover requires generation, logit digests and distinct prompts")
    elif args.extra_prompt_ids and (not args.generate or not args.alternate_prompt_ids
                                  or len(args.extra_prompt_ids) != 2 or (args.verify_mtp and not args.mtp_reference)
                                  or (args.pipeline and args.pipeline_requests != 4)
                                  or (not args.pipeline and args.repeat < 4)):
        parser.error("Two extra prompts require four pipeline requests or four solo generations")
    if args.generate:
        prompts = [args.prompt_ids]
        if args.alternate_prompt_ids:
            prompts.append(args.alternate_prompt_ids)
        prompts.extend(args.extra_prompt_ids)
        if args.prompt_turnover:
            width = args.pipeline_requests if args.pipeline else (2 if args.tc_interleave else 1)
            if len(prompts) != width * args.repeat or len(set(map(tuple, prompts))) != len(prompts):
                parser.error("--prompt-turnover needs one unique prompt per lane per iteration")
        if args.prompt_rotation and (args.repeat < 2 * len(prompts) or args.repeat % len(prompts)
                                     or len(set(map(tuple, prompts))) != len(prompts)):
            parser.error("--prompt-rotation needs at least two complete rounds of unique prompts")
        args.prompts = prompts
        if native_verify and any(len(p) != max(128, args.prefill_width - 128) for p in prompts):
            parser.error("Native MTP requires matching single-window inputs")
        if args.trace_cases or any(not prompt or len(prompt) + args.generate > context_limit
                                   or any(not 0 <= t < VOCAB for t in prompt) for prompt in prompts):
            parser.error(f"Generation requires valid prompt IDs and at most {context_limit} positions")
    if args.mixed_workers is not None and not (args.pipeline == "mixed" and args.pipeline_requests == 4
                                               and args.prompt_turnover and args.repeat >= 2):
        parser.error("--mixed-workers requires repeated four-lane mixed turnover")
    solo_frequency = args.tc_prompt_frequency and args.tc_interleave is None
    # Match the striped temporal verifier's plain LRU and four-pick
    # retention without collecting demand or moving any slots at handoff.
    solo_control = (not args.tc_rank_prompt and not args.tc_interleave and args.decode_local_lru
                    and not args.verify_mtp and args.scan_keep_rows == 4 and args.layer_cut == 24
                    and args.expert_pinned_mib == 0 and args.reuse_slots and not args.prompt_prefetch
                    and not args.scan_recycle and not args.scan_rank_tail and args.generate == 128
                    and args.prefill_width in (128, 1024, 2048) and args.maya_tc == NATIVE_FP4)
    if args.solo_stripe and not ((solo_frequency or solo_control) and args.decode_post and args.decode_stage):
        parser.error("--solo-stripe needs staged frequency decode or the staged keep4 MTP control")
    if solo_frequency and not (args.tc_match_slots and args.decode_stage and args.layer_cut == 24):
        parser.error("Solo frequency requires matched slots and staged 24/24 decode")
    if args.tc_prompt_frequency and not (args.tc_rank_prompt and args.slot_window == 1 and not args.tc_protect_hits):
        parser.error("--tc-prompt-frequency requires ranked decode without hit protection")
    if args.tc_match_slots and not ((args.tc_protect_hits or args.tc_prompt_frequency)
                                    and (args.tc_parallel_refill or solo_frequency) and args.reuse_slots):
        parser.error("--tc-match-slots requires staged solo frequency or parallel paired refill with slot reuse")
    if args.tc_protect_hits and not (args.tc_rank_prompt and args.slot_window == 1):
        parser.error("--tc-protect-hits requires demand ranking and ordinary slots")
    if args.tc_rank_prompt and not (args.tc_interleave in (None, "stripe") and args.decode_local_lru
                                    and args.prompt_scan and not args.decode_peer and args.no_peer_access):
        parser.error("--tc-rank-prompt requires solo or striped paired decode with unmapped TC scan")
    if args.tc_parallel_refill and args.tc_interleave != "stripe":
        parser.error("--tc-parallel-refill requires striped paired decode")
    if args.tc_interleave in ("joint", "stripe") and args.decode_peer:
        parser.error("Joint experts use explicit placement and cannot use selective peer hits")
    if args.tc_interleave and not (args.continue_tc and args.no_peer_access and args.decode_local_lru
                                   and args.retain_dense and args.resident_constants and args.prompt_prefetch
                                   and args.prompt_last and args.decode_post
                                   and (args.prompt_turnover or len(args.prompts) == 2) and args.prompts[0] != args.prompts[1]):
        parser.error("--tc-interleave needs two distinct TC prompts, unmapped handoff, retained constants, "
                     "prefetch and local scalar post decode")
    if args.pipeline_requests == 8 and not (args.prompt_turnover and args.pipeline == "overlap"
                                            and args.repeat >= 2 and not args.compare_decode):
        parser.error("Eight lanes require repeated independent overlap turnover")
    if args.pipeline_requests != 2 and not args.pipeline:
        parser.error("--pipeline-requests requires the pipeline")
    if args.compare_reuse and (args.pipeline != "overlap" or not args.logit_digest
                               or args.reuse_slots or args.repeat < 2):
        parser.error("--compare-reuse needs --pipeline overlap, --logit-digest, 2+ repeats and no --reuse-slots")
    if args.joint_decode and not (args.compare_decode and args.prompt_moe and args.prompt_turnover
                                  and args.pipeline_requests == 4 and args.repeat >= 2):
        parser.error("--joint-decode requires four-lane --compare-decode with repeated prompt turnover and prompt MoE")
    if args.compare_decode and (args.pipeline != "overlap" or not args.logit_digest):
        parser.error("--compare-decode requires --pipeline overlap and --logit-digest")
    if args.compare_prefill and (not args.pipeline or args.prefill_width == 1 or not args.logit_digest):
        parser.error("--compare-prefill requires pipeline chunks and --logit-digest")
    if args.logit_digest and (not args.generate or args.verify_mtp):
        parser.error("--logit-digest requires ordinary generation or pipeline mode")
    if args.prefill_width > 1 and (not args.generate or not args.cuda_attention
                                  or (not args.long_prefill and max(map(len, prompts)) > 1024)):
        parser.error("Chunked prompts require CUDA generation up to 1024 prompt positions")
    if (args.compare_dense or args.compare_draft or args.draft_prefix) and args.target_width == 1:
        parser.error("Draft prefixes and projection comparisons require grouped targets")
    if args.verify_grouped and not (args.draft_token_only and args.attention_post and args.prompt_post
                                    and args.prefill_width > 1):
        parser.error("--verify-grouped requires token-only verification and grouped post processing")
    if args.draft_token_only and not (args.draft_reuse and args.target_width == 2):
        parser.error("--draft-token-only requires --draft-reuse and --target-width 2")
    if args.draft_reuse and not (args.verify_mtp and args.draft_prefix and args.mtp_reference):
        parser.error("--draft-reuse requires prefix verification against independent greedy logits")
    if args.target_width > 1 and not (args.verify_mtp and args.device_head):
        parser.error("Grouped targets require --verify-mtp and --device-head")
    if args.verify_mtp and (args.pipeline or not args.cuda_attention or args.cuda_gpu != 0
                            or args.generate < 2 or not args.prompt_ids
                            or max(map(len, prompts)) + args.generate > (2048 if native_verify else 256)):
        parser.error("MTP verification requires CUDA GPU 0, 2+ outputs within the supported rollback window")
    if args.verify_mtp and max(map(len, prompts)) + args.generate > 128:
        if not args.mtp_reference:
            parser.error("Extended MTP requires an independent greedy reference")
        required = max(256, args.prefill_width) if native_verify else 256
        for path, symbol in ((args.library, "ifn_small_text_verify_capacity"),
                             (args.verify_mtp, "ifn_small_draft_capacity")):
            capacity = getattr(C.CDLL(str(path.resolve())), symbol, None)
            if capacity is None or capacity() != required:
                parser.error(f"Extended MTP requires host and draft built with IFN_SMALL_DRAFT_{required}")
        if required > 1024:
            target = C.CDLL(str(args.cuda_attention.resolve()))
            limit = getattr(target, "ifn_small_cuda_verify_capacity", None)
            if limit is None or limit() != required:
                parser.error("Extended MTP requires a matching full-history CUDA target")
    if args.pipeline and not (args.second_gpu is not None and args.alternate_prompt_ids
                              and args.generate >= 2 and args.resident_dense and args.device_head
                              and args.expert_ram_mib is not None):
        parser.error("Pipeline requires two GPUs, two prompts, resident dense weights, a device "
                     "head, an expert RAM budget and at least two generated tokens")
    if args.joint_prompt and not (args.pipeline == "overlap" and args.pipeline_requests == 4
            and args.prompt_post and args.prompt_last and args.attention_post and args.logit_digest
            and args.layer_cut == 24 and args.prefill_width == 128 and args.generate
            and not (args.compare_reuse or args.compare_decode or args.compare_prefill)
            and all(len(p) == 128 for p in args.prompts)):
        parser.error("--joint-prompt requires independent four-lane digested 128-row post windows")
    run(args)
