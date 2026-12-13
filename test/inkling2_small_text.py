#!/usr/bin/env python3
"""Run the standalone Small CPU qualification decoder against pinned shards.

Python only resolves checked checkpoint byte ranges and writes trace rows.
All model execution, including the 48-layer loop and cached positions, is C.
"""

import argparse
from collections import OrderedDict
from contextlib import ExitStack
import ctypes as C
import json
import math
import mmap
import os
import time
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from inkling2_small_reference import (
    EXPERTS, HIDDEN, PIN, PROVENANCE, SCHEMA, TOP_K, VOCAB,
    checkpoint_identity, host_memory, probe_steps,
)
from inkling2_small_moe import View

BYTES = {"BF16": 2, "F32": 4, "U8": 1, "F8_E4M3": 1}
ABORTED = 1
PADDED_VOCAB = 201024


class TextWeights(C.Structure):
    _fields_ = [(name, C.c_void_p) for name in
                ("embed_row", "embed_norm", "final_query", "final_norm", "unembed")]


LoadLayer = C.CFUNCTYPE(C.c_int, C.c_void_p, C.c_size_t, C.POINTER(C.c_void_p))
LoadExpert = C.CFUNCTYPE(C.c_int, C.c_void_p, C.c_size_t, C.c_size_t, C.POINTER(View))
ProjectExpert = C.CFUNCTYPE(C.c_int, C.c_void_p, C.POINTER(View), C.c_void_p, C.c_void_p)

ProjectLinear = C.CFUNCTYPE(C.c_int, C.c_void_p, C.c_void_p, C.c_size_t, C.c_void_p,
                            C.c_size_t, C.c_void_p)


class ProjectionOps(C.Structure):
    _fields_ = [("expert", ProjectExpert), ("linear", ProjectLinear)]


Observe = C.CFUNCTYPE(C.c_int, C.c_void_p, C.c_void_p, C.c_void_p,
                     C.POINTER(C.c_size_t), C.c_void_p, C.c_size_t)


class CudaProjections:
    def __init__(self, path, gpu, cleanup):
        self.lib = C.CDLL(str(path.resolve()))
        self.work = C.c_void_p()
        self.lib.ifn_small_cuda_expert_create.argtypes = [C.c_int, C.POINTER(C.c_void_p)]
        self.lib.ifn_small_cuda_expert_destroy.argtypes = [C.c_void_p]
        self.lib.ifn_small_cuda_expert_run.argtypes = [
            C.c_void_p, C.c_void_p, C.c_void_p, C.c_float, C.c_void_p, C.c_void_p,
            C.c_float, C.c_int, C.c_void_p, C.c_void_p,
        ]
        self.lib.ifn_small_cuda_linear.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t,
                                                  C.c_void_p, C.c_size_t, C.c_void_p]
        self.check(self.lib.ifn_small_cuda_expert_create(gpu, C.byref(self.work)))
        cleanup.callback(self.close)

    @staticmethod
    def check(code):
        if code:
            raise RuntimeError(f"CUDA expert projection failed: CUDA error {code}")

    def close(self):
        self.check(self.lib.ifn_small_cuda_expert_destroy(self.work))

    def linear(self, weights, rows, source, cols, result):
        self.check(self.lib.ifn_small_cuda_linear(self.work, weights, rows, source, cols, result))

    def project(self, views, source, result):
        first, second = views[0], views[1]
        factors = [0.0, 0.0]
        if first.nvfp4:
            for i, view in enumerate((first, second)):
                amax = struct.unpack("<f", C.string_at(view.amax, 4))[0]
                factors[i] = amax / view.denominator
        self.check(self.lib.ifn_small_cuda_expert_run(
            self.work, first.weights, first.scales, factors[0],
            second.weights, second.scales, factors[1], int(first.nvfp4), source, result))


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


class ExpertRAM:
    """One loader-owned LRU. Views are borrowed until the next expert request."""

    def __init__(self, budget):
        self.budget = budget
        self.entries = OrderedDict()
        self.current = None
        self.resident = self.peak_resident = self.hits = self.misses = self.evictions = 0
        self.read_bytes = self.read_ns = 0
        self.step_seconds = []
        self.files = ExitStack()
        self.handles = {}
        self.initial_io = self.storage_bytes()

    @staticmethod
    def storage_bytes():
        path = Path("/proc/self/io")
        if path.exists():
            return int(dict(line.split(":") for line in path.read_text().splitlines())["read_bytes"])
        return None

    def read(self, path, offset, length):
        if path not in self.handles:
            self.handles[path] = self.files.enter_context(path.open("rb", buffering=0))
        data = bytearray(length)
        remaining = memoryview(data)
        started = time.monotonic_ns()
        try:
            while remaining:
                count = os.preadv(self.handles[path].fileno(), [remaining], offset)
                if not count:
                    raise RuntimeError(f"Short expert read: {path.name}")
                self.read_bytes += count
                offset += count
                remaining = remaining[count:]
        finally:
            self.read_ns += time.monotonic_ns() - started
        return data

    def get(self, key, size, load):
        self.current = None
        if key in self.entries:
            self.hits += 1
            self.entries.move_to_end(key)
            return self.entries[key][1]
        self.misses += 1
        if size <= self.budget:
            while self.resident + size > self.budget:
                _, (removed, _) = self.entries.popitem(last=False)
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

    def report(self):
        storage = self.storage_bytes()
        return dict(budget_bytes=self.budget, hits=self.hits, misses=self.misses,
                    evictions=self.evictions, peak_resident_payload_bytes=self.peak_resident,
                    pread_payload_bytes=self.read_bytes, pread_seconds=self.read_ns / 1e9,
                    native_step_seconds=self.step_seconds,
                    process_storage_read_bytes=(None if storage is None else storage - self.initial_io))


class Loader:
    def __init__(self, shards, output, expert_ram=None):
        self.shards = shards
        self.output = output
        self.error = None
        self.expert_ram = expert_ram
        self.layer_files = ExitStack()
        self.routes = {}
        self.probe = None
        self.load_layer = LoadLayer(self.checked(self.layer))
        self.load_expert = LoadExpert(self.checked(self.expert))
        self.observe = Observe(self.checked(self.capture_layer))

    def step(self, execute, *args):
        if self.expert_ram is None:
            return execute(*args)
        started = time.monotonic_ns()
        status = execute(*args)
        self.expert_ram.step_seconds.append((time.monotonic_ns() - started) / 1e9)
        return status

    def checked(self, function):
        def invoke(_ctx, *args):
            try:
                function(*args)
                return 0
            except Exception as error:
                self.error = error
                return ABORTED
        return invoke

    def layer(self, layer, out):
        self.layer_files.close()
        self.layer_maps = Maps(self.layer_files)
        self.layer_index = layer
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

    def expert(self, layer, expert, out):
        if layer != self.layer_index:
            raise RuntimeError("Expert requested outside the current layer")
        banks = self.expert_extents(layer, expert)
        if self.expert_ram is None:
            self.expert_views(banks, out, None)
        else:
            size = sum(extent[2] for _, _, extents in banks for extent in extents)
            buffers = self.expert_ram.get(
                (layer, expert), size,
                lambda: [[self.expert_ram.read(*extent) for extent in extents]
                         for _, _, extents in banks])
            self.expert_views(banks, out, buffers)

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
        lane = library.ifn_small_text_create(capacity, profile, cut)
        if not lane:
            raise RuntimeError(f"Could not allocate the native Small lane for {case}")
        routes = []
        observer = Observe(loader.checked(
            lambda _hidden, _router, ids, _weights, layer: routes.append(
                {"layer": layer, "experts": list(ids[:TOP_K])})))
        position = 0
        try:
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
        finally:
            library.ifn_small_text_destroy(lane)


def run(args):
    if sys.byteorder != "little":
        raise RuntimeError("The Small CPU fixture requires little endian")
    if host_memory() < 24 * 2**30:
        raise RuntimeError("The Small CPU fixture requires 24 GiB available RAM")
    identity = checkpoint_identity(args.model)
    if json.loads(args.verified.read_text()) != dict(sha256=PIN["sha256"], files=identity):
        raise RuntimeError("Expected the pinned, unchanged checkpoint verification receipt")
    shards = Shards(args.model)
    library = C.CDLL(str(args.library.resolve()))
    library.ifn_small_text_create.argtypes = [C.c_size_t, C.c_char_p, C.c_size_t]
    library.ifn_small_text_create.restype = C.c_void_p
    library.ifn_small_text_destroy.argtypes = [C.c_void_p]
    library.ifn_small_text_step.argtypes = [C.c_void_p, C.POINTER(TextWeights), LoadLayer,
                                            LoadExpert, C.POINTER(ProjectionOps), Observe, C.c_void_p] + [C.c_void_p] * 3

    profile = args.profile.encode("ascii")
    cases = trace_cases(args.trace_cases) if args.trace_cases else None
    args.output.mkdir()
    ram = ExpertRAM(args.expert_ram_mib << 20) if args.expert_ram_mib is not None else None
    with ExitStack() as cleanup:
        if ram is not None:
            cleanup.callback(ram.files.close)
        cuda = CudaProjections(args.cuda_projections, args.cuda_gpu, cleanup) if args.cuda_projections else None
        capture(args, identity, shards, library, profile, cases, ram, cuda)


def capture(args, identity, shards, library, profile, cases, ram, cuda):
    loader = Loader(shards, args.output, ram)
    loader.projection_ops = (ProjectionOps(ProjectExpert(loader.checked(cuda.project)),
                                          ProjectLinear(loader.checked(cuda.linear))) if cuda else None)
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
            dict(PROVENANCE, producer="inkleberry-small-cuda-projections-fixture" if cuda else "inkleberry-small-cpu-fixture",
                 mode="teacher-forced-routing", profile=args.profile, layer_cut=args.layer_cut, cases=cases), indent=2) + "\n")
        if ram is not None:
            (args.output / "expert-cache.json").write_text(json.dumps(ram.report(), indent=2) + "\n")
        (args.output / "routes.partial.jsonl").rename(args.output / "routes.jsonl")
        return
    try:
        for case in PIN["cases"]:
            lane = library.ifn_small_text_create(4, profile, args.layer_cut)
            if not lane:
                raise RuntimeError("Could not allocate the native Small lane")
            try:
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
                library.ifn_small_text_destroy(lane)
    finally:
        loader.layer_files.close()
    if checkpoint_identity(args.model) != identity:
        raise RuntimeError("Checkpoint changed during the native run")
    if ram is not None:
        (args.output / "expert-cache.json").write_text(json.dumps(ram.report(), indent=2) + "\n")
    with (args.output / "manifest.json").open("x") as target:
        json.dump(dict(PROVENANCE, schema_version=SCHEMA, experts=loader.routes,
                       producer="inkleberry-small-cuda-projections-fixture" if cuda else "inkleberry-small-cpu-fixture", mode="cached", dtype="float32", profile=args.profile, layer_cut=args.layer_cut),
                  target, indent=2)
        target.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "verified", "library", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--trace-cases", type=Path)
    parser.add_argument("--profile", default="cpu-scalar-fp32-v1")
    parser.add_argument("--cuda-projections", type=Path, help="qualification CUDA projection library")
    parser.add_argument("--cuda-gpu", type=int, default=0)
    parser.add_argument("--expert-ram-mib", type=int)
    parser.add_argument("--layer-cut", type=int, choices=range(6, 49, 6), default=48)
    args = parser.parse_args()
    if args.expert_ram_mib is not None and args.expert_ram_mib < 0:
        parser.error("--expert-ram-mib must be nonnegative")
    run(args)
