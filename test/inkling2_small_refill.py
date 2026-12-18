"""Small CUDA cache scheduling checks with host stand-ins for allocations and launches."""

from collections import Counter, OrderedDict
from contextlib import ExitStack
from types import SimpleNamespace
import math
import unittest
from unittest.mock import Mock, patch

from inkling2_small_lookahead import Lookahead
from inkling2_small_text import (DeviceExperts, EXPERTS, LAYERS, PinnedVictims, ScanBands,
                                 PromptPrefetch, Route, TOP_K, expert_traffic)


class RefillTest(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.free = 8 << 20
        self.serial = 0
        self.resident = set()
        self.alter = False
        lib = Mock()
        # Mock otherwise fabricates optional CUDA symbols on first lookup.
        del lib.ifn_small_cuda_dense_rows, lib.ifn_small_cuda_maya_tc_picks
        del lib.ifn_small_cuda_scan_upload
        lib.ifn_small_cuda_cache_info.side_effect = self.info
        lib.ifn_small_cuda_cache_upload.side_effect = self.allocate
        lib.ifn_small_cuda_route_update.side_effect = self.update
        lib.ifn_small_cuda_route_group.side_effect = self.launch
        self.gpu = Mock(lib=lib, gpu=0)
        self.gpu.factors.return_value = (0, 0)
        self.cache = DeviceExperts(self.gpu, 32, 0, stack, device_route=True, refill_group=True)
        self.loader = SimpleNamespace(expert_ram=None, expert=self.expert,
                                      shards=SimpleNamespace(extent=lambda *args: (None, 0, 1)))

    def info(self, gpu, out):
        out._obj.value = self.free

    def allocate(self, gpu, pointers, sizes, count, out):
        self.serial += 1
        out._obj.value = 100 * self.serial

    def update(self, work, layer, expert, descriptor):
        if descriptor:
            self.resident.add(expert)
        else:
            self.resident.remove(expert)

    def launch(self, work, layer, weights, bias, source, route, logits, output):
        target = route._obj
        for i in range(TOP_K):
            target.ids[i] = i
            target.coefficients[i] = 1
            if i not in self.resident:
                target.missing |= 1 << i
        if not target.missing and self.alter:
            target.coefficients[0] = 0

    @staticmethod
    def expert(layer, expert, views):
        for view in views:
            view.weight_bytes = view.scale_bytes = 1

    def select(self, post=None):
        grouped = [0]
        route = Route()
        self.cache.select(self.loader, 0, None, None, None, None, route.ids,
                          route.coefficients, None, grouped, post)
        return grouped[0]

    def test_prompt_groups_by_expert_and_preserves_lru_order(self):
        def select(work, layer, weights, bias, source, routes, count):
            for row, route in enumerate(routes):
                route.ids[:] = range(row, row + TOP_K)
        self.gpu.lib.ifn_small_cuda_prompt_routes.side_effect = select
        self.cache.budget = 36
        self.cache.prompt(self.loader, 0, None, None, None, 2)
        order = self.gpu.lib.ifn_small_cuda_prompt_project.call_args.args[2]
        self.assertEqual(list(order), [0, 1, 8, 2, 9, 3, 10, 4, 11, 5, 12, 6, 13, 7, 14, 15])
        self.assertEqual((self.cache.misses, self.cache.hits), (9, 7))
        self.assertEqual(list(self.cache.entries), [(0, i) for i in range(9)])
        self.gpu.lib.ifn_small_cuda_prompt_project.reset_mock()
        with self.assertRaisesRegex(RuntimeError, "evicted"):
            self.cache.prompt(self.loader, 0, None, None, None, 3)
        self.gpu.lib.ifn_small_cuda_prompt_project.assert_not_called()

    def test_scalar_transition_preserves_local_slots_and_relative_recency(self):
        cache = self.cache
        keys = [(23, 0), (24, 1), (0, 2), (25, 3)]
        cache.budget = 16
        for key in keys:
            cache.access(self.loader, *key)
        original = dict(cache.entries)
        for gpu, order in [(1, keys[::2] + keys[1::2]), (0, keys[1::2] + keys[::2])]:
            self.gpu.gpu = gpu
            cache.prefer_decode_layers(24)
            self.assertEqual(list(cache.entries), order)
            self.assertEqual(dict(cache.entries), original)
            self.assertEqual((cache.resident, cache.evictions, cache.uploaded), (16, 0, 16))
        cache.access(self.loader, 0, 4)
        self.assertNotIn((24, 1), cache.entries)
        self.assertIn((23, 0), cache.entries)

    def test_prompt_scan_protects_active_layer_and_fails_closed(self):
        cache = self.cache
        cache.prompt_scan = True
        cache.budget = 12
        for layer, expert in ((0, 0), (1, 1), (2, 2), (2, 3)):
            cache.access(self.loader, layer, expert, prompt=True)
        self.assertEqual(list(cache.entries), [(0, 0), (2, 2), (2, 3)])
        cache.access(self.loader, 2, 4, prompt=True)
        with self.assertRaisesRegex(RuntimeError, "scan layer"):
            cache.access(self.loader, 2, 5, prompt=True)
        self.assertEqual(list(cache.entries), [(2, 2), (2, 3), (2, 4)])
        cache.access(self.loader, 3, 5)
        self.assertEqual(list(cache.entries), [(2, 3), (2, 4), (3, 5)])

    def test_striped_mtp_rank_retains_hot_pinned_slots_only_while_demanded(self):
        cache = self.cache
        cache.prompt_scan = cache.reuse_slots = cache.scan_keep_pinned = True
        cache.scan_keep_rows = 4
        cache.budget = 16
        for i in range(3):
            cache.access(self.loader, 0, i, prompt=True)
        pinned = {(0, 0), (0, 1)}
        cache.rank_scan(0, Counter({0: 4, 1: 3, 2: 4}), pinned)
        self.assertEqual(set(cache.scan_cold), {(0, 1)})
        cache.rank_scan(0, Counter({1: 4}), pinned)
        self.assertEqual(set(cache.scan_cold), {(0, 0), (0, 2)})

    def test_retention_can_use_a_shorter_tail_than_the_projection_window(self):
        cache = self.cache
        picks = list(range(8))*3 + list(range(1, 9))*2
        full = Counter(picks)
        self.assertIs(cache.scan_demand(picks, full), full)
        cache.scan_rank_tail = 5
        self.assertIs(cache.scan_demand(picks, full), full)
        cache.scan_rank_tail = 2
        recent = cache.scan_demand(picks, full)
        self.assertEqual(recent, Counter({e: 2 for e in range(1, 9)}))
        self.assertEqual(full, Counter(picks))
        self.assertEqual(sum(full.values()), 40)

    def test_rank_scan_prefers_pageable_hot_and_reconsiders_unused_entries(self):
        cache = self.cache
        cache.prompt_scan = cache.reuse_slots = True
        cache.scan_keep_rows = 32
        cache.budget = 16
        for i in range(3):
            cache.access(self.loader, 0, i, prompt=True)
        cache.rank_scan(0, Counter({0: 32, 1: 31, 2: 99}), {(0, 2)})
        self.assertEqual(set(cache.scan_cold), {(0, 1), (0, 2)})
        cache.access(self.loader, 1, 3, prompt=True)
        cache.rank_scan(1, Counter({3: 40}), set())
        cache.access(self.loader, 2, 4, prompt=True)
        self.assertNotIn((0, 1), cache.entries)
        self.assertEqual(set(cache.scan_cold), {(0, 2)})
        cache.rank_scan(0, Counter({2: 32}), set())
        self.assertEqual(set(cache.scan_cold), {(0, 0)})
        cache.access(self.loader, 2, 5, prompt=True)
        self.assertFalse(cache.scan_cold)
        self.assertNotIn((0, 0), cache.entries)
        cache.access(self.loader, 2, 6, prompt=True)
        self.assertNotIn((1, 3), cache.entries)
        self.assertEqual(cache.reused, 3)

    def test_format_bands_match_within_ties_only_and_forget_retired_slots(self):
        cache = self.cache
        cache.scan_keep_rows = 32
        cache.scan_bands = ScanBands()
        cache.prompt_scan = True
        for layer, picks in ((1, 32), (40, 63), (2, 0), (41, 500), (3, 224)):
            cache.access(self.loader, layer, layer, prompt=True)
            cache.rank_scan(layer, Counter({layer: picks}), set())
        # MX must retire a colder NV slot before an equal-band MX preference.
        for incoming, victim in ((42, 2), (42, 40), (0, 1)):
            cache.evict(4, scan_layer=incoming)
            self.assertNotIn((victim, victim), cache.entries)
            self.assertEqual(set(cache.entries), set(cache.scan_bands.by_key))
        cache.rank_scan(3, Counter(), set())
        cache.scan_pair = (3, 4)
        with self.assertRaisesRegex(RuntimeError, "scan layer"):
            cache.evict(4, scan_layer=41)
        cache.scan_pair = ()
        cache.evict(4, scan_layer=42)
        self.assertEqual(list(cache.entries), [(41, 41)])
        cache.close()
        self.assertFalse(any(cache.scan_bands.queues))
        self.assertFalse(cache.scan_bands.by_key)

    def test_format_bands_protect_prefetch_and_allow_unranked_fallback(self):
        cache = self.cache
        cache.scan_keep_rows = 32
        cache.scan_bands = ScanBands()
        cache.prompt_scan = True
        for layer in (41, 1, 2):
            cache.access(self.loader, layer, layer, prompt=True)
        for layer in (41, 1):
            cache.rank_scan(layer, Counter(), set())
        cache.scan_pair = (1, 41)
        cache.evict(4, scan_layer=0)
        self.assertNotIn((2, 2), cache.entries)
        cache.scan_pair = ()
        cache.evict(4, scan_layer=0)
        self.assertEqual(list(cache.entries), [(41, 41)])

    def test_rank_scan_protects_active_and_prefetched_layers(self):
        cache = self.cache
        cache.prompt_scan = True
        cache.scan_keep_rows = 8
        cache.budget = 12
        for i in range(3):
            cache.access(self.loader, i, i, prompt=True)
            cache.rank_scan(i, Counter(), set())
        cache.scan_pair = (1, 2)
        with self.assertRaisesRegex(RuntimeError, "scan layer"):
            cache.access(self.loader, 0, 3, prompt=True)
        cache.access(self.loader, 2, 3, prompt=True)
        self.assertEqual(set(cache.scan_cold), {(1, 1), (2, 2)})
        cache.close()
        self.assertFalse(cache.scan_cold)

    def test_scan_format_caps_recycle_only_matching_slots(self):
        cache = self.cache
        cache.prompt_scan = cache.reuse_slots = True
        cache.budget = 16
        cache.scan_mx_percent = 50

        def expert(layer, index, views):
            self.expert(layer, index, views)
            if layer >= 40:
                views[0].weight_bytes += 4

        self.loader.expert = expert
        for layer, index in ((0, 0), (1, 1), (40, 2), (2, 3), (41, 4)):
            cache.access(self.loader, layer, index, prompt=True)
        self.assertEqual(list(cache.entries), [(0, 0), (2, 3), (41, 4)])
        self.assertEqual(cache.scan_bytes, [8, 8])
        self.assertEqual((cache.reused, cache.resident, cache.peak), (2, 16, 16))
        self.assertEqual([c.args[2] for c in self.gpu.lib.ifn_small_cuda_cache_overwrite.call_args_list],
                         [4, 8])
        with self.assertRaisesRegex(RuntimeError, "scan layer"):
            cache.access(self.loader, 41, 5, prompt=True)
        self.assertEqual(cache.scan_bytes, [8, 8])
        cache.close()
        self.assertEqual(cache.scan_bytes, [0, 0])

    def test_scan_format_protects_lookahead_and_rejects_undersized_pool(self):
        cache = self.cache
        cache.prompt_scan = cache.reuse_slots = True
        cache.budget = 16
        cache.scan_mx_percent = 25
        cache.access(self.loader, 40, 1, prompt=True)
        cache.scan_pair = (40, 41)
        with self.assertRaisesRegex(RuntimeError, "scan layer"):
            cache.access(self.loader, 41, 2, prompt=True)
        self.assertEqual(cache.scan_bytes, [0, 4])
        cache.close()
        cache.scan_mx_percent = 10
        with self.assertRaisesRegex(RuntimeError, "exceeds its scan pool"):
            cache.access(self.loader, 40, 3, prompt=True)
        self.assertFalse(cache.entries)

    def test_scan_holds_both_layers_during_lookahead(self):
        cache = self.cache
        cache.prompt_scan = True
        cache.budget = 12
        for layer in (38, 39, 40):
            cache.access(self.loader, layer, layer, prompt=True)
        cache.scan_pair = (39, 40)
        cache.access(self.loader, 39, 1, prompt=True)
        self.assertEqual(list(cache.entries), [(39, 39), (40, 40), (39, 1)])
        with self.assertRaisesRegex(RuntimeError, "scan layer"):
            cache.access(self.loader, 40, 2, prompt=True)
        cache.scan_pair = ()
        cache.access(self.loader, 40, 2, prompt=True)
        self.assertIn((40, 40), cache.entries)

    def test_prompt_stripes_preserve_slots_and_join_before_reduction(self):
        from concurrent.futures import ThreadPoolExecutor

        def select(work, layer, weights, bias, source, routes, count):
            for i, route in enumerate(routes):
                route.ids[:] = range(i, TOP_K + i)

        lib = self.gpu.lib
        lib.ifn_small_cuda_prompt_routes.side_effect = select
        self.cache.prompt_overlap = True
        with ExitStack() as stack:
            peer = DeviceExperts(Mock(lib=lib, gpu=1), 32, 0, stack, device_route=True)
            peer.projections.factors.return_value = (0, 0)
            self.cache.ep_peer = peer
            self.cache.ep_pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))
            self.loader.expert_ram = SimpleNamespace(
                entries=OrderedDict.fromkeys((0, i) for i in reversed(range(9))), pinned={})
            for _ in range(2):
                self.cache.prompt(self.loader, 0, None, None, None, 2)
            self.assertEqual(list(self.loader.expert_ram.entries), [(0, i) for i in range(9)])
            for device, cache in enumerate((self.cache, peer)):
                self.assertEqual(list(cache.entries), [(0, i) for i in range(device, 9, 2)])
                self.assertEqual(cache.misses + cache.hits, 16)
            flags = lib.ifn_small_cuda_ep_begin.call_args.args[-1]
            self.assertEqual(list(flags[:9]), [i % 2 for i in range(9)])
            self.assertEqual(lib.ifn_small_cuda_ep_join.call_count, 2)
            self.assertIsNone(lib.ifn_small_cuda_prompt_project.call_args.args[2])
            lib.ifn_small_cuda_ep_join.side_effect = RuntimeError("join failed")
            with self.assertRaisesRegex(RuntimeError, "join failed"):
                self.cache.prompt(self.loader, 0, None, None, None, 2)
            self.assertEqual(lib.ifn_small_cuda_prompt_project.call_count, 2)
            self.assertEqual([c.args[0] for c in lib.ifn_small_cuda_prompt_abort.call_args_list],
                             [self.gpu.work, peer.projections.work])

    def test_parallel_scan_replays_last_touch_and_counts_each_lane(self):
        from concurrent.futures import ThreadPoolExecutor

        starts = [2, 1, 0, 2, 0, 1, 0]
        picks = [e for start in starts for e in range(start, start + TOP_K)]
        order = list(reversed(dict.fromkeys(reversed(picks))))

        def select(work, layer, weights, bias, source, routes, count):
            for start, route in zip(starts, routes, strict=True):
                route.ids[:] = range(start, start + TOP_K)

        lib = self.gpu.lib
        lib.ifn_small_cuda_prompt_routes.side_effect = select
        self.cache.prompt_overlap = True
        ram = SimpleNamespace(entries=OrderedDict.fromkeys((0, i) for i in range(10)), pinned={})
        self.loader.expert_ram = ram
        with ExitStack() as stack:
            peer = DeviceExperts(Mock(lib=lib, gpu=1), 20, 0, stack, device_route=True)
            peer.projections.factors.return_value = (0, 0)
            self.cache.ep_peer = peer
            self.cache.ep_pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))
            for device, cache in enumerate((self.cache, peer)):
                cache.prompt_scan = True
                cache.budget = 20
                cache.access(self.loader, 1, device + 10, prompt=True)
                cache.access(self.loader, 0, device, prompt=True)
            for repeat in (1, 2):
                self.cache.prompt(self.loader, 0, None, None, None, len(starts))
                self.assertEqual(list(ram.entries), [(0, i) for i in order])
                for device, cache in enumerate((self.cache, peer)):
                    self.assertEqual(list(cache.entries), [(0, i) for i in order if i % 2 == device])
                    self.assertEqual((cache.misses, cache.evictions), (6, 1))
                    self.assertEqual(cache.hits, repeat * len(picks) // 2 - 4)

    def test_striped_scan_drains_both_devices_on_copy_failure(self):
        from concurrent.futures import ThreadPoolExecutor

        lib = self.gpu.lib
        lib.ifn_small_cuda_ep_picks.return_value = list(range(8)) * 2
        self.loader.expert_ram = SimpleNamespace(
            entries=OrderedDict.fromkeys((0, i) for i in range(8)), pinned={})
        self.cache.prompt_overlap = True
        with ExitStack() as stack:
            peer = DeviceExperts(Mock(lib=lib, gpu=1), 16, 0, stack, device_route=True)
            peer.projections.factors.return_value = (0, 0)
            pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))
            for device, cache in enumerate((self.cache, peer)):
                cache.budget = 16
                cache.prompt_scan = cache.reuse_slots = True
                cache.access(self.loader, 1, 10 + device, prompt=True)
            self.cache.bind_stripe(peer, pool)
            lib.ifn_small_cuda_scan_overwrite.side_effect = RuntimeError("DMA failed")
            with self.assertRaisesRegex(RuntimeError, "DMA failed"):
                self.cache.prompt(self.loader, 0, None, None, None, 2)
            self.assertEqual(lib.ifn_small_cuda_scan_overwrite.call_count, 2)
            self.assertCountEqual([c.args[0] for c in lib.ifn_small_cuda_scan_drain.call_args_list],
                                  [self.gpu.work, peer.projections.work])
            lib.ifn_small_cuda_ep_join.assert_not_called()
            self.assertEqual(lib.ifn_small_cuda_prompt_abort.call_count, 2)

    def test_fresh_scan_dma_failure_never_publishes_and_retry_drains(self):
        from concurrent.futures import ThreadPoolExecutor

        lib = self.gpu.lib
        lib.ifn_small_cuda_scan_upload = Mock(side_effect=RuntimeError("fresh DMA failed"))
        self.loader.expert_ram = SimpleNamespace(
            entries=OrderedDict.fromkeys((0, i) for i in range(8)), pinned={})
        self.cache.prompt_scan = True
        with ExitStack() as stack:
            peer = DeviceExperts(Mock(lib=lib, gpu=1), 32, 0, stack, device_route=True)
            peer.projections.factors.return_value = (0, 0)
            self.cache.bind_stripe(peer, stack.enter_context(ThreadPoolExecutor(max_workers=1)))
            with self.assertRaisesRegex(RuntimeError, "fresh DMA failed"):
                self.cache.stage_stripes(self.loader, 0, [self.cache, peer], range(8))
            self.assertFalse(self.resident)
            self.assertFalse(self.cache.entries or peer.entries)
            self.assertEqual(lib.ifn_small_cuda_scan_drain.call_count, 2)

            def upload(work, size, chunks, sizes, count, out):
                self.assertEqual(size, sum(sizes))
                self.allocate(work, chunks, sizes, count, out)

            lib.ifn_small_cuda_scan_upload.side_effect = upload
            self.cache.stage_stripes(self.loader, 0, [self.cache, peer], range(8))
            self.assertEqual(self.resident, set(range(8)))
            self.assertEqual(lib.ifn_small_cuda_scan_drain.call_count, 4)
            lib.ifn_small_cuda_cache_upload.assert_not_called()
            self.cache.access(self.loader, 1, 10, prompt=True)
            lib.ifn_small_cuda_cache_upload.assert_called_once()

    def test_staged_scan_bypasses_pinned_sources_and_reuses_retired_slots(self):
        from concurrent.futures import ThreadPoolExecutor

        lib = self.gpu.lib
        ram = self.loader.expert_ram = SimpleNamespace(
            entries=OrderedDict.fromkeys((layer, i) for layer in (0, 1) for i in range(layer * 8, layer * 8 + 8)),
            pinned={(0, 0), (0, 1)})
        self.cache.prompt_scan = self.cache.reuse_slots = True
        self.cache.budget = 16

        def upload(work, size, chunks, sizes, count, out):
            if not out._obj.value:
                self.allocate(work, chunks, sizes, count, out)

        with ExitStack() as stack:
            peer = DeviceExperts(Mock(lib=lib, gpu=1), 16, 0, stack, device_route=True)
            peer.projections.factors.return_value = (0, 0)
            peer.prompt_scan = peer.reuse_slots = True
            with self.assertRaisesRegex(RuntimeError, "requires CUDA scan DMA"):
                self.cache.enable_scan_staging()
            lib.ifn_small_cuda_scan_upload = Mock(side_effect=upload)
            lib.ifn_small_cuda_scan_staged = Mock(side_effect=upload)
            self.cache.bind_stripe(peer, stack.enter_context(ThreadPoolExecutor(max_workers=1)))
            for cache in [self.cache, peer]:
                cache.enable_scan_staging()
            self.cache.stage_stripes(self.loader, 0, [self.cache, peer], range(8))
            self.assertEqual(lib.ifn_small_cuda_scan_upload.call_count, len(ram.pinned))
            self.assertEqual(lib.ifn_small_cuda_scan_staged.call_count, 6)
            self.cache.stage_stripes(self.loader, 1, [self.cache, peer], range(8, 16))
            self.assertEqual(lib.ifn_small_cuda_scan_staged.call_count, 14)
            self.assertEqual(self.serial, 8)
            for cache in [self.cache, peer]:
                report = cache.report()
                self.assertEqual(report["staged_upload_bytes"], 28)
                self.assertEqual(report["pinned_upload_bytes"], 4)
                self.assertEqual(report["expert_upload_bytes"], 32)
            self.assertEqual(lib.ifn_small_cuda_scan_drain.call_count, 4)

    def test_partial_scan_reads_first_occurrences_before_lending_views(self):
        from concurrent.futures import ThreadPoolExecutor

        lib = self.gpu.lib
        picks = list(range(2, 10)) + list(range(8))
        lib.ifn_small_cuda_ep_picks.return_value = picks
        ram = self.loader.expert_ram = SimpleNamespace(
            entries=OrderedDict.fromkeys((0, i) for i in (0, 2, 5)), pinned={}, reader=True,
            banks=Mock(), window=Mock(return_value=ExitStack()))
        ram.banks.side_effect = lambda key, _: ram.entries.setdefault(key)
        def resolve(layer, i, views):
            ram.banks((layer, i), None)
            self.expert(layer, i, views)

        self.loader.expert = resolve
        self.loader.prefetch = Mock()
        self.cache.prompt_overlap = self.cache.prompt_scan = True
        with ExitStack() as stack:
            peer = DeviceExperts(Mock(lib=lib, gpu=1), 32, 0, stack, device_route=True)
            peer.projections.factors.return_value = (0, 0)
            self.cache.bind_stripe(peer, stack.enter_context(ThreadPoolExecutor(max_workers=1)))
            with patch.object(self.cache, "stage_stripes", wraps=self.cache.stage_stripes) as stage:
                self.cache.prompt(self.loader, 0, None, None, None, 2)
                stage.assert_called_once()
                counts = stage.call_args.args[3]
                self.loader.prefetch.observe.assert_called_once_with(0, counts)
                self.assertIs(self.loader.prefetch.observe.call_args.args[1], counts)
                self.assertEqual(list(counts), list(dict.fromkeys(picks)))
                self.assertEqual(counts, Counter(picks))
                self.assertEqual(self.cache.hits + peer.hits, 6)
            calls = [c.args[0] for c in ram.banks.call_args_list]
            self.assertEqual(calls[:7], [(0, i) for i in (3, 4, 6, 7, 8, 9, 1)])
            self.assertCountEqual(calls, [(0, i) for i in range(10)])
            self.assertEqual(list(ram.entries), [(0, i) for i in (8, 9, *range(8))])

    def test_legacy_stripe_order_checked_before_issue(self):
        lib = self.gpu.lib
        self.cache.prompt_overlap = True
        del lib.ifn_small_cuda_ep_picks
        with ExitStack() as stack:
            peer = DeviceExperts(Mock(lib=lib, gpu=1), 32, 0, stack, device_route=True)
            self.cache.bind_stripe(peer)
            # Zero-filled IDs violate strict ascending order.
            with self.assertRaisesRegex(RuntimeError, "Invalid Small prompt route"):
                self.cache.prompt(self.loader, 0, None, None, None, 2)
            lib.ifn_small_cuda_ep_begin.assert_not_called()

    def test_local_cohort_dispatch_and_abort(self):
        def select(work, layer, weights, bias, rows, routes, count):
            self.assertEqual(len(routes), count)
            for route in routes:
                route.ids[:] = range(TOP_K)
                route.missing = (1 << TOP_K) - 1 if not self.resident else 0

        def run(count, striped=False, temporal=None):
            self.cache.decode_rows(self.loader, 0, None, None, None, count, 37,
                                   striped, False, temporal)

        lib = self.gpu.lib
        self.loader.shared_picks = 0
        lib.ifn_small_cuda_route_group.argtypes = [None] * 8
        lib.ifn_small_cuda_cohort_routes.side_effect = select
        for n in (0, 3, 5, 6, 7, 9):
            with self.assertRaises(ValueError):
                run(n)
        for n in (4, 8):
            with self.assertRaises(ValueError):
                run(n, striped=True)
            with self.assertRaises(ValueError):
                run(n, temporal=object())
        lib.ifn_small_cuda_cohort_routes.assert_not_called()
        lib.ifn_small_cuda_prompt_project.side_effect = RuntimeError("scatter failed")
        with self.assertRaisesRegex(RuntimeError, "scatter failed"):
            run(8)
        lib.ifn_small_cuda_prompt_abort.assert_called_once_with(self.gpu.work)
        lib.ifn_small_cuda_prompt_project.side_effect = None
        run(4)
        run(8)
        self.assertEqual(self.loader.shared_picks, 10 * TOP_K)
        self.assertEqual(self.cache.misses, TOP_K)
        self.assertEqual(lib.ifn_small_cuda_prompt_project.call_args.args[-1], 8)

    def test_pair_residency_tracks_recycling_and_layer_ownership(self):
        cache = self.cache
        cache.enable_solo_stripe()
        cache.reuse_slots = True
        mask = cache.pair_residency(0)
        for expert in range(TOP_K):
            cache.access(self.loader, 0, expert)
        cache.access(self.loader, 1, TOP_K)
        self.assertIs(mask, cache.pair_residency(0))
        self.assertEqual(cache.reused, 1)
        self.assertEqual(list(mask[:TOP_K+1]), [0]+[1]*(TOP_K-1)+[0])
        self.assertEqual(cache.pair_residency(1)[TOP_K], 1)
        cache.close()
        self.assertFalse(any(mask))
        self.assertFalse(any(cache.pair_residency(1)))

    def test_pair_residency_without_live_directory_uses_snapshot(self):
        cache = self.cache
        cache.access(self.loader, 1, 7)
        snapshot = cache.pair_residency(1)
        self.assertEqual(sum(snapshot), 1)
        self.assertEqual(snapshot[7], 1)
        self.assertFalse(any(cache.pair_residency(0)))
        cache.close()
        self.assertEqual(snapshot[7], 1)
        self.assertFalse(any(cache.pair_residency(1)))

    def test_striped_decode_completion_and_failed_return(self):
        def select(work, peer, layer, weights, bias, rows, routes, *unused):
            for route in routes:
                route.ids[:] = range(TOP_K)

        lib = self.gpu.lib
        lib.ifn_small_cuda_solo_stripe.side_effect = select
        lib.ifn_small_cuda_pair_stripe.side_effect = select
        lane = Mock()
        self.loader.shared_picks = self.loader.remote_picks = 0
        with ExitStack() as stack:
            peer = DeviceExperts(Mock(lib=lib, gpu=1), 32, 0, stack, device_route=True)
            peer.projections.factors.return_value = (0, 0)
            self.cache.bind_stripe(peer)
            peer.enable_solo_stripe()

            def run(count, temporal=None):
                self.cache.decode_rows(self.loader, 0, None, None, None, count, 37,
                                       True, False, temporal)

            finish = lib.ifn_small_cuda_finish_stripes
            run(1, (lane, 17, 64))
            finish.assert_called_once_with(self.gpu.work, peer.projections.work, 0, 37, 1,
                                           lane.lib.ifn_small_cuda_mlp_post, lane.sequence, 64, 17)
            finish.side_effect = RuntimeError("join failed")
            with self.assertRaisesRegex(RuntimeError, "join failed"):
                run(2)
            self.assertEqual([c.args[0] for c in lib.ifn_small_cuda_prompt_abort.call_args_list],
                             [self.gpu.work, peer.projections.work])
            finish.side_effect = None
            run(2)
            self.assertIs(lib.ifn_small_cuda_pair_stripe.call_args.args[-1], peer.live[0])
            self.assertEqual(list(peer.live[0][:TOP_K]), [i % 2 for i in range(TOP_K)])
            finish.assert_called_with(self.gpu.work, peer.projections.work, 0, 37, 2,
                                      None, None, 0, None)
            lib.ifn_small_cuda_ep_join.assert_not_called()
            lib.ifn_small_cuda_prompt_project.assert_not_called()
            lib.ifn_small_cuda_prompt_project_post.assert_not_called()
            del lib.ifn_small_cuda_finish_stripes
            self.cache.bind_stripe(peer)
            run(2)
            lib.ifn_small_cuda_ep_join.assert_called_once_with(self.gpu.work, peer.projections.work)
            lib.ifn_small_cuda_prompt_project.assert_called_once_with(self.gpu.work, 0, None, 37, 2)

    def test_native_stripe_selection_and_abort(self):
        lib = self.gpu.lib
        self.cache.prompt_overlap = True
        with ExitStack() as stack:
            peer = DeviceExperts(Mock(lib=lib, gpu=1), 32, 0, stack, device_route=True)
            peer.projections.factors.return_value = (0, 0)
            self.cache.bind_stripe(peer)
            lib.ifn_small_cuda_ep_picks.return_value = list(range(8)) + list(range(1, 9))
            self.cache.prompt(self.loader, 0, None, None, None, 2)
            lib.ifn_small_cuda_ep_picks.assert_called_once_with(self.gpu.work, 0, 2)
            self.assertEqual((self.cache.misses, self.cache.hits, peer.misses, peer.hits), (5, 3, 4, 4))
            lib.ifn_small_cuda_ep_picks.return_value = None
            with self.assertRaisesRegex(RuntimeError, "Missing Small prompt selection"):
                self.cache.prompt(self.loader, 0, None, None, None, 2)
            self.assertEqual(lib.ifn_small_cuda_ep_join.call_count, 1)
            self.assertEqual([c.args[0] for c in lib.ifn_small_cuda_prompt_abort.call_args_list],
                             [self.gpu.work, peer.projections.work])

    def test_prompt_post_borrows_current_lane_and_aborts_on_error(self):
        def select(work, layer, weights, bias, source, routes, count):
            for route in routes:
                route.ids[:] = range(TOP_K)

        self.cache.prompt_overlap = True
        lib = self.gpu.lib
        lib.ifn_small_cuda_prompt_overlap.side_effect = select
        finish = lib.ifn_small_cuda_prompt_project_post
        for position in (0, 64):
            lane = Mock()
            self.cache.prompt(self.loader, 0, None, None, None, 2, (lane, 17, position))
            self.assertEqual(finish.call_args.args[5:],
                             (lane.lib.ifn_small_cuda_mlp_post, lane.sequence, position, 17))
        finish.side_effect = RuntimeError("post failed")
        with self.assertRaisesRegex(RuntimeError, "post failed"):
            self.cache.prompt(self.loader, 0, None, None, None, 2, (lane, 17, 66))
        lib.ifn_small_cuda_prompt_abort.assert_called_once_with(self.gpu.work)
        lib.ifn_small_cuda_prompt_project.assert_not_called()

    def test_prompt_timing_separates_nested_copy_and_resident_replay(self):
        def select(work, layer, weights, bias, source, routes, count):
            for route in routes:
                route.ids[:] = range(TOP_K)

        self.gpu.lib.ifn_small_cuda_prompt_routes.side_effect = select
        start = [self.cache.report()]
        with (patch("inkling2_small_text.time.monotonic_ns", side_effect=range(24)),
              patch("inkling2_small_text.time.perf_counter_ns", side_effect=range(16))):
            self.cache.prompt(self.loader, 0, None, None, None, 2)
            warm = [self.cache.report()]
            self.cache.prompt(self.loader, 0, None, None, None, 2)
        cold, = expert_traffic(start, warm)
        hot, = expert_traffic(warm, [self.cache.report()])
        for t in (cold, hot):
            self.assertEqual((t["prompt_windows"], t["prompt_route_ns"], t["prompt_project_ns"]), (1, 1, 1))
        self.assertEqual((cold["prompt_load_ns"], hot["prompt_load_ns"]), (8, 0))
        self.assertEqual((cold["prompt_pinned_copy_ns"], cold["prompt_evict_ns"]), (0, 0))
        self.assertEqual((cold["prompt_stage_ns"], cold["prompt_copy_ns"]), (17, 8))
        self.assertEqual((hot["prompt_stage_ns"], hot["prompt_copy_ns"]), (1, 0))

    def test_window_frequency_protects_late_residents_and_counts_once(self):
        def select(work, layer, weights, bias, source, routes, count):
            for route in routes:
                route.ids[:] = range(TOP_K)

        self.gpu.lib.ifn_small_cuda_prompt_routes.side_effect = select
        with ExitStack() as stack:
            cache = DeviceExperts(self.gpu, 32, 0, stack, device_route=True, frequency_cache=True)
            for expert in range(1, 9):
                cache.access(self.loader, 0, expert, prompt=True)
            cache.prompt(self.loader, 0, None, None, None, 3)
            self.assertEqual((cache.hits, cache.misses), (23, 9))
            self.assertEqual(set(cache.entries), {(0, i) for i in range(8)})
            self.assertEqual(cache.frequency.scores[0, 7], 2)
            self.assertEqual(cache.frequency.scores[0, 0], 1)
            cache.record_group(self.loader, [(0, i) for i in range(8)])
            self.assertEqual(cache.frequency.scores[0, 7], 6)
            cache.budget = 28
            cache.evict()
            with self.assertRaisesRegex(RuntimeError, "exceeds device budget"):
                cache.prompt(self.loader, 0, None, None, None, 3)
        self.assertFalse(self.resident)

    def test_frequency_credits_subwindows_without_reuploading(self):
        def select(work, layer, weights, bias, source, routes, count):
            for i, route in enumerate(routes):
                offset = int(64 <= i < 128)
                route.ids[:] = range(offset, offset + TOP_K)

        self.gpu.lib.ifn_small_cuda_prompt_routes.side_effect = select
        with ExitStack() as stack:
            cache = DeviceExperts(self.gpu, 36, 0, stack, device_route=True,
                                  frequency_cache=True, frequency_rows=64)
            cache.prompt(self.loader, 0, None, None, None, 129)
            self.assertEqual((cache.misses, cache.hits), (9, 129 * TOP_K - 9))
            self.assertEqual(self.serial, 9)
            self.assertEqual(cache.frequency.touches, 3 * TOP_K)
            self.assertEqual([cache.frequency.scores[0, i] for i in range(9)],
                             [2] + [3] * 7 + [1])
            self.assertEqual(self.gpu.lib.ifn_small_cuda_prompt_project.call_count, 1)
        self.assertFalse(self.resident)

    def test_prefill_only_frequency_returns_to_lru_for_scalar_access(self):
        with ExitStack() as stack:
            cache = DeviceExperts(self.gpu, 8, 0, stack, frequency_cache=True, prefill_only=True)
            for i in (0, 0, 0, 1):
                cache.access(self.loader, 0, i)
            cache.access(self.loader, 0, 2, prompt=True, held={(0, 2)})
            self.assertEqual(list(cache.entries), [(0, 0), (0, 2)])
            cache.access(self.loader, 0, 3)
            self.assertEqual(list(cache.entries), [(0, 2), (0, 3)])
            self.assertEqual(cache.frequency.scores[0, 0], 12)
        self.assertFalse(any(cache.frequency.queues))

    def test_frequency_failed_publication_retires_slot(self):
        def fail_publish(work, layer, expert, descriptor):
            if descriptor:
                raise RuntimeError("route update failed")

        self.gpu.lib.ifn_small_cuda_route_update.side_effect = fail_publish
        with self.assertRaisesRegex(RuntimeError, "route update failed"), ExitStack() as stack:
            cache = DeviceExperts(self.gpu, 8, 0, stack, device_route=True, frequency_cache=True)
            cache.access(self.loader, 0, 0)
        self.gpu.lib.ifn_small_cuda_cache_free.assert_called_once_with(0, 100)
        self.assertFalse(any(cache.frequency.queues))
        self.assertFalse(cache.entries)

    def test_frequency_mru_reverses_only_unprotected_ties(self):
        with ExitStack() as stack:
            with self.assertRaises(ValueError):
                DeviceExperts(self.gpu, 16, 0, stack, frequency_mru=True)
            cache = DeviceExperts(self.gpu, 16, 0, stack, frequency_cache=True, frequency_mru=True)
            for i in (0, 1, 2, 3, 3):
                cache.access(self.loader, 0, i, prompt=True)
            # Slot 3 has higher score, slot 2 is held. Evict slot 1.
            cache.access(self.loader, 0, 4, prompt=True, held={(0, 2), (0, 4)})
            self.assertEqual(list(cache.entries), [(0, i) for i in (0, 2, 3, 4)])
            # Ungrouped accesses must still evict the oldest tied slot.
            cache.access(self.loader, 0, 5)
            self.assertEqual(list(cache.entries), [(0, i) for i in (2, 3, 4, 5)])
            with self.assertRaisesRegex(RuntimeError, "working set"):
                cache.access(self.loader, 0, 6, prompt=True, held=set(cache.entries))
            self.assertEqual(cache.resident, 16)

    def test_frequency_mru_limits_cyclic_eviction(self):
        def replay(newest):
            with ExitStack() as stack:
                cache = DeviceExperts(self.gpu, 28, 0, stack, frequency_cache=True,
                                      frequency_mru=newest)
                for _ in range(3):
                    for layer in range(4):
                        held = {(layer, 0), (layer, 1)}
                        for expert in range(2):
                            cache.access(self.loader, layer, expert, prompt=True, held=held)
                        self.assertTrue(held.issubset(cache.entries))
                return cache.misses
        self.assertLess(replay(True), replay(False))

    def test_reset_preserves_device_slots_and_forgets_evicted_popularity(self):
        with ExitStack() as stack:
            cache = DeviceExperts(self.gpu, 8, 0, stack, frequency_cache=True, frequency_mru=True)
            for i in [0, 0, 1, 2, 0]:
                cache.access(self.loader, 0, i)
            slots = list(cache.entries.items())
            self.assertEqual(list(cache.entries), [(0, 2), (0, 0)])
            self.assertIn((0, 1), cache.frequency.scores)
            cache.frequency.reset(cache.entries)
            self.assertEqual(list(cache.entries.items()), slots)
            self.assertEqual(list(cache.frequency.queues[0]), list(cache.entries))
            self.assertFalse(any(cache.frequency.queues[1:]) or cache.frequency.scores)
            before = cache.uploaded
            cache.access(self.loader, 0, 2)
            self.assertEqual(cache.uploaded, before)
            cache.access(self.loader, 0, 1)
            self.assertEqual(cache.frequency.scores[0, 1], 4)
            self.assertNotIn((0, 0), cache.entries)

    def test_frequency_aging_and_slot_cleanup(self):
        with ExitStack() as stack:
            for conflict in (dict(slot_window=2), dict(protected_percent=50), dict(prefer_pinned=True)):
                with self.assertRaises(ValueError):
                    DeviceExperts(self.gpu, 8, 0, stack, frequency_cache=True, **conflict)
            cache = DeviceExperts(self.gpu, 8, 0, stack, frequency_cache=True)
            for _ in range(10):
                cache.access(self.loader, 0, 0)
            cache.access(self.loader, 0, 1)
            self.assertEqual(cache.frequency.scores[0, 0], 31)
            cache.frequency.touches = 65536
            cache.access(self.loader, 0, 2)
            self.assertEqual(cache.frequency.scores[0, 0], 15)
            self.assertEqual(set(cache.entries), {(0, 0), (0, 2)})
            cache.access(self.loader, 0, 1)
            self.assertEqual(cache.frequency.scores[0, 1], 6)
        self.assertFalse(any(cache.frequency.queues))

    def test_prompt_tiles_require_routing_and_report_physical_groups(self):
        def counts(work, out):
            out[:] = [8, 8, 120]
        self.gpu.lib.ifn_small_cuda_prompt_counts.side_effect = counts
        with ExitStack() as stack:
            for routed, width in [(False, 2), (True, 3)]:
                with self.assertRaisesRegex(ValueError, "Prompt reuse"):
                    DeviceExperts(self.gpu, 32, 0, stack, device_route=routed, prompt_reuse=width)
            cache = DeviceExperts(self.gpu, 32, 0, stack, device_route=True, prompt_reuse=4)
            self.gpu.lib.ifn_small_cuda_prompt_reuse.assert_called_once_with(self.gpu.work, 4)
            self.assertEqual(cache.report()["prompt_tiles"], dict(single=8, pair=8, quad=120))
            self.assertIsNone(self.cache.report()["prompt_tiles"])
            self.gpu.lib.ifn_small_cuda_prompt_octets.assert_not_called()
            self.gpu.lib.ifn_small_cuda_prompt_octets.side_effect = lambda _, n: setattr(n._obj, "value", 7)
            wide = DeviceExperts(self.gpu, 32, 0, stack, device_route=True, prompt_reuse=8)
            def widths(work, out):
                out[:] = range(1, 9)
            self.gpu.lib.ifn_small_cuda_prompt_widths.side_effect = widths
            self.assertEqual(wide.report()["prompt_tiles"],
                             dict(single=1, pair=2, triple=3, quad=4, five=5, six=6, seven=7, octet=8))
            del self.gpu.lib.ifn_small_cuda_prompt_widths
            self.assertEqual(wide.report()["prompt_tiles"], dict(single=8, pair=8, quad=120, octet=7))

    def test_prompt_overlap_dispatch_and_cleanup(self):
        def select(work, layer, weights, bias, source, routes, count):
            for route in routes:
                route.ids[:] = range(TOP_K)
                route.missing = sum(1 << i for i in route.ids if i not in self.resident)

        lib = self.gpu.lib
        lib.ifn_small_cuda_prompt_overlap.side_effect = select
        lib.ifn_small_cuda_prompt_busy_refills.return_value = 1
        with ExitStack() as stack:
            cache = DeviceExperts(self.gpu, 32, 0, stack, device_route=True, prompt_overlap=True)
            for _ in range(2):  # Entirely missing, then entirely resident.
                cache.prompt(self.loader, 0, None, None, None, 2)
                self.assertIsNotNone(lib.ifn_small_cuda_prompt_project.call_args.args[2])
            self.assertEqual(cache.split_windows, 0)
            cache.evict()
            cache.prompt(self.loader, 0, None, None, None, 2)
            self.assertIsNone(lib.ifn_small_cuda_prompt_project.call_args.args[2])
            self.assertEqual((cache.split_windows, cache.early_picks), (1, 14))
            self.assertEqual(cache.report()["busy_refills"], 1)
            lib.ifn_small_cuda_prompt_abort.assert_not_called()
            cache.evict()
            self.loader.expert = Mock(side_effect=RuntimeError("failed refill"))
            with self.assertRaisesRegex(RuntimeError, "failed refill"):
                cache.prompt(self.loader, 0, None, None, None, 2)
            lib.ifn_small_cuda_prompt_abort.assert_called_once_with(self.gpu.work)
            self.assertEqual(lib.ifn_small_cuda_prompt_project.call_count, 3)

    def test_decode_segments_protect_held_slots_and_restore_after_failure(self):
        with ExitStack() as stack:
            cache = DeviceExperts(self.gpu, 16, 0, stack)
            for key in range(4):
                cache.access(self.loader, 0, key)
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                with cache.protect_decode_hits():
                    for key in range(3):
                        cache.access(self.loader, 0, key)
                    self.assertEqual(list(cache.segments.probation), [(0, 3)])
                    cache.access(self.loader, 0, 4, held={(0, 3), (0, 0)})
                    self.assertEqual(list(cache.segments.protected), [(0, 0), (0, 2)])
                    raise RuntimeError("interrupted")
            self.assertIsNone(cache.segments)
            self.assertEqual(list(cache.entries), [(0, 3), (0, 4), (0, 0), (0, 2)])
            cache.access(self.loader, 0, 5)
            self.assertNotIn((0, 3), cache.entries)

    def test_segmented_reuse_protects_hits_and_drains_both_lists(self):
        with ExitStack() as stack:
            cache = DeviceExperts(self.gpu, 16, 0, stack, device_route=True,
                                  reuse_slots=True, slot_window=32, protected_percent=50)
            for key in (0, 0, 1, 1, 2, 3, 4):
                cache.access(self.loader, 0, key)
            self.assertEqual(self.resident, {0, 1, 3, 4})
            self.assertEqual(cache.reused, 1)
            cache.record_group(self.loader, [(0, 0), (0, 3)])
            self.assertEqual(list(cache.segments.protected), [(0, 0), (0, 3)])
            self.assertEqual(list(cache.segments.probation), [(0, 4), (0, 1)])
            self.assertEqual(cache.segments.used, 8)
            cache.access(self.loader, 0, 5)
            self.assertEqual(self.resident, {0, 1, 3, 5})
        self.assertFalse(self.resident or cache.entries or cache.segments.probation
                         or cache.segments.protected or cache.segments.used or cache.resident)

    def test_segmented_demotion_counts_bytes_and_handles_pressure(self):
        def mixed(layer, expert, views):
            self.expert(layer, expert, views)
            if expert == 2:
                views[0].weight_bytes += 4
        self.loader.expert = mixed
        with ExitStack() as stack:
            cache = DeviceExperts(self.gpu, 16, 0, stack, protected_percent=50)
            for key in (0, 1, 2, 0, 1, 2):
                cache.access(self.loader, 0, key)
            self.assertEqual(list(cache.segments.protected), [(0, 2)])
            self.assertEqual(list(cache.segments.probation), [(0, 0), (0, 1)])
            self.free = 1
            self.assertIsNotNone(cache.access(self.loader, 0, 3))
            self.assertFalse(cache.entries or cache.segments.used)
            self.assertEqual(cache.evictions, 3)

    def test_segmented_incompatible_policies(self):
        with ExitStack() as stack:
            for opts in (dict(prefer_pinned=True), dict(refill_group=True)):
                with self.assertRaises(ValueError):
                    DeviceExperts(self.gpu, 16, 0, stack, protected_percent=75, **opts)
            cache = DeviceExperts(self.gpu, 16, 0, stack, protected_percent=75)
            with self.assertRaises(ValueError):
                cache.enable_lookahead(stack)

    def test_decode_team_visible_only_during_parallel_decode(self):
        from concurrent.futures import ThreadPoolExecutor

        self.loader.expert_ram = SimpleNamespace(entries=OrderedDict.fromkeys([(0, 0), (0, 1)]),
                                                pinned=set())
        self.loader.decode_stage = Mock()
        stripe = [SimpleNamespace(access=Mock(return_value=None), scan_dma=False) for _ in range(2)]
        with ThreadPoolExecutor(max_workers=1) as self.cache.ep_pool:
            self.cache.stage_stripes(self.loader, 0, stripe, [0, 1])
            for cache in stripe:
                self.assertFalse(hasattr(cache.access.call_args.args[0], "decode_stage"))
            stripe[1].access.side_effect = RuntimeError("stripe failed")
            with self.assertRaisesRegex(RuntimeError, "stripe failed"):
                self.cache.stage_stripes(self.loader, 0, stripe, [0, 1], held={(0, 0), (0, 1)})
            for cache in stripe:
                self.assertIs(cache.access.call_args.args[0].decode_stage, self.loader.decode_stage)

    def test_paired_staging_owns_two_teams_and_unwinds_on_failure(self):
        from contextlib import contextmanager
        from inkling2_small_text import paired_staging
        events = []

        @contextmanager
        def team(path, cpus):
            events.append(("open", cpus[0]))
            try:
                def upload(device):
                    events.append((device, cpus[0]))
                    if device == 1:
                        raise RuntimeError("transfer failed")
                yield upload
            finally:
                events.append(("close", cpus[0]))

        with patch("inkling2_small_text.decode_staging", team):
            with self.assertRaisesRegex(RuntimeError, "transfer failed"), ExitStack() as stack:
                upload = paired_staging(stack, None, list(range(14)))
                with self.assertRaises(ValueError):
                    upload(-1)
                upload(0)
                upload(1)
        self.assertEqual(events, [("open", 0), ("open", 7), (0, 0), (1, 7),
                                  ("close", 7), ("close", 0)])

    def test_decode_stage_only_for_pageable_decode_misses(self):
        cache = self.cache
        cache.reuse_slots = True
        cache.budget = 12
        self.loader.expert_ram = SimpleNamespace(pinned={(0, 1)}, entries={})
        seen = []

        def refill(gpu, size, chunks, lengths, pointer):
            seen.append((gpu, size, pointer._obj.value))
            if pointer._obj.value is None:
                self.allocate(gpu, chunks, lengths, 4, pointer)
            else:
                self.assertNotIn(0, self.resident)

        self.loader.decode_stage = refill
        cache.access(self.loader, 0, 0, prompt=True)
        cache.access(self.loader, 0, 1)
        cache.access(self.loader, 0, 2)
        cache.access(self.loader, 0, 2)
        cache.access(self.loader, 0, 3)
        self.assertEqual(seen, [(0, 4, None), (0, 4, 100)])
        self.assertEqual((cache.staged_bytes, cache.pinned_uploads, cache.uploaded), (8, 4, 16))
        self.assertEqual(self.resident, {1, 2, 3})

    def test_upload_intervals_exclude_hits_and_match_cumulative_counter(self):
        cache = self.cache
        cache.access(self.loader, 0, 0, prompt=True)
        before = cache.upload_call_ns
        cache.trace_calls = []
        with patch("inkling2_small_text.time.monotonic_ns", side_effect=[10, 17, 22, 38]):
            for expert in (0, 1, 1, 2):
                cache.access(self.loader, 0, expert)
        self.assertEqual(cache.trace_calls, [(10, 17), (22, 38)])
        self.assertEqual(cache.upload_call_ns - before, 23)

    def test_failed_decode_stage_never_publishes_recycled_slot(self):
        cache = self.cache
        cache.reuse_slots = True
        cache.budget = 4
        cache.access(self.loader, 0, 0)
        self.loader.decode_stage = Mock(side_effect=RuntimeError("transfer failed"))
        with self.assertRaisesRegex(RuntimeError, "transfer failed"):
            cache.access(self.loader, 0, 1)
        self.assertFalse(self.resident or cache.entries or cache.staged_bytes)
        self.gpu.lib.ifn_small_cuda_cache_free.assert_called_once_with(0, 100)

    def test_reuse_retires_lru_before_overwrite(self):
        cache = self.cache
        cache.reuse_slots = True
        cache.budget = 8
        cache.access(self.loader, 0, 0)
        cache.access(self.loader, 0, 1)
        cache.access(self.loader, 0, 0)
        def overwrite(gpu, pointer, size, chunks, lengths, count):
            self.assertEqual(self.resident, {0})
            self.assertEqual((gpu, pointer, size, count), (0, 200, 4, 4))
        self.gpu.lib.ifn_small_cuda_cache_overwrite.side_effect = overwrite
        cache.access(self.loader, 0, 2)
        self.assertEqual(list(cache.entries), [(0, 0), (0, 2)])
        self.assertEqual(cache.entries[0, 2][0], 200)
        self.assertEqual(self.resident, {0, 2})
        self.assertEqual((cache.reused, cache.resident, cache.uploaded), (1, 8, 12))
        self.assertEqual((self.serial, cache.hits, cache.evictions), (2, 1, 1))
        self.gpu.lib.ifn_small_cuda_cache_free.assert_not_called()

    def mixed_slots(self, window, count):
        def mixed(layer, expert, views):
            self.expert(layer, expert, views)
            if expert in (0, 1):
                views[0].weight_bytes += 1
        self.loader.expert = mixed
        self.cache.reuse_slots = True
        self.cache.slot_window = window
        self.cache.budget = count * 4 + 2
        for expert in range(count):
            self.cache.access(self.loader, 0, expert)

    def test_frequency_match_crosses_buckets_and_preserves_held_slots(self):
        self.mixed_slots(1, 8)
        with self.cache.prompt_frequency([{k: 16 for k in range(2, 8)}], match_slots=True):
            self.cache.access(self.loader, 0, 8, held={(0, 2)})
            self.assertEqual(self.cache.reused, 1)
            self.assertNotIn((0, 3), self.cache.entries)
            self.assertEqual(list(self.cache.frequency.queues[0]), [(0, 0), (0, 1)])
            self.assertIn((0, 2), self.cache.frequency.queues[4])
            self.assertEqual(self.cache.frequency.scores[0, 3], 4)
            self.cache.access(self.loader, 0, 3)
            self.assertEqual(self.cache.frequency.scores[0, 3], 8)
        self.assertIsNone(self.cache.frequency)

    def test_frequency_match_bound_and_fallback(self):
        self.mixed_slots(1, 34)
        with self.cache.prompt_frequency([{}], match_slots=True):
            self.cache.access(self.loader, 0, 34, held={(0, i) for i in range(2, 32)})
            self.assertNotIn((0, 0), self.cache.entries)
            self.assertIn((0, 32), self.cache.entries)
            self.assertEqual(self.cache.reused, 0)
            with self.assertRaisesRegex(RuntimeError, "working set"):
                self.cache.evict(4, held=set(self.cache.entries))

    def test_decode_match_skips_held_and_protected_slots(self):
        self.mixed_slots(1, 8)
        with self.cache.protect_decode_hits(match_slots=True):
            self.cache.access(self.loader, 0, 3)
            self.cache.access(self.loader, 0, 8, held={(0, 2)})
            self.assertEqual(list(self.cache.segments.probation), [(0, i) for i in (0, 1, 2, 5, 6, 7, 8)])
            self.assertEqual(list(self.cache.segments.protected), [(0, 3)])
            self.assertEqual(self.cache.reused, 1)
        self.assertIsNone(self.cache.segments)
        self.assertEqual(self.cache.slot_window, 1)

    def test_decode_match_stops_after_32_and_falls_back_to_oldest(self):
        self.mixed_slots(1, 34)
        with self.cache.protect_decode_hits(match_slots=True):
            self.cache.access(self.loader, 0, 34, held={(0, i) for i in range(2, 32)})
            self.assertNotIn((0, 0), self.cache.entries)
            self.assertIn((0, 32), self.cache.entries)
            self.assertEqual(self.cache.reused, 0)

    def test_window_retires_first_matching_slot_without_reordering_survivors(self):
        self.mixed_slots(3, 11)
        def overwrite(gpu, pointer, size, chunks, lengths, count):
            self.assertEqual(self.resident, set(range(11)) - {2})
            self.assertEqual((pointer, size), (300, 4))
        self.gpu.lib.ifn_small_cuda_cache_overwrite.side_effect = overwrite
        self.cache.access(self.loader, 0, 11)
        self.assertEqual(list(self.cache.entries), [(0, i) for i in range(12) if i != 2])
        self.assertEqual(self.cache.report()["slot_window"], 3)
        self.assertEqual((self.cache.reused, self.cache.resident, self.serial), (1, 46, 11))

    def test_window_stops_before_match_and_falls_back_to_oldest(self):
        self.mixed_slots(2, 11)
        self.cache.access(self.loader, 0, 11)
        self.assertEqual(self.resident, set(range(1, 12)))
        self.assertEqual((self.cache.reused, self.cache.resident, self.serial), (0, 45, 12))

    def test_window_never_picks_a_slot_from_partial_refill(self):
        self.mixed_slots(64, 9)
        self.cache.access(self.loader, 0, 9)
        self.assertEqual(self.resident, set(range(1, 10)))
        self.assertEqual((self.cache.reused, self.cache.resident, self.serial), (0, 37, 10))

    def pinned_slots(self, count, ids):
        self.cache.reuse_slots = True
        self.cache.budget = count * 4
        self.cache.victims = PinnedVictims()
        self.loader.expert_ram = SimpleNamespace(entries=OrderedDict(), pinned={(0, i) for i in ids})
        for i in range(count):
            self.cache.access(self.loader, 0, i)

    def test_pinned_victim_reuses_exact_size_and_cleans_up(self):
        self.pinned_slots(16, [2, 3])
        self.loader.expert_ram.pinned.remove((0, 2))
        self.cache.access(self.loader, 0, 16)
        self.assertEqual(self.cache.entries[0, 16][0], 400)
        self.assertEqual(self.resident, set(range(17)) - {3})
        self.assertEqual(self.cache.report()["pinned_victims"], 1)
        self.cache.close()
        self.assertFalse(self.cache.victims.last)
        self.assertFalse(any(self.cache.victims.by_size.values()))

    def test_pinned_victim_respects_group_recency(self):
        self.pinned_slots(16, [2, 3])
        self.cache.record_group(self.loader, [(0, 2)] + [(0, i) for i in range(9, 16)])
        self.cache.access(self.loader, 0, 16)
        self.assertEqual(self.resident, set(range(17)) - {3})
        self.cache.access(self.loader, 0, 17)
        self.assertNotIn(0, self.resident)
        self.assertIn(2, self.resident)

    def test_pinned_victim_preserves_partial_refill(self):
        self.pinned_slots(8, [0])
        self.cache.access(self.loader, 0, 8)
        self.assertEqual(self.select(), 1)
        self.assertEqual(self.resident, set(range(8)))

    def test_pinned_victim_checks_relative_age_and_failure_cleanup(self):
        self.pinned_slots(24, [13])
        self.cache.access(self.loader, 0, 24)
        self.assertNotIn(0, self.resident)
        self.assertIn(13, self.resident)
        self.gpu.lib.ifn_small_cuda_cache_overwrite.side_effect = RuntimeError("copy failed")
        with self.assertRaisesRegex(RuntimeError, "copy failed"):
            self.cache.access(self.loader, 0, 25)
        self.assertNotIn(13, self.resident)
        self.assertNotIn((0, 13), self.cache.victims.last)
        self.assertNotIn((0, 25), self.cache.entries)
        self.assertEqual(self.cache.resident, 23 * 4)
        self.gpu.lib.ifn_small_cuda_cache_free.assert_called_once_with(0, 1400)

    def test_phase_bytes_by_expert_format_and_source(self):
        self.loader.expert_ram = SimpleNamespace(entries=OrderedDict(), pinned={(39, 0), (40, 1)})
        before = [self.cache.report()]
        for layer, expert in ((39, 0), (40, 1), (40, 2), (40, 1)):
            self.cache.access(self.loader, layer, expert)
        boundary = [self.cache.report()]
        self.cache.access(self.loader, 39, 3)
        self.cache.access(self.loader, 40, 2)
        pre, = expert_traffic(before, boundary)
        post, = expert_traffic(boundary, [self.cache.report()])
        keys = ("expert_upload_bytes", "pinned_upload_bytes", "mxfp8_upload_bytes", "mxfp8_pinned_upload_bytes")
        self.assertEqual([pre[k] for k in keys], [12, 8, 8, 4])
        self.assertEqual([post[k] for k in keys], [4, 0, 0, 0])

    def test_phase_traffic_partitions_a_warm_request(self):
        self.pinned_slots(16, [2, 3, 16])
        start = [self.cache.report()]
        self.cache.access(self.loader, 0, 16)
        boundary = [self.cache.report()]
        self.cache.access(self.loader, 0, 16)
        self.cache.access(self.loader, 0, 17)
        end = [self.cache.report()]
        prefill, = expert_traffic(start, boundary)
        decode, = expert_traffic(boundary, end)
        self.assertEqual((prefill["pinned_upload_bytes"], decode["pinned_upload_bytes"]), (4, 0))
        self.assertEqual((prefill["pinned_victims"], decode["pinned_victims"]), (1, 1))
        self.assertEqual((prefill["hits"], decode["hits"]), (0, 1))
        for field, value in expert_traffic(start, end)[0].items():
            if field != "gpu":
                self.assertEqual(value, prefill[field] + decode[field])
                self.assertEqual(expert_traffic(end, end)[0][field], 0)
        self.assertEqual(expert_traffic([], []), [])
        for bad in (start, [], [dict(end[0], gpu=1)]):
            with self.assertRaises(ValueError):
                expert_traffic(end, bad)

    def test_pinned_victim_never_borrows_another_size(self):
        policy = PinnedVictims()
        pinned = {1}
        for i in range(12):
            policy.touch(i, 8 if i == 1 else 4, pinned)
        self.assertEqual(policy.choose(0, 4, pinned), 0)
        self.assertEqual(policy.choose(0, 8, pinned), 1)

    def test_reuse_error_leaves_no_descriptor(self):
        cache = self.cache
        cache.reuse_slots = True
        cache.budget = 4
        cache.access(self.loader, 0, 0)
        self.gpu.lib.ifn_small_cuda_cache_overwrite.side_effect = RuntimeError("copy failed")
        with self.assertRaisesRegex(RuntimeError, "copy failed"):
            cache.access(self.loader, 0, 1)
        self.assertFalse(self.resident)
        self.assertFalse(cache.entries)
        self.assertEqual((cache.resident, cache.evictions, cache.reused), (0, 1, 0))
        cache.close()
        self.gpu.lib.ifn_small_cuda_cache_free.assert_called_once_with(0, 100)

    def test_scan_recycle_respects_reserve_and_growth_margin(self):
        cache = self.cache
        cache.reuse_slots = cache.prompt_scan = cache.scan_recycle = True
        cache.reserve = 1 << 20
        cache.access(self.loader, 0, 0)
        self.free = cache.reserve
        cache.access(self.loader, 1, 1, prompt=True)
        self.assertEqual((cache.reused, self.serial, cache.resident), (1, 1, 4))
        self.free -= 1
        self.assertIsNotNone(cache.access(self.loader, 2, 2, prompt=True))
        self.free = cache.reserve + (2 << 20)
        self.assertIsNotNone(cache.access(self.loader, 3, 3, prompt=True))
        self.assertEqual((cache.reused, self.serial, cache.resident), (1, 1, 0))

    def test_scan_margin_unchanged_for_decode_and_default(self):
        cache = self.cache
        cache.reuse_slots = cache.prompt_scan = True
        for prompt in (True, False):
            cache.scan_recycle = not prompt
            self.free = 8 << 20
            cache.access(self.loader, 0, 0)
            self.free = (2 << 20) - 1
            self.assertIsNotNone(cache.access(self.loader, 1, 1, prompt=prompt))
            self.assertEqual((cache.reused, cache.resident), (0, 0))

    def test_reuse_rejects_size_change_or_low_memory(self):
        cache = self.cache
        cache.reuse_slots = True
        cache.budget = 8
        cache.access(self.loader, 0, 0)
        def larger(layer, expert, views):
            self.expert(layer, expert, views)
            views[0].weight_bytes = 2
        self.loader.expert = larger
        cache.access(self.loader, 0, 1)
        self.assertEqual((cache.resident, self.serial), (5, 2))
        self.free = (2 << 20) - 1
        self.assertIsNotNone(cache.access(self.loader, 0, 2))
        self.assertFalse(self.resident)
        self.gpu.lib.ifn_small_cuda_cache_overwrite.assert_not_called()

    def test_decode_overlap_uses_one_route_and_preserves_evicted_hits(self):
        lib = self.gpu.lib
        lib.ifn_small_cuda_decode_overlap.side_effect = self.launch
        with ExitStack() as stack:
            self.cache = DeviceExperts(self.gpu, 32, 0, stack, device_route=True,
                                       prompt_overlap=True, decode_overlap=True)
            self.assertEqual(self.select(), 0)  # all missing
            for expert in range(1, 9):
                self.cache.access(self.loader, 0, expert)
            self.assertEqual(self.select(), 1)
            self.assertEqual(list(self.cache.entries), [(0, i) for i in range(8)])
            self.assertEqual(self.select(), 1)  # all resident
            self.assertEqual((self.cache.split_groups, self.cache.group_hits), (1, 1))
            self.assertEqual(lib.ifn_small_cuda_decode_overlap.call_count, 3)
            lib.ifn_small_cuda_route_group.assert_not_called()
            lib.ifn_small_cuda_prompt_project.assert_called_once_with(self.gpu.work, 0, None, None, 1)
            lib.ifn_small_cuda_prompt_abort.assert_not_called()

    def test_decode_post_dispatch_and_abort(self):
        lib = self.gpu.lib
        sequence = Mock()
        post = (sequence, 123, 17)
        args = (sequence.lib.ifn_small_cuda_mlp_post, sequence.sequence, 17, 123)

        def launch(*params):
            self.assertEqual(params[8:], args)
            self.launch(*params[:8])

        lib.ifn_small_cuda_decode_post.side_effect = launch
        with ExitStack() as stack:
            self.cache = DeviceExperts(self.gpu, 32, 0, stack, device_route=True,
                                       prompt_overlap=True, decode_overlap=True)
            self.assertEqual(self.select(post), 0)  # all missing, use ordinary convolution
            self.cache.access(self.loader, 0, 0)
            self.assertEqual(self.select(post), 1)  # split, chain only on completion
            self.assertEqual(self.select(post), 1)  # all resident, chain on selection
            lib.ifn_small_cuda_prompt_project_post.assert_called_once_with(
                self.gpu.work, 0, None, None, 1, *args)
            lib.ifn_small_cuda_prompt_project.assert_not_called()
            self.cache.access(self.loader, 0, 8)
            lib.ifn_small_cuda_prompt_project_post.side_effect = RuntimeError("post failed")
            with self.assertRaisesRegex(RuntimeError, "post failed"):
                self.select(post)
            lib.ifn_small_cuda_prompt_abort.assert_called_once_with(self.gpu.work)

    def test_peer_decode_preserves_local_hits_and_drains_failure(self):
        lib = self.gpu.lib
        lib.ifn_small_cuda_decode_overlap.side_effect = self.launch
        with ExitStack() as stack:
            cache = DeviceExperts(self.gpu, 32, 0, stack, device_route=True,
                                  prompt_overlap=True, decode_overlap=True)
            cache.access(self.loader, 0, 0)
            peer = Mock(entries={(0, i) for i in [0, 1, 5]})
            peer.access.return_value = None
            cache.ep_peer = peer
            cache.decode_peer = Mock()
            def select():
                grouped = [0]
                route = Route()
                cache.select(self.loader, 0, None, None, 123, None, route.ids,
                             route.coefficients, None, grouped)
                return grouped[0]
            self.assertEqual(select(), 1)
            self.assertEqual(cache.decode_peer.call_args.args[-1], 0b100010)
            self.assertEqual(self.resident, {0, 2, 3, 4, 6, 7})
            self.assertEqual([call.args[-1] for call in peer.access.call_args_list], [1, 5])
            self.assertEqual((cache.peer_groups, cache.peer_rows), (1, 2))
            cache.decode_peer.side_effect = RuntimeError("remote failure")
            with self.assertRaisesRegex(RuntimeError, "remote failure"):
                select()
            lib.ifn_small_cuda_prompt_abort.assert_called_once_with(self.gpu.work)
            self.assertEqual(lib.ifn_small_cuda_prompt_project.call_count, 1)

    def test_local_frequency_only_seeds_owned_layers(self):
        demand = [{0: 64} for _ in range(48)]
        for stage in (0, 1):
            with self.cache.local_frequency(demand, 24, stage):
                scores = self.cache.frequency
                self.assertTrue(scores.match_slots)
                self.assertEqual(scores.scores, {(layer, 0): 8 for layer in range(24*stage, 24*stage+24)})
            self.assertIsNone(self.cache.frequency)
        self.assertEqual(demand, [{0: 64}]*48)

    def test_prompt_frequency_reuses_only_expert_identities(self):
        cache = self.cache
        demand = [{e: 1 + layer * EXPERTS + e for e in range(EXPERTS)} for layer in range(LAYERS)]
        with cache.prompt_frequency(demand):
            scores = cache.frequency.scores
            self.assertEqual(scores, {(layer, e): 4 * min(7, math.isqrt(n) // 4)
                                      for layer, row in enumerate(demand) for e, n in row.items()})
            first = next(iter(scores))
        with cache.prompt_frequency([{0: 1024}]):
            self.assertIs(next(iter(cache.frequency.scores)), first)
            self.assertEqual(cache.frequency.scores, {(0, 0): 28})
            self.assertEqual(scores[first], 0)

    def test_prompt_frequency_survives_eviction_but_not_pair_exit(self):
        cache = self.cache
        for e in range(8):
            cache.access(self.loader, 0, e)
        with self.assertRaisesRegex(RuntimeError, "aborted"):
            with cache.prompt_frequency([{0: 1600, 1: 16, 8: 64}]):
                counts = cache.frequency
                self.assertEqual(counts.scores, {(0, 0): 28, (0, 1): 4, (0, 8): 8})
                cache.access(self.loader, 0, 8)
                self.assertNotIn((0, 2), cache.entries)
                self.assertEqual(counts.scores[0, 8], 12)
                cache.access(self.loader, 0, 0)
                self.assertEqual(counts.scores[0, 0], 31)
                for e in range(9, 16):
                    cache.access(self.loader, 0, e)
                self.assertNotIn((0, 1), cache.entries)
                cache.access(self.loader, 0, 1)
                self.assertEqual(counts.scores[0, 1], 8)
                raise RuntimeError("aborted")
        self.assertIsNone(cache.frequency)
        self.assertEqual(len(cache.entries), 8)
        self.assertEqual(next(reversed(cache.entries)), (0, 0))
        with cache.prompt_frequency([{}]):
            self.assertFalse(cache.frequency.scores)
            self.assertEqual(list(cache.frequency.queues[0]), list(cache.entries))
            with self.assertRaisesRegex(ValueError, "Incompatible"):
                with cache.protect_decode_hits():
                    self.fail("mixed two eviction policies")

    def test_solo_decode_protection_uses_actual_starting_bytes(self):
        for expert in range(5):
            self.cache.access(self.loader, 0, expert)
        with self.cache.protect_decode_hits(95):
            self.assertEqual(self.cache.segments.limit, 19)
            for expert in range(5):
                self.cache.access(self.loader, 0, expert)
            self.assertEqual(self.cache.segments.used, 16)
            self.assertEqual(list(self.cache.segments.probation), [(0, 0)])
        self.assertIsNone(self.cache.segments)
        for percent in (0, 100):
            with self.assertRaisesRegex(ValueError, "fraction"):
                with self.cache.protect_decode_hits(percent):
                    self.fail("invalid segment created")

    def test_segmented_refill_holds_entire_selection(self):
        # Only one probationary slot remains. After the first miss it
        # belongs to this selection, so the next miss must evict a hot slot.
        for expert in range(7, 15):
            self.cache.access(self.loader, 0, expert)
        with self.cache.protect_decode_hits():
            for expert in range(7, 14):
                self.cache.access(self.loader, 0, expert)
            self.assertEqual(len(self.cache.segments.probation), 1)
            self.assertEqual(self.select(), 1)
            self.assertEqual(self.resident, set(range(TOP_K)))
            self.assertEqual(self.cache.misses, 15)
        self.assertIsNone(self.cache.segments)

    def test_decode_frequency_refill_keeps_low_score_picks(self):
        lib = self.gpu.lib
        lib.ifn_small_cuda_decode_overlap.side_effect = self.launch
        with ExitStack() as stack:
            self.cache = DeviceExperts(self.gpu, 32, 0, stack, device_route=True,
                                       prompt_overlap=True, decode_overlap=True, frequency_cache=True)
            for expert in range(7, 15):
                for _ in range(3):
                    self.cache.access(self.loader, 0, expert)
            # Newly loaded picks would score below every existing victim.
            self.assertEqual(self.select(), 1)
            self.assertEqual(self.resident, set(range(TOP_K)))
            self.assertEqual(self.cache.frequency.scores[0, 0], 4)
            self.assertEqual(self.cache.frequency.scores[0, 7], 16)

    def test_decode_overlap_drains_on_capacity_and_upload_failure(self):
        lib = self.gpu.lib
        lib.ifn_small_cuda_decode_overlap.side_effect = self.launch
        with ExitStack() as stack:
            self.cache = DeviceExperts(self.gpu, 31, 0, stack, device_route=True,
                                       prompt_overlap=True, decode_overlap=True)
            self.cache.access(self.loader, 0, 0)
            self.assertEqual(self.select(), 0)
            lib.ifn_small_cuda_prompt_abort.assert_called_once_with(self.gpu.work)
            self.cache.budget = 32
            self.loader.expert = Mock(side_effect=RuntimeError("failed refill"))
            with self.assertRaisesRegex(RuntimeError, "failed refill"):
                self.select()
            self.assertEqual(lib.ifn_small_cuda_prompt_abort.call_count, 2)
            lib.ifn_small_cuda_prompt_project.assert_not_called()
            self.assertEqual(self.cache.split_groups, 0)

    def test_refill_rechecks_late_hits_after_eviction(self):
        for expert in range(1, 9):
            self.cache.access(self.loader, 0, expert)
        self.assertEqual(self.select(), 1)
        self.assertEqual(self.resident, set(range(8)))
        self.assertEqual((self.cache.misses, self.cache.hits, self.cache.evictions), (16, 0, 8))
        self.assertEqual(self.select(), 1)
        self.assertEqual((self.cache.hits, self.cache.refilled, self.cache.group_hits), (8, 1, 1))
        self.assertEqual(self.gpu.lib.ifn_small_cuda_route_group.call_count, 3)

    def test_fallback_does_not_double_count(self):
        self.cache.refill_group = False
        self.assertEqual(self.select(), 0)
        self.cache.refill_group = True
        self.cache.budget = 31
        self.assertEqual(self.select(), 0)
        self.cache.budget = 32
        self.free = (2 << 20) + 31
        self.assertEqual(self.select(), 0)
        self.assertEqual((self.cache.misses, self.cache.hits, self.serial), (0, 0, 0))
        self.cache.project(self.loader, 0, 2, None, None)
        self.gpu.lib.ifn_small_cuda_expert_resident.assert_called_once()
        self.cache.budget = 0
        self.cache.project(self.loader, 0, 3, None, None)
        self.gpu.project.assert_called_once()

    def setup_lookahead(self, initial=(8, 0, 1, 2, 3, 4, 5, 6)):
        cache = self.cache
        cache.reuse_slots = True
        cache.refill_group = False
        for expert in initial:
            cache.access(self.loader, 0, expert)
        runtime = Mock()
        stack = ExitStack()
        self.addCleanup(stack.close)
        cache.lookahead = Lookahead(self.gpu, stack, runtime)
        self.loader.expert_ram = SimpleNamespace(entries=OrderedDict({(0, 7): True}), pinned={(0, 7): (50, 4)})
        def expert(layer, index, views):
            self.expert(layer, index, views)
            views[0].weights = 50
        self.loader.expert = expert
        self.assertEqual(self.select(), 0)
        return runtime

    def test_publish_only_after_completion(self):
        runtime = self.setup_lookahead()
        for i in range(7):
            self.cache.project(self.loader, 0, i, None, None)
            self.assertNotIn(7, self.resident)
            self.assertNotIn(8, self.resident)
            self.assertEqual(self.cache.resident + self.cache.lookahead.pending[3], 32)
        runtime.cudaMemcpyAsync.assert_called_once()
        runtime.cudaStreamSynchronize.assert_not_called()
        runtime.cudaStreamSynchronize.side_effect = lambda _: self.assertNotIn(7, self.resident)
        self.cache.project(self.loader, 0, 7, None, None)
        runtime.cudaStreamSynchronize.assert_called_once()
        self.assertEqual(self.resident, set(range(8)))
        self.assertEqual(list(self.cache.entries), [(0, i) for i in range(8)])
        self.assertEqual((self.cache.reused, self.cache.lookahead_bytes), (1, 4))
        self.assertEqual(self.select(), 1)

    def test_lookahead_preserves_intervening_hits(self):
        runtime = self.setup_lookahead()
        self.cache.entries.move_to_end((0, 8))
        for i in range(6):
            self.cache.project(self.loader, 0, i, None, None)
            runtime.cudaMemcpyAsync.assert_not_called()
        # Touching slot six finally makes the unrelated slot eight oldest.
        self.cache.project(self.loader, 0, 6, None, None)
        runtime.cudaMemcpyAsync.assert_called_once()
        self.cache.project(self.loader, 0, 7, None, None)
        self.assertEqual(self.resident, set(range(8)))
        self.assertEqual(self.cache.lookahead_bytes, 4)

    def test_late_eviction_rechecked_in_order(self):
        # The next miss (slot 1) can evict a member of its own group (slot 6).
        runtime = self.setup_lookahead((6, 8, 0, 2, 3, 4, 5, 7))
        ram = self.loader.expert_ram
        ram.pinned = {(0, i): (50, 4) for i in (1, 6)}
        ram.entries = OrderedDict(ram.pinned)
        for i in range(8):
            self.cache.project(self.loader, 0, i, None, None)
        self.assertEqual(self.resident, set(range(8)))
        self.assertEqual(list(self.cache.entries), [(0, i) for i in range(8)])
        self.assertEqual(self.cache.lookahead_bytes, 8)
        self.assertEqual(runtime.cudaStreamSynchronize.call_count, 2)

    def test_copy_failure_never_publishes(self):
        runtime = self.setup_lookahead()
        runtime.cudaMemcpyAsync.side_effect = RuntimeError("submission failed")
        with self.assertRaisesRegex(RuntimeError, "submission failed"):
            self.cache.project(self.loader, 0, 0, None, None)
        runtime.cudaStreamSynchronize.assert_called_once()
        self.gpu.lib.ifn_small_cuda_cache_free.assert_called_once_with(0, 100)
        self.assertNotIn(7, self.resident)
        self.assertIsNone(self.cache.lookahead.pending)

    def test_completion_failure_never_publishes(self):
        runtime = self.setup_lookahead()
        runtime.cudaStreamSynchronize.side_effect = [RuntimeError("completion failed"), 0]
        with self.assertRaisesRegex(RuntimeError, "completion failed"):
            for i in range(8):
                self.cache.project(self.loader, 0, i, None, None)
        self.gpu.lib.ifn_small_cuda_cache_free.assert_called_once_with(0, 100)
        self.assertNotIn(7, self.resident)
        self.assertIsNone(self.cache.lookahead.pending)

    def test_lookahead_under_reserve_pressure(self):
        runtime = self.setup_lookahead()
        self.cache.budget = 64
        self.free = (2 << 20) + 4
        self.cache.project(self.loader, 0, 0, None, None)
        runtime.cudaMemcpyAsync.assert_not_called()
        self.free = (2 << 20) - 1
        self.cache.project(self.loader, 0, 1, None, None)
        runtime.cudaMemcpyAsync.assert_not_called()
        self.free = (2 << 20) + 3
        self.cache.project(self.loader, 0, 2, None, None)
        runtime.cudaMemcpyAsync.assert_called_once()
        for i in range(3, 8):
            self.cache.project(self.loader, 0, i, None, None)
        self.assertEqual(self.cache.resident, 32)
        self.assertEqual(self.cache.lookahead_bytes, 4)

    def test_projection_failure_drains_pending_upload(self):
        runtime = self.setup_lookahead()
        self.gpu.lib.ifn_small_cuda_expert_resident.side_effect = RuntimeError("projection failed")
        with self.assertRaisesRegex(RuntimeError, "projection failed"):
            self.cache.project(self.loader, 0, 0, None, None)
        runtime.cudaStreamSynchronize.assert_called_once()
        self.gpu.lib.ifn_small_cuda_cache_free.assert_called_once_with(0, 100)
        self.assertIsNone(self.cache.lookahead.pending)
        self.assertNotIn(7, self.resident)

    def test_changed_retry_fails_closed(self):
        self.alter = True
        with self.assertRaisesRegex(RuntimeError, "changed"):
            self.select()
        self.assertEqual(self.cache.refilled, 0)


class PrefetchTest(unittest.TestCase):
    def setUp(self):
        self.loader = SimpleNamespace(layer_index=1, expert_ram=SimpleNamespace(
            entries={(1, 0), (1, 1), (1, 2), (1, 4)}))
        self.caches = [Mock(entries={}, misses=0), Mock(entries={(1, 1): (0, 3)}, misses=0)]
        self.pool = Mock()
        self.plan = PromptPrefetch(self.pool, self.caches)
        self.plan.reset(8192)
        self.plan.start(self.loader, 1)
        self.pool.submit.assert_not_called()
        self.plan.observe(1, [0, 1, 2, 3, 0])

    def test_decode_requires_completed_prompt_ownership(self):
        self.plan.require_idle()
        self.plan.start(self.loader, 1)
        with self.assertRaisesRegex(RuntimeError, "Unfinished"):
            self.plan.require_idle()
        self.plan.join()
        # The transfer returned but the route still has to account for it.
        with self.assertRaisesRegex(RuntimeError, "Unfinished"):
            self.plan.require_idle()
        self.caches[0].entries.update({(1, 0): (10, 4), (1, 2): (20, 4)})
        self.caches[0].misses = 2
        self.plan.observe(1, [0, 2])
        self.plan.require_idle()

    def test_prefetch_only_previous_ram_misses_once(self):
        for _ in range(3):
            self.plan.start(self.loader, 1)
        self.pool.submit.assert_called_once_with(self.caches[0].stage_stripes,
                                                 self.loader, 1, self.caches, (0, 2), None)
        with self.assertRaises(RuntimeError):
            self.plan.observe(1, [0])
        self.caches[0].entries.update({(1, 0): (10, 4), (1, 2): (20, 4)})
        self.caches[0].misses = 2
        self.plan.join()
        self.plan.observe(1, [0, 4])
        self.assertEqual(self.plan.stats["upload_bytes"], 8)
        self.assertEqual(self.plan.stats["unused_bytes"], 4)
        self.assertEqual(self.caches[0].misses, 0)
        self.plan.reset(8192)
        self.plan.start(self.loader, 1)
        self.assertEqual(self.plan.uploads, (4,))

    def test_first_window_survives_short_tail_only_until_next_prompt(self):
        plan = PromptPrefetch(self.pool, self.caches, yield_to_route=True, first_window=True)
        self.loader.expert_ram.entries = set()
        plan.reset(8199)
        for picks in ([2, 0, 2], [4], [3]):
            plan.start(self.loader, 1)
            plan.observe(1, picks)
        self.assertEqual(plan.history[1], (3,))
        self.loader.layer_index = 2
        plan.start(self.loader, 2)
        plan.observe(2, [1, 0])
        plan.reset(8199)
        self.assertEqual(plan.history, {1: (2, 0), 2: (1, 0)})
        self.loader.layer_index = 1
        self.loader.expert_ram.entries = {(1, 0), (1, 2), (1, 3)}
        plan.start(self.loader, 1)
        self.assertEqual(plan.uploads, (2, 0))
        self.pool.submit.return_value.result.return_value = ()
        plan.join()
        plan.observe(1, [4])
        plan.reset(8192)
        self.assertEqual(plan.history[1], (4,))
        plan.reset(127)
        plan.reset(8192)
        self.assertEqual(plan.history, {})

    def test_first_window_requires_same_layer_cutoff(self):
        with self.assertRaises(ValueError):
            PromptPrefetch(self.pool, self.caches, first_window=True)
        with self.assertRaises(ValueError):
            PromptPrefetch(self.pool, self.caches, yield_to_route=True, next_mx=True, first_window=True)

    def test_yield_drains_inflight_and_defers_unstarted(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier

        ready = Barrier(3, timeout=5)
        ids = (0, 1, 2, 3)
        ram = SimpleNamespace(entries=OrderedDict.fromkeys((1, e) for e in ids), pinned={})
        loader = SimpleNamespace(layer_index=1, expert_ram=ram)
        with ThreadPoolExecutor(max_workers=1) as stripe, ThreadPoolExecutor(max_workers=1) as pool:
            plan = PromptPrefetch(pool, self.caches, yield_to_route=True)
            plan.reset(8192)
            plan.history[1] = ids
            self.caches[0].ep_pool = stripe
            self.caches[0].stage_stripes = DeviceExperts.stage_stripes.__get__(self.caches[0])

            def access(snapshot, layer, expert, prompt):
                ready.wait()
                self.assertTrue(plan.stop.wait(5))
                cache = self.caches[expert & 1]
                cache.entries[layer, expert] = (10, 4)
                cache.misses += 1

            for cache in self.caches:
                cache.entries.clear()
                cache.access.side_effect = access
            plan.start(loader, 1)
            ready.wait()
            plan.join()
            self.assertEqual(plan.uploads, (0, 1))
            self.assertEqual(list(ram.entries), [(1, 2), (1, 3), (1, 0), (1, 1)])
            plan.observe(1, [1, 2, 3])
            self.assertEqual(plan.stats["deferred"], 2)
            self.assertEqual(plan.stats["upload_bytes"], 8)
            self.assertEqual(plan.stats["unused_bytes"], 4)
            self.assertEqual([cache.misses for cache in self.caches], [0, 0])

    def test_next_mx_accounting_at_destination(self):
        plan = PromptPrefetch(self.pool, self.caches, yield_to_route=True, next_mx=True)
        plan.reset(21800)
        plan.history[40] = (2, 4, 6)
        self.loader.layer_index = 39
        self.loader.expert_ram.entries = {(40, 2), (40, 4)}
        plan.start(self.loader, 39)
        self.pool.submit.assert_not_called()
        plan.observe(39, [1])
        for e in (2, 4):
            plan.start(self.loader, 39)
            self.assertEqual(plan.target, 40)
            self.assertEqual(self.caches[0].scan_pair, (39, 40))
            self.caches[0].entries[40, e] = (10, 4)
            self.caches[0].misses += 1
            self.pool.submit.return_value.result.return_value = (e,)
            plan.join()
            plan.observe(39, [1])
        self.assertEqual(plan.ahead, (2, 4))
        self.assertEqual(plan.stats["uploads"], 0)
        with self.assertRaisesRegex(RuntimeError, "Unfinished"):
            plan.reset(8192)
        self.loader.layer_index = 40
        plan.start(self.loader, 40)
        self.assertEqual(self.caches[0].scan_pair, ())
        plan.observe(40, [4])
        self.assertEqual(plan.stats["early_bytes"], 8)
        self.assertEqual(plan.stats["upload_bytes"], 8)
        self.assertEqual(plan.stats["unused_bytes"], 4)
        self.assertEqual(self.caches[0].misses, 0)
        plan.reset(21800)
        self.loader.layer_index = 47
        for _ in range(2):
            plan.start(self.loader, 47)
            self.assertEqual(plan.target, 47)
            plan.observe(47, [1])

    def test_short_prompt_clears_and_does_not_train_prefetch(self):
        for length in (8191, 512, 8192):
            self.plan.reset(length)
            self.plan.start(self.loader, 1)
            self.pool.submit.assert_not_called()
            self.plan.join()
            self.plan.observe(1, [0, 1, 2])

    def test_prefetch_failure_stops_layer_transition(self):
        self.pool.submit.return_value.result.side_effect = OSError("upload")
        self.plan.start(self.loader, 1)
        with self.assertRaises(OSError):
            self.plan.join()
        with self.assertRaises(RuntimeError):
            self.plan.start(self.loader, 2)
        with self.assertRaises(RuntimeError):
            self.plan.reset(8192)


if __name__ == "__main__":
    unittest.main()
