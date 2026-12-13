"""Small CUDA cache scheduling checks with host stand-ins for allocations and launches."""

from contextlib import ExitStack
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from inkling2_small_text import DeviceExperts, Route, TOP_K


class RefillTest(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.free = 8 << 20
        self.serial = 0
        self.resident = set()
        self.alter = False
        lib = Mock()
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

    def select(self):
        grouped = [0]
        route = Route()
        self.cache.select(self.loader, 0, None, None, None, None, route.ids,
                          route.coefficients, None, grouped)
        return grouped[0]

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

    def test_changed_retry_fails_closed(self):
        self.alter = True
        with self.assertRaisesRegex(RuntimeError, "changed"):
            self.select()
        self.assertEqual(self.cache.refilled, 0)


if __name__ == "__main__":
    unittest.main()
