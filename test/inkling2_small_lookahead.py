"""One private in-flight upload per Small qualification stage."""

import ctypes as C


class Lookahead:
    def __init__(self, gpu, cleanup, runtime=None):
        self.gpu = gpu
        self.runtime = runtime or C.CDLL("libcudart.so")
        self.stream = C.c_void_p()
        self.pending = None
        self.remaining = []
        gpu.check(self.runtime.cudaSetDevice(gpu.gpu))
        gpu.check(self.runtime.cudaStreamCreateWithFlags(C.byref(self.stream), 1))
        cleanup.callback(self.close)

    def begin(self, layer, ids):
        if self.pending or self.remaining:
            raise RuntimeError("Unfinished Small expert group")
        self.remaining = [(layer, i) for i in reversed(ids)]

    def stage(self, cache, ram, current):
        # The stage lock spans the whole group. Only resident hits may
        # intervene before consumption, so no RAM lookup can evict the source.
        if self.remaining.pop() != current:
            raise RuntimeError("Unexpected Small expert order")
        if self.pending or not self.remaining or not cache.entries:
            return
        victim = next(iter(cache.entries))
        if victim == current:
            return
        for key in reversed(self.remaining):
            if key == victim:
                return
            if key not in cache.entries:
                break
        else:
            return
        if key not in ram.pinned:
            return
        address, size = ram.pinned[key]
        if cache.entries[victim][1] != size:
            return
        free = C.c_size_t()
        self.gpu.check(self.gpu.lib.ifn_small_cuda_cache_info(self.gpu.gpu, C.byref(free)))
        # Mirror synchronous eviction under either policy or physical pressure.
        # Reuse never dips below the allocator's safety reserve.
        minimum = cache.reserve + (2 << 20)
        if free.value < minimum or not cache.needs_eviction(size, free.value):
            return
        pointer = cache.evict(size)
        self.pending = (key, pointer, address, size)
        self.gpu.check(self.runtime.cudaMemcpyAsync(C.c_void_p(pointer), C.c_void_p(address),
                                                    C.c_size_t(size), 1, self.stream))

    def consume(self, key, address, size):
        expected, pointer, source, length = self.pending
        if (key, address, size) != (expected, source, length):
            raise RuntimeError("Small lookahead source changed")
        self.gpu.check(self.runtime.cudaStreamSynchronize(self.stream))
        self.pending = None
        return pointer

    def discard(self):
        self.remaining.clear()
        if self.pending:
            self.gpu.check(self.runtime.cudaSetDevice(self.gpu.gpu))
            self.gpu.check(self.runtime.cudaStreamSynchronize(self.stream))
            self.gpu.check(self.gpu.lib.ifn_small_cuda_cache_free(self.gpu.gpu, self.pending[1]))
            self.pending = None

    def close(self):
        self.discard()
        self.gpu.check(self.runtime.cudaSetDevice(self.gpu.gpu))
        self.gpu.check(self.runtime.cudaStreamDestroy(self.stream))
