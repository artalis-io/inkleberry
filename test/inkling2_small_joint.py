"""Fixed-cohort prompt expert experiment. No shared attention or convolution state."""
import ctypes as C
from threading import Barrier, Event

from inkling2_small_text import HIDDEN, PromptPost


# ifn_small_prompt_post in inkling2_small_cuda_post.cuh. The projection owner
# drains its stream before any of the borrowed lane buffers are released.
Post = C.CFUNCTYPE(C.c_int, C.c_void_p, C.c_int, C.c_int, C.c_int, C.c_void_p,
                   C.c_int, C.c_void_p, C.c_void_p, C.c_void_p)


class JointPrompt:
    """One bounded window per lane. Never wait for peers while holding a stage."""

    def __init__(self, lanes, caches, cut, rows):
        if len(lanes) not in (2, 4) or rows != 128 or cut != 24:
            raise ValueError("Expected two or four 128-row lanes with a 24/24 split")
        self.lanes = lanes
        self.caches = caches
        self.cut = cut
        self.rows = rows
        self.stride = rows * HIDDEN * C.sizeof(C.c_float)
        self.buffer = C.create_string_buffer(self.stride * len(lanes))
        self.slots = [None] * len(lanes)
        self.layer = 0
        self.second_stage = Event()
        self.ready = Barrier(len(lanes), self.project, timeout=120)

    def attach(self, stack, i):
        lane = self.lanes[i]
        loader = lane.loader

        def submit(layer, weights, bias, rows, count, taps, position):
            stage = lane.stage
            if (count != self.rows or position or stage != int(layer >= self.cut)
                    or layer != self.layer or self.slots[i] is not None):
                raise RuntimeError("Misaligned Small prompt lanes")
            self.slots[i] = (weights, bias, rows, taps, loader.cuda_attention[stage])
            lane.release()
            try:
                self.ready.wait()
            finally:
                lane.acquire(stage)

        stack.callback(setattr, loader, "prompt_moe", loader.prompt_moe)
        loader.prompt_moe = PromptPost(loader.checked(submit))

    def project(self):
        # The last arrival runs this action. All lanes are inside the same
        # layer callback, so none can reuse a frame or advance its sequence.
        layer = self.layer
        stage = int(layer >= self.cut)
        if layer == self.cut:
            # Every member handed off its private frames. The other group
            # can now fill stage zero without competing for its expert cache.
            self.second_stage.set()
        leader = self.lanes[0]
        leader.acquire(stage)
        try:
            base = C.addressof(self.buffer)
            for i, (_, _, rows, _, _) in enumerate(self.slots):
                C.memmove(base + i*self.stride, rows, self.stride)
            weights, bias, _, taps, first = self.slots[0]
            count = self.rows * len(self.lanes)

            def scatter(_, gpu, index, position, unused, total, source, output, stream):
                try:
                    if total != count or index != layer or position:
                        return 1
                    for i, (_, _, _, filt, state) in enumerate(self.slots):
                        post = state.lib.ifn_small_cuda_mlp_post
                        post.argtypes = Post._argtypes_
                        offset = i*self.stride
                        status = post(state.sequence, gpu, layer, 0, filt, self.rows,
                                      source + offset, output + offset, stream)
                        if status:
                            return status
                    return 0
                except BaseException:
                    # Exceptions cannot escape a ctypes callback.
                    return 1

            self.caches[stage].prompt(leader.loader, layer, weights, bias, base, count,
                                      (first, taps, 0), post_callback=Post(scatter))
            for i, (_, _, rows, _, _) in enumerate(self.slots):
                C.memmove(rows, base + i*self.stride, self.stride)
                self.slots[i] = None
            self.layer += 1
        finally:
            leader.release()
