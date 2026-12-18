"""Small qualification only. One causal proposal and a two-position target."""
from collections import deque
import ctypes as C

from inkling2_small_ranges import stage


class SuffixTarget:
    def __init__(self, path, host, devices, prompt, outputs, *, adaptive=False, consensus=False):
        if (len(prompt) + outputs > 32768 or host.ifn_small_text_verify_capacity() != 32768
                or any(d.lib.ifn_small_cuda_verify_capacity() != 32768 for d in devices)):
            raise ValueError("Rebuild host and both targets with IFN_SMALL_LOOKUP_TARGET")
        if consensus and adaptive:
            raise ValueError("Select one suffix policy")
        lib = C.CDLL(path)
        self.propose = lib.ifn_small_suffix_consensus if consensus else lib.ifn_small_suffix_next
        self.propose.argtypes = [C.POINTER(C.c_int32), C.c_size_t]
        self.propose.restype = C.c_int32
        self.history = (C.c_int32 * (len(prompt) + outputs))(*prompt)
        self.position = len(prompt)
        self.events = []
        self.recent = deque(maxlen=16) if adaptive else None

    @stage(b"ifn_suffix_step")
    def advance(self, anchor, remaining, eos, scalar, evaluate, commit):
        pos = self.position
        self.history[pos] = anchor
        candidate = self.propose(self.history, pos + 1) if remaining >= 2 else -1
        recent = self.recent
        ready = recent is None or (len(recent) == 16 and sum(recent) >= 14)
        guess = candidate if ready else -1
        if guess < 0:
            produced = [scalar(anchor, True)]
            commit(pos + 1, pos + 1, 0)  # Scalar already recorded the logits.
        else:
            first, second = evaluate([anchor, guess])
            produced = [first, second] if first == guess and first not in eos else [first]
            commit(pos + 2, pos + len(produced), len(produced))
            if len(produced) == 2:
                self.history[pos + 1] = first
        # Learn from every available prediction, including scalar fallback
        # and the interior position of a committed pair. Never score a rejected row.
        if recent is not None and candidate >= 0:
            recent.append(candidate == produced[0])
            if len(produced) == 2:
                interior = self.propose(self.history, pos + 2)
                if interior >= 0:
                    recent.append(interior == produced[1])
        self.position += len(produced)
        self.events.append([guess, len(produced)])
        return produced
