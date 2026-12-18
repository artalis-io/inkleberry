"""Small qualification only. Causal proposals with two- or four-position verification."""
from collections import deque
import ctypes as C

from inkling2_small_ranges import stage


class SuffixTarget:
    def __init__(self, path, host, devices, prompt, outputs, *, adaptive=False, consensus=False, quad=False,
                 auto_width=False, cost_width=False):
        if (len(prompt) + outputs > 32768 or host.ifn_small_text_verify_capacity() != 32768
                or any(d.lib.ifn_small_cuda_verify_capacity() != 32768 for d in devices)):
            raise ValueError("Rebuild host and both targets with IFN_SMALL_LOOKUP_TARGET")
        if consensus and adaptive:
            raise ValueError("Select one suffix policy")
        if quad and not consensus:
            raise ValueError("Four-row lookup requires consensus")
        if auto_width and not quad:
            raise ValueError("Automatic width requires four-row lookup")
        self.cost = None
        if cost_width:
            if not quad or auto_width:
                raise ValueError("Cost policy requires four-row lookup without the 15/16 gate")
            from inkling2_small_suffix_cost import SuffixCost
            self.cost = SuffixCost()
            self.uploads = []
            self.observed = []
        self.width_history = deque(maxlen=16) if auto_width else None
        self.quad = quad
        lib = C.CDLL(path)
        self.propose = lib.ifn_small_suffix_consensus if consensus else lib.ifn_small_suffix_next
        self.propose.argtypes = [C.POINTER(C.c_int32), C.c_size_t]
        self.propose.restype = C.c_int32
        self.history = (C.c_int32 * (len(prompt) + outputs))(*prompt)
        self.position = len(prompt)
        self.events = []
        self.frames = 0
        self.recent = deque(maxlen=16) if adaptive else None

    @stage(b"ifn_suffix_step")
    def advance(self, anchor, remaining, eos, scalar, evaluate, commit):
        pos = self.position
        self.history[pos] = anchor
        candidate = self.propose(self.history, pos + 1) if remaining >= 2 else -1
        recent = self.recent
        ready = recent is None or (len(recent) == 16 and sum(recent) >= 14)
        guess = candidate if ready else -1
        inputs = [anchor]
        window = self.width_history
        if guess >= 0:
            inputs.append(guess)
            if self.quad and remaining >= 4 and (window is None or (len(window) == 16 and sum(window) >= 15)):
                # The proposal length is the only visible prefix. Rejected
                # scratch IDs outside it are overwritten before reuse.
                for offset in (1, 2):
                    self.history[pos + offset] = inputs[offset]
                    token = self.propose(self.history, pos + offset + 1)
                    if token < 0:
                        inputs = inputs[:2]
                        break
                    inputs.append(token)
        if self.cost:
            self.offered = inputs[1:]
            inputs = inputs[:self.cost.choose(self.offered)]
        if len(inputs) == 1:
            produced = [scalar(anchor, True)]
            commit(pos + 1, pos + 1, 0)  # Scalar already recorded the logits.
        else:
            predictions = evaluate(inputs)
            if len(predictions) != len(inputs):
                raise ValueError("Incomplete verification")
            produced = []
            for token in predictions:
                produced.append(token)
                i = len(produced)
                if i == len(inputs) or token in eos or token != inputs[i]:
                    break
                self.history[pos + i] = token
            commit(pos + len(inputs), pos + len(produced), len(produced))
            if window is not None:
                # The last prediction may be a bonus or correction. Score only
                # committed prefixes, independent of the width that produced them.
                for i, token in enumerate(produced):
                    proposal = inputs[i+1] if i+1 < len(inputs) else self.propose(self.history, pos+i+1)
                    if proposal >= 0:
                        window.append(proposal == token)
        self.frames += len(inputs)
        if self.quad:
            self.position += len(produced)
            self.events.append([inputs[1:], len(produced)])
            return produced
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
