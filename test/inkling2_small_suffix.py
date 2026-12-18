"""Small qualification only. One causal proposal and a two-position target."""
import ctypes as C


class SuffixTarget:
    def __init__(self, path, host, devices, prompt, outputs):
        if (len(prompt) + outputs > 32768 or host.ifn_small_text_verify_capacity() != 32768
                or any(d.lib.ifn_small_cuda_verify_capacity() != 32768 for d in devices)):
            raise ValueError("Rebuild host and both targets with IFN_SMALL_LOOKUP_TARGET")
        self.propose = C.CDLL(path).ifn_small_suffix_next
        self.propose.argtypes = [C.POINTER(C.c_int32), C.c_size_t]
        self.propose.restype = C.c_int32
        self.history = (C.c_int32 * (len(prompt) + outputs))(*prompt)
        self.position = len(prompt)
        self.events = []

    def advance(self, anchor, remaining, eos, scalar, evaluate, commit):
        pos = self.position
        self.history[pos] = anchor
        guess = self.propose(self.history, pos + 1) if remaining >= 2 else -1
        if guess < 0:
            produced = [scalar(anchor, True)]
            commit(pos + 1, pos + 1, 0)  # Scalar already recorded the logits.
        else:
            first, second = evaluate([anchor, guess])
            produced = [first, second] if first == guess and first not in eos else [first]
            commit(pos + 2, pos + len(produced), len(produced))
            if len(produced) == 2:
                self.history[pos + 1] = first
        self.position += len(produced)
        self.events.append([guess, len(produced)])
        return produced
