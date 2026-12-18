"""Small qualification only. Request-local causal price of suffix verification."""
from collections import deque


class SuffixCost:
    # Rounded quiet RTX measurements for an initially unknown request.
    base_ms = {1: 28., 2: 41., 4: 65.}

    def __init__(self):
        self.attempts = [deque(maxlen=32) for _ in range(3)]
        self.pending = []
        self.residual = {width: 0. for width in self.base_ms}
        self.cooldown = {width: 0 for width in self.base_ms}
        self.gib_per_row = .15

    def price(self, width):
        # Estimate only the transfer premium over the calibration panel.
        # The learned residual includes overlap, compute and host scheduling.
        extra = max(0., self.gib_per_row - .15) * width * 1000 / 40
        return max(self.base_ms[width] / 2, self.base_ms[width] + extra + self.residual[width])

    def choose(self, guesses):
        best = 1
        rate = 1 / self.price(1)
        useful = survival = 1.
        for depth in range(len(guesses)):
            recent = self.attempts[depth]
            # Conditional on all earlier guesses being correct.
            survival *= (3 + sum(recent)) / (4 + len(recent))
            useful += survival
            width = depth + 2
            if width == 3 or self.cooldown[width]:
                continue
            cost = self.price(width)
            if cost <= 90 and useful / cost > rate:
                best, rate = width, useful / cost
        return best

    def observe(self, guesses, width, committed, seconds, uploaded):
        # Even a scalar step can price a declined draft. Resolve its deeper
        # predictions only as actual committed IDs arrive, never from scratch.
        if guesses:
            self.pending.append((tuple(guesses), 0))
        for token in committed:
            pending = []
            for ids, depth in self.pending:
                matched = ids[depth] == token
                self.attempts[depth].append(matched)
                if matched and depth + 1 < len(ids):
                    pending.append((ids, depth + 1))
            self.pending = pending
        for w in self.cooldown:
            self.cooldown[w] = max(0, self.cooldown[w] - len(committed))
        if seconds > .100:
            self.cooldown[width] = 32
        self.gib_per_row += (uploaded / (2**30 * width) - self.gib_per_row) / 8
        self.residual[width] += (seconds * 1000 - self.price(width)) / 8
