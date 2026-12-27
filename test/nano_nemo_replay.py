# SPDX-License-Identifier: Apache-2.0
"""Isolate the NeMo recurrence within the independent ordered NumPy replay."""
import argparse
from pathlib import Path

import numpy as np
import torch

from nano_compare_device import PATTERN
from nano_connected import reader, run
from nano_nemo_gdp import reference
from nano_ordered import device_profile
from nano_real import Trace


def gated(ref, conv, project, weight, history):
    def updates(t, width):
        return t.reshape(24, 3, width).transpose(0, 1).reshape(1, 3, 24, width)

    def linear(name):
        return torch.tensor(project(name), dtype=torch.bfloat16)

    q, k, v = torch.tensor(conv, dtype=torch.bfloat16).split([3072, 9216, 4608])
    decay = ref['Nemotron4GDPDecay'](24, None)
    decay.A_log.copy_(torch.tensor(weight('decay.A_log')))
    decay.dt_bias.copy_(torch.tensor(weight('decay.dt_bias')))
    log = decay(linear('_decay')).reshape(1, 1, 24)
    beta = updates(linear('_beta').float().sigmoid(), 1).squeeze(-1)
    output, history.nemo = ref['_loop_with_state'](
        q.reshape(1, 1, 24, 128), updates(k, 128), updates(v, 64), log, beta,
        None, getattr(history, 'nemo', None))
    norm = ref['Nemotron4GatedRMSNorm'](1536, 64, 1e-5, torch.bfloat16)
    norm.weight.copy_(torch.tensor(weight('o_norm.weight')).reshape(-1))
    out = norm(output.reshape(-1), linear('o_gate'))
    return history.nemo[0].numpy().astype(np.float64), out.float().numpy().astype(np.float64)


class Recording(Trace):
    """Preserve the comparator and record only the independently propagated side."""

    def __init__(self, data, destination):
        super().__init__(data)
        self.destination = destination

    def check(self, key, actual, expected, limit=0):
        super().check(key, actual, expected, limit)
        field = key.split('.')[-1]
        if field != 'top':
            dtype = '=u4' if field in ('ids', 'selected') else '=f4'
            expected.astype(dtype).tofile(self.destination)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'source', 'ordered', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with torch.inference_mode():
        ref = reference(args.source)
        profile = device_profile()
        profile.gated = lambda *values: gated(ref, *values)
        weights = reader(args.root)
        with args.output.open('xb') as dest:
            run(weights, PATTERN, Recording(args.ordered.read_bytes(), dest), profile,
                independent=True, five=True)
