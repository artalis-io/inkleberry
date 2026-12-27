# SPDX-License-Identifier: Apache-2.0
"""Linux scalar arithmetic diagnostic, separate from the FP64 acceptance pass."""
import ctypes
import math
from functools import partial
from types import SimpleNamespace

import numpy as np

from nano_real import bf


def math32(name):
    function = getattr(ctypes.CDLL('libm.so.6'), name)
    function.restype = ctypes.c_float
    function.argtypes = [ctypes.c_float]
    return np.vectorize(function, otypes=[np.float32])


def device_math(name):
    """Approximate the device libm with independent NumPy binary64 ufuncs."""
    op = {'expf': np.exp, 'log1pf': np.log1p}[name]
    return lambda x: op(np.asarray(x, dtype=np.float64)).astype(np.float32)


def logistic(x, library=math32):
    z = library('expf')(-abs(x))
    return np.where(x < 0, z, np.float32(1))/(1+z)


def activate(x, routed=False):
    a = np.maximum(0, 16*math32('tanhf')(x/16))
    return bf((bf(a) if routed else a)**2)


def writer(read, name, streams, update, library=math32):
    base = name+'_connection.writer.'
    gain = 2*logistic(read(base+'write_logit'), library)
    keep = (1-float(np.float32(0.1))*logistic(-read(
        base+'discount.retention_logit'), library).astype(np.float64)).astype(np.float32)
    return bf((streams*keep[:, None]).astype(np.float32)+gain[:, None]*update)


def dot(a, b):
    return np.cumsum(a*b, axis=-1, dtype=np.float32)[..., -1]


def tree128(a, b):
    # Consecutive groups of four, then fold upper halves onto lower ones.
    values = np.multiply(a, b, dtype=np.float32)
    if values.shape[-1] != 128:
        raise ValueError('expected 128-column contraction')
    even = values[..., ::4]+values[..., 2::4]
    odd = values[..., 1::4]+values[..., 3::4]
    total = even+odd
    while total.shape[-1] > 1:
        low, high = np.split(total, 2, axis=-1)
        total = low+high
    return total[..., 0]


def ordered_read(row, contraction=dot, *, query_norm=None):
    # Reconstruct the ordinary query contraction before the BF16 gate.
    # Only valid for FP32 state with the selected contraction order.
    q = row['conv'][:3072].reshape(24, 128)
    norm2 = (query_norm or contraction)(q, q)
    unit = q*(np.float32(1)/np.sqrt(norm2+np.float32(1e-6)))[:, None]
    state = row['state'].reshape(24, 64, 128)
    dots = contraction(state, unit[:, None])
    return bf(dots.ravel()/np.float32(np.sqrt(128)))


def gated(conv, project, weight, history, library=math32, contraction=dot, *, key_norm=None,
          beta_math=None, gate_math=None):
    def unit(a, reduce=contraction):
        s = 1/np.sqrt(reduce(a, a)+np.float32(1e-6))
        return s[..., None]*a

    q, k, v = np.split(conv.astype(np.float32), [3072, 12288])
    q = unit(q.reshape(24, 128))
    k = unit(k.reshape(24, 3, 128), key_norm or contraction)
    v = v.reshape(24, 3, 64)
    beta = logistic(project('_beta'), beta_math or library).reshape(24, 3)
    x = (project('_decay')+weight('decay.dt_bias')).astype(np.float32)
    exp = library('expf')
    rate = exp(weight('decay.A_log'))*(np.maximum(0, x)+library('log1pf')(exp(-abs(x))))
    previous = getattr(history, 'scalar', np.zeros((24, 64, 128), np.float32))
    state = previous*exp(-rate)[:, None, None]
    for key, value, b in zip(k.transpose(1, 0, 2), v.transpose(1, 0, 2), beta.T):
        prediction = contraction(state, key[:, None, :])
        innovation = b[:, None]*(value-prediction)
        state += innovation[:, :, None]*key[:, None, :]
    history.scalar = state
    output = bf(contraction(state, q[:, None, :])/np.float32(math.sqrt(128))).astype(np.float32)
    z = project('o_gate').astype(np.float32).reshape(24, 64)
    u = output*(z*logistic(z, gate_math or library))
    inv = 1/np.sqrt(dot(u, u)/64+np.float32(1e-5))
    return state, bf((u*inv[:, None]).ravel()*weight('o_norm.weight'))


def layer_norm(vector, gain, bias):
    x = vector.astype(np.float32)
    width = np.float32(x.size)
    center = x-np.cumsum(x, dtype=np.float32)[-1]/width
    variance = dot(center, center)/width
    inv = np.float32(1)/np.sqrt(variance+np.float32(1e-6))
    return bf(center*inv*gain.astype(np.float32)+bias.astype(np.float32))


def attend(query, keys, values, library=math32, bf16_p=False):
    scores = dot(query.astype(np.float32)[:, None, :],
                 keys.astype(np.float32)[None, :, :])/16
    weights = library('expf')(scores-scores.max(axis=1, keepdims=True))
    numerator = bf(weights).astype(np.float32) if bf16_p else weights
    sums = dot(values.astype(np.float32).T[None, :, :], numerator[:, None, :])
    return sums/np.cumsum(weights, axis=1, dtype=np.float32)[:, -1:]


def device_profile():
    # The dense activation table is supplied by the host, even on device.
    return SimpleNamespace(activate=activate, layer_norm=layer_norm, **{
        f.__name__: partial(f, library=device_math) for f in (logistic, writer, gated, attend)
    })
