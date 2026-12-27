# SPDX-License-Identifier: Apache-2.0
"""Linux scalar arithmetic diagnostic, separate from the FP64 acceptance pass."""
import ctypes
import math

import numpy as np

from nano_real import bf


def math32(name):
    function = getattr(ctypes.CDLL('libm.so.6'), name)
    function.restype = ctypes.c_float
    function.argtypes = [ctypes.c_float]
    return np.vectorize(function, otypes=[np.float32])


def logistic(x):
    z = math32('expf')(-abs(x))
    return np.where(x < 0, z, np.float32(1))/(1+z)


def activate(x, routed=False):
    a = np.maximum(0, 16*math32('tanhf')(x/16))
    return bf((bf(a) if routed else a)**2)


def writer(read, name, streams, update):
    base = name+'_connection.writer.'
    gain = 2*logistic(read(base+'write_logit'))
    keep = (1-float(np.float32(0.1))*logistic(-read(
        base+'discount.retention_logit')).astype(np.float64)).astype(np.float32)
    return bf((streams*keep[:, None]).astype(np.float32)+gain[:, None]*update)


def dot(a, b):
    return np.cumsum(a*b, axis=-1, dtype=np.float32)[..., -1]


def gated(conv, project, weight, history):
    def unit(a):
        s = 1/np.sqrt(dot(a, a)+np.float32(1e-6))
        return s[..., None]*a

    q, k, v = np.split(conv.astype(np.float32), [3072, 12288])
    q = unit(q.reshape(24, 128))
    k = unit(k.reshape(24, 3, 128))
    v = v.reshape(24, 3, 64)
    beta = logistic(project('_beta')).reshape(24, 3)
    x = (project('_decay')+weight('decay.dt_bias')).astype(np.float32)
    exp = math32('expf')
    rate = exp(weight('decay.A_log'))*(np.maximum(0, x)+math32('log1pf')(exp(-abs(x))))
    previous = getattr(history, 'scalar', np.zeros((24, 64, 128), np.float32))
    state = previous*exp(-rate)[:, None, None]
    for key, value, b in zip(k.transpose(1, 0, 2), v.transpose(1, 0, 2), beta.T):
        prediction = dot(state, key[:, None, :])
        innovation = b[:, None]*(value-prediction)
        state += innovation[:, :, None]*key[:, None, :]
    history.scalar = state
    output = bf(dot(state, q[:, None, :])/np.float32(math.sqrt(128))).astype(np.float32)
    z = project('o_gate').astype(np.float32).reshape(24, 64)
    u = output*(z*logistic(z))
    inv = 1/np.sqrt(dot(u, u)/64+np.float32(1e-5))
    return state, bf((u*inv[:, None]).ravel()*weight('o_norm.weight'))


def attend(query, keys, values):
    scores = dot(query.astype(np.float32)[:, None, :],
                 keys.astype(np.float32)[None, :, :])/16
    weights = math32('expf')(scores-scores.max(axis=1, keepdims=True))
    sums = dot(values.astype(np.float32).T[None, :, :], weights[:, None, :])
    return sums/weights.sum(axis=1, keepdims=True)
