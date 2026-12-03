#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
"""Read-only NVML telemetry. Unsupported process sampling is NOT interpreted as idle.
https://docs.nvidia.com/deploy/nvml-api/620/api/group__nvmlDeviceQueries.html
"""
import ctypes as c
import time


class Sample(c.Structure):
    _fields_ = [('pid',c.c_uint),('timeStamp',c.c_ulonglong),('smUtil',c.c_uint),
                ('memUtil',c.c_uint),('encUtil',c.c_uint),('decUtil',c.c_uint)]


class Memory(c.Structure):
    _fields_ = [('total',c.c_ulonglong),('free',c.c_ulonglong),('used',c.c_ulonglong)]


class Util(c.Structure):
    _fields_ = [('gpu',c.c_uint),('memory',c.c_uint)]


def foreign_activity(samples, owner):
    return [s for s in samples if s['pid'] != owner and
            any(s[k] for k in ['smUtil','memUtil','encUtil','decUtil'])]


class Monitor:
    def __init__(self, uuid):
        self.lib = c.CDLL('libnvidia-ml.so.1')
        self.check(self.lib.nvmlInit_v2())
        self.handle = c.c_void_p()
        try:
            self.check(self.lib.nvmlDeviceGetHandleByUUID(uuid.encode(), c.byref(self.handle)))
            self.since = 0
            self.processes()  # Drain historical samples; fail before running if unsupported.
            self.since = max(self.since, time.time_ns()//1000)
        except Exception:
            self.lib.nvmlShutdown()
            raise

    @staticmethod
    def check(code):
        if code:
            raise RuntimeError('NVML error '+str(code))

    def processes(self):
        data = (Sample*4096)(); count = c.c_uint(4096)
        result = self.lib.nvmlDeviceGetProcessUtilization(self.handle,data,c.byref(count),c.c_ulonglong(self.since))
        if result == 6:  # NVML_ERROR_NOT_FOUND: no nonzero-utilization sample since cursor.
            return []
        self.check(result)
        if count.value > 4096:
            raise RuntimeError('NVML sample buffer exceeded')
        values = [{key:getattr(row,key) for key,_ in Sample._fields_} for row in data[:count.value]]
        if values:
            self.since = max(row['timeStamp'] for row in values)
        return values

    def telemetry(self):
        def scalar(name, kind, *args):
            value = kind()
            self.check(getattr(self.lib,name)(self.handle,*args,c.byref(value)))
            return value.value
        mem=Memory();util=Util()
        self.check(self.lib.nvmlDeviceGetMemoryInfo(self.handle,c.byref(mem)))
        self.check(self.lib.nvmlDeviceGetUtilizationRates(self.handle,c.byref(util)))
        return {'monotonic_ns':time.monotonic_ns(),'gpu_percent':util.gpu,'memory_percent':util.memory,
                'memory_used_bytes':mem.used,'memory_free_bytes':mem.free,
                'sm_clock_mhz':scalar('nvmlDeviceGetClockInfo',c.c_uint,c.c_uint(1)),
                'memory_clock_mhz':scalar('nvmlDeviceGetClockInfo',c.c_uint,c.c_uint(2)),
                'power_mw':scalar('nvmlDeviceGetPowerUsage',c.c_uint),
                'temperature_c':scalar('nvmlDeviceGetTemperature',c.c_uint,c.c_uint(0)),
                'clock_event_reasons':scalar('nvmlDeviceGetCurrentClocksThrottleReasons',c.c_ulonglong)}

    def close(self):
        self.check(self.lib.nvmlShutdown())
