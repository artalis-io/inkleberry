"""Optional per-board cumulative energy counters for the Small CUDA probe."""
from contextlib import contextmanager
import ctypes as C


def board_delta(start, end):
    """Report each board independently. A reset invalidates the run."""
    if len(start) != 2 or len(end) != 2 or any(b <= a for a, b in zip(start, end)):
        raise ValueError("Incomplete, stalled or reset board energy counters")
    return [b - a for a, b in zip(start, end)]


@contextmanager
def meter(visible):
    """Use the guard's ordered UUIDs, never the driver's default ordinal order."""
    ids = visible.split(",")
    if len(set(ids)) != 2 or len(ids) != 2 or any(not x.startswith("GPU-") for x in ids):
        raise ValueError("Energy measurement requires two distinct GPU UUIDs")
    lib = C.CDLL("libnvidia-ml.so.1")

    def check(function, *args):
        status = function(*args)
        if status:
            raise RuntimeError(f"{function.__name__} returned NVML status {status}")

    check(lib.nvmlInit_v2)
    try:
        devices = [C.c_void_p(), C.c_void_p()]
        for uuid, device in zip(ids, devices):
            check(lib.nvmlDeviceGetHandleByUUID, uuid.encode("ascii"), C.byref(device))

        def read():
            counters = []
            for device in devices:
                value = C.c_ulonglong()
                check(lib.nvmlDeviceGetTotalEnergyConsumption, device, C.byref(value))
                counters.append(value.value)
            return counters

        yield read
    finally:
        check(lib.nvmlShutdown)
