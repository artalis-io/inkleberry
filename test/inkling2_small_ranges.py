"""Optional Nsight ranges for the Small qualification driver only."""
from contextlib import contextmanager
import ctypes
import os

_nvtx = ctypes.CDLL("libnvToolsExt.so.1") if os.getenv("IFN_SMALL_NVTX") == "1" else None


@contextmanager
def mark(name):
    if _nvtx:
        _nvtx.nvtxRangePushA(name)
    try:
        yield
    finally:
        if _nvtx:
            _nvtx.nvtxRangePop()
