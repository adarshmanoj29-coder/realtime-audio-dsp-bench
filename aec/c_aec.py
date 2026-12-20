"""ctypes wrapper for the C echo cancellers in aec_c/ (float and Q15 fixed-point NLMS)."""
import ctypes
import sys
from pathlib import Path

import numpy as np

MAX_TAPS = 4096
LIB_NAME = "libaec.dll" if sys.platform == "win32" else "libaec.so"
LIB_PATH = Path(__file__).resolve().parent.parent / "aec_c" / LIB_NAME


class NlmsF32(ctypes.Structure):
    _fields_ = [("L", ctypes.c_int), ("mu", ctypes.c_float), ("eps", ctypes.c_float),
                ("energy", ctypes.c_float), ("pos", ctypes.c_int),
                ("w", ctypes.c_float * MAX_TAPS), ("x", ctypes.c_float * (2 * MAX_TAPS))]


class NlmsQ15(ctypes.Structure):
    _fields_ = [("L", ctypes.c_int), ("mu_q15", ctypes.c_int32), ("eps_q30", ctypes.c_int64),
                ("energy_q30", ctypes.c_int64), ("pos", ctypes.c_int),
                ("w", ctypes.c_int32 * MAX_TAPS), ("x", ctypes.c_int16 * (2 * MAX_TAPS))]


_lib = ctypes.CDLL(str(LIB_PATH))
_f32p = ctypes.POINTER(ctypes.c_float)
_i16p = ctypes.POINTER(ctypes.c_int16)
_lib.nlms_f32_init.argtypes = [ctypes.POINTER(NlmsF32), ctypes.c_int, ctypes.c_float, ctypes.c_float]
_lib.nlms_f32_process_buffer.argtypes = [ctypes.POINTER(NlmsF32), _f32p, _f32p, _f32p, ctypes.c_size_t]
_lib.nlms_q15_init.argtypes = [ctypes.POINTER(NlmsQ15), ctypes.c_int, ctypes.c_int32, ctypes.c_int64]
_lib.nlms_q15_process_buffer.argtypes = [ctypes.POINTER(NlmsQ15), _i16p, _i16p, _i16p, ctypes.c_size_t]


def to_q15(x):
    return np.clip(np.round(np.asarray(x) * 32767.0), -32768, 32767).astype(np.int16)


def from_q15(x):
    return np.asarray(x, dtype=np.float64) / 32767.0


def nlms_c_float(far, mic, L=1024, mu=0.5, eps=None):
    """Run the C float NLMS. Returns the output e(n) as float64."""
    if eps is None:
        eps = 0.01 * L * float(np.mean(np.asarray(far) ** 2))
    st = NlmsF32()
    _lib.nlms_f32_init(ctypes.byref(st), L, mu, eps)
    f = np.ascontiguousarray(far, dtype=np.float32)
    m = np.ascontiguousarray(mic, dtype=np.float32)
    out = np.empty_like(m)
    _lib.nlms_f32_process_buffer(ctypes.byref(st), f.ctypes.data_as(_f32p),
                                 m.ctypes.data_as(_f32p), out.ctypes.data_as(_f32p), m.size)
    return out.astype(np.float64)


def nlms_c_q15(far, mic, L=1024, mu=0.5, eps=None):
    """Run the C fixed-point NLMS on Q15 versions of the inputs. Returns e(n) as float64."""
    f = to_q15(far)
    m = to_q15(mic)
    if eps is None:
        eps = 0.01 * L * float(np.mean(np.asarray(far) ** 2))
    st = NlmsQ15()
    _lib.nlms_q15_init(ctypes.byref(st), L, int(round(mu * 32768)), int(round(eps * 2**30)))
    out = np.empty_like(m)
    _lib.nlms_q15_process_buffer(ctypes.byref(st), f.ctypes.data_as(_i16p),
                                 m.ctypes.data_as(_i16p), out.ctypes.data_as(_i16p), m.size)
    return from_q15(out)
