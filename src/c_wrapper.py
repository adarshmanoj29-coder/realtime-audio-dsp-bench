import ctypes
import sys
from pathlib import Path
import numpy as np

class BiquadFilterStruct(ctypes.Structure):
    _fields_ = [
        ("b0", ctypes.c_double),
        ("b1", ctypes.c_double),
        ("b2", ctypes.c_double),
        ("a1", ctypes.c_double),
        ("a2", ctypes.c_double),
        ("z1", ctypes.c_double),
        ("z2", ctypes.c_double),
    ]

class CBiquadDSP:
    def __init__(self, dll_path: str | Path | None = None):
        if dll_path is None:
            dll_path = Path(__file__).resolve().parent.parent / "c_dsp" / ("libdsp.dll" if sys.platform == "win32" else "libdsp.so")
        self.lib = ctypes.CDLL(str(dll_path))

        self.lib.biquad_init_highpass.argtypes = [
            ctypes.POINTER(BiquadFilterStruct),
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
        ]
        self.lib.biquad_reset.argtypes = [ctypes.POINTER(BiquadFilterStruct)]
        self.lib.biquad_process_buffer.argtypes = [
            ctypes.POINTER(BiquadFilterStruct),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_size_t,
        ]
        self.lib.compute_rms.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_size_t]
        self.lib.compute_rms.restype = ctypes.c_double

        self.state = BiquadFilterStruct()

    def init_highpass(self, sample_rate: float, cutoff_hz: float = 80.0, q: float = 0.7071):
        self.lib.biquad_init_highpass(ctypes.byref(self.state), sample_rate, cutoff_hz, q)

    def reset(self):
        self.lib.biquad_reset(ctypes.byref(self.state))

    def process(self, signal: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(signal, dtype=np.float64)
        y = np.empty_like(x)
        self.lib.biquad_process_buffer(
            ctypes.byref(self.state),
            x.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            y.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            x.size,
        )
        return y

    def rms(self, signal: np.ndarray) -> float:
        x = np.ascontiguousarray(signal, dtype=np.float64)
        return float(self.lib.compute_rms(x.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), x.size))
