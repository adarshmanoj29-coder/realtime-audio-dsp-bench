"""
Time-domain NLMS acoustic echo canceller with a Geigel double-talk detector.

The adaptive FIR filter w estimates the echo path (loudspeaker -> room -> mic).
Echo estimate:   y(n) = w^T x(n),   x(n) = last L far-end samples (newest first)
Error / output:  e(n) = d(n) - y(n),  d(n) = mic sample
NLMS update:     w += mu * e(n) * x(n) / (x(n)^T x(n) + eps)

The Geigel detector freezes adaptation while the near-end person talks, because
near-end speech in e(n) would otherwise push the filter away from the echo path.
"""
import numpy as np
from scipy.ndimage import maximum_filter1d


def geigel_dtd(far, mic, L, threshold=0.5, hangover=240):
    """
    Return a boolean array: True where double-talk is detected.

    Double-talk if |mic(n)| > threshold * max(|far(n-L+1..n)|).
    The threshold assumes the echo path loses at least 6 dB (0.5 = -6 dB).
    `hangover` keeps the detector on for that many samples after the last hit
    (240 samples = 15 ms at 16 kHz), so adaptation does not restart mid-word.
    """
    # running max of |far| over the last L samples (window ends at n)
    far_max = maximum_filter1d(np.abs(far), size=L, origin=(L - 1) // 2)
    hits = np.abs(mic) > threshold * far_max
    # extend each hit forward by `hangover` samples
    dt = maximum_filter1d(hits.astype(np.uint8), size=hangover + 1,
                          origin=-(hangover // 2)).astype(bool)
    return dt | hits


def nlms_aec(far, mic, L=1024, mu=0.5, eps=None, freeze=None):
    """
    Run NLMS echo cancellation.

    far    : far-end reference sent to the loudspeaker
    mic    : microphone signal (echo + near-end + noise)
    L      : filter length in taps (1024 taps = 64 ms at 16 kHz)
    mu     : step size, 0 < mu < 2 (larger = faster but noisier)
    eps    : regularization added to x^T x. Without it, the update explodes when the
             far end is silent (x^T x ~ 0) but the mic still picks up noise.
             Default: 1% of the expected x^T x (L * mean far power).
    freeze : optional boolean array, True = do not adapt at that sample
    Returns (e, y, w): output signal, echo estimate, final filter.
    """
    n = len(mic)
    if eps is None:
        eps = 0.01 * L * np.mean(far**2)
    w = np.zeros(L)
    x_pad = np.concatenate([np.zeros(L - 1), far])
    e = np.zeros(n)
    y = np.zeros(n)
    for i in range(n):
        x = x_pad[i:i + L][::-1]          # newest sample first
        y[i] = w @ x
        e[i] = mic[i] - y[i]
        if freeze is None or not freeze[i]:
            w += (mu * e[i] / (x @ x + eps)) * x
    return e, y, w
