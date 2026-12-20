import numpy as np
from scipy.signal import stft, istft

def biquad_highpass_py(signal: np.ndarray, sample_rate: float, cutoff_hz: float = 80.0, q: float = 0.7071) -> np.ndarray:
    """Reference Python Direct Form II Transposed biquad high-pass filter."""
    w0 = 2.0 * np.pi * cutoff_hz / sample_rate
    cos_w0 = np.cos(w0)
    sin_w0 = np.sin(w0)
    alpha = sin_w0 / (2.0 * q)

    a0 = 1.0 + alpha
    b0 = ((1.0 + cos_w0) * 0.5) / a0
    b1 = -(1.0 + cos_w0) / a0
    b2 = ((1.0 + cos_w0) * 0.5) / a0
    a1 = (-2.0 * cos_w0) / a0
    a2 = (1.0 - alpha) / a0

    z1, z2 = 0.0, 0.0
    out = np.empty_like(signal, dtype=np.float64)
    for i, x in enumerate(signal):
        y = b0 * x + z1
        z1 = b1 * x - a1 * y + z2
        z2 = b2 * x - a2 * y
        out[i] = y
    return out

def spectral_subtraction(
    signal: np.ndarray,
    sample_rate: int = 16000,
    n_fft: int = 512,
    hop_length: int = 128,
    noise_frames: int = 10,
    alpha: float = 1.5,
    floor: float = 0.02,
) -> np.ndarray:
    """Classic magnitude spectral subtraction baseline for noisy speech."""
    _, _, Zxx = stft(signal, fs=sample_rate, nperseg=n_fft, noverlap=n_fft - hop_length)
    mag = np.abs(Zxx)
    phase = np.angle(Zxx)

    # Estimate noise spectrum from the first few frames
    noise_mag = np.mean(mag[:, :noise_frames], axis=1, keepdims=True)
    clean_mag = np.maximum(mag - alpha * noise_mag, floor * noise_mag)

    Zxx_clean = clean_mag * np.exp(1j * phase)
    _, enhanced = istft(Zxx_clean, fs=sample_rate, nperseg=n_fft, noverlap=n_fft - hop_length)
    return enhanced[: len(signal)]
