import numpy as np
import pytest
from src.c_wrapper import CBiquadDSP
from src.dsp_baseline import biquad_highpass_py, spectral_subtraction


def test_biquad_parity_python_vs_c():
    rng = np.random.default_rng(42)
    x = rng.standard_normal(16000)
    c_dsp = CBiquadDSP()
    c_dsp.init_highpass(16000.0, 80.0, 0.7071)
    y_c = c_dsp.process(x)
    y_py = biquad_highpass_py(x, 16000.0, 80.0, 0.7071)
    assert np.allclose(y_c, y_py, atol=1e-12)


def test_biquad_stability_and_dc_rejection():
    sr = 16000.0
    dc_signal = np.ones(16000)
    c_dsp = CBiquadDSP()
    c_dsp.init_highpass(sr, 80.0)
    y = c_dsp.process(dc_signal)
    assert np.all(np.isfinite(y))
    # Steady-state DC output should be attenuated close to zero
    assert np.abs(np.mean(y[-2000:])) < 1e-3


def test_biquad_zero_input():
    zeros = np.zeros(1024)
    c_dsp = CBiquadDSP()
    c_dsp.init_highpass(16000.0, 80.0)
    y = c_dsp.process(zeros)
    assert np.all(y == 0.0)


def test_compute_rms_parity():
    rng = np.random.default_rng(7)
    x = rng.standard_normal(4096)
    c_dsp = CBiquadDSP()
    rms_c = c_dsp.rms(x)
    rms_np = float(np.sqrt(np.mean(x ** 2)))
    assert np.isclose(rms_c, rms_np, atol=1e-12)


def test_spectral_subtraction_improves_snr():
    sr = 16000
    t = np.linspace(0, 3.0, sr * 3, endpoint=False)
    clean = np.zeros_like(t)
    # Speech-like tone active from 0.5s to 2.5s
    mask = (t >= 0.5) & (t <= 2.5)
    clean[mask] = 0.5 * np.sin(2 * np.pi * 440 * t[mask]) + 0.3 * np.sin(2 * np.pi * 880 * t[mask])

    rng = np.random.default_rng(0)
    noise = 0.2 * rng.standard_normal(len(t))
    noisy = clean + noise

    enhanced = spectral_subtraction(noisy, sample_rate=sr)
    snr_in = 10 * np.log10(np.sum(clean ** 2) / (np.sum((noisy - clean) ** 2) + 1e-12))
    snr_out = 10 * np.log10(np.sum(clean ** 2) / (np.sum((enhanced - clean) ** 2) + 1e-12))
    assert snr_out > snr_in
