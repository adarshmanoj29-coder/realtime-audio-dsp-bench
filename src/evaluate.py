import time
from pathlib import Path
import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt
from src.c_wrapper import CBiquadDSP
from src.dsp_baseline import spectral_subtraction


def compute_snr(clean: np.ndarray, test: np.ndarray) -> float:
    noise = test - clean
    return float(10.0 * np.log10((np.sum(clean ** 2) + 1e-12) / (np.sum(noise ** 2) + 1e-12)))


def make_synthetic_speech(sr: int = 16000, duration: float = 4.0) -> np.ndarray:
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    # Harmonic speech-like bursts leaving leading silence for noise estimation
    signal = np.zeros_like(t)
    for start, end, f0 in [(0.6, 1.4, 180), (1.6, 2.5, 220), (2.7, 3.6, 160)]:
        m = (t >= start) & (t <= end)
        burst = (
            0.50 * np.sin(2 * np.pi * f0 * t[m])
            + 0.30 * np.sin(2 * np.pi * 2 * f0 * t[m])
            + 0.15 * np.sin(2 * np.pi * 3 * f0 * t[m])
        )
        signal[m] = burst
    return signal


def mix_at_snr(clean: np.ndarray, noise: np.ndarray, target_snr_db: float) -> np.ndarray:
    clean_power = np.mean(clean ** 2)
    noise_power = np.mean(noise ** 2) + 1e-12
    scale = np.sqrt(clean_power / (noise_power * (10 ** (target_snr_db / 10.0))))
    return clean + noise * scale


def main():
    sr = 16000
    duration = 4.0
    clean = make_synthetic_speech(sr, duration)
    rng = np.random.default_rng(42)
    # Broadband noise + low-frequency 50 Hz rumble
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    raw_noise = rng.standard_normal(len(t)) + 0.8 * np.sin(2 * np.pi * 50 * t)

    c_dsp = CBiquadDSP()
    c_dsp.init_highpass(float(sr), 80.0, 0.7071)

    print(f"{'Input SNR':>10} | {'Output SNR':>10} | {'Gain (dB)':>9} | {'C+DSP RTF':>10}")
    print("-" * 49)

    sample_noisy = None
    sample_enhanced = None

    for snr_db in (0.0, 5.0, 10.0):
        noisy = mix_at_snr(clean, raw_noise, snr_db)

        t0 = time.perf_counter()
        c_dsp.reset()
        hp_out = c_dsp.process(noisy)
        enhanced = spectral_subtraction(hp_out, sample_rate=sr)
        elapsed = time.perf_counter() - t0

        rtf = elapsed / duration
        snr_in = compute_snr(clean, noisy)
        c_dsp.reset()
        clean_ref = c_dsp.process(clean)  # same HPF phase shift as the processed path
        snr_out = compute_snr(clean_ref, enhanced)
        print(f"{snr_in:9.2f}  | {snr_out:9.2f}  | {snr_out - snr_in:+8.2f}  | {rtf:9.4f}x")

        if snr_db == 5.0:
            sample_noisy = noisy
            sample_enhanced = enhanced

    # Save sample WAVs and spectrogram comparison
    Path("data").mkdir(exist_ok=True)
    Path("plots").mkdir(exist_ok=True)
    sf.write("data/noisy_5db.wav", sample_noisy, sr)
    sf.write("data/enhanced_5db.wav", sample_enhanced, sr)

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    axes[0].specgram(sample_noisy, NFFT=512, Fs=sr, noverlap=256, cmap="magma")
    axes[0].set_title("Noisy Input (5 dB SNR + 50 Hz Rumble)")
    axes[0].set_ylabel("Frequency (Hz)")

    axes[1].specgram(sample_enhanced, NFFT=512, Fs=sr, noverlap=256, cmap="magma")
    axes[1].set_title("Enhanced Output (C Biquad HPF + Spectral Subtraction)")
    axes[1].set_ylabel("Frequency (Hz)")
    axes[1].set_xlabel("Time (s)")

    plt.tight_layout()
    plt.savefig("plots/spectrogram_comparison.png", dpi=150)
    print("\nSaved data/noisy_5db.wav, data/enhanced_5db.wav, and plots/spectrogram_comparison.png")


if __name__ == "__main__":
    main()
