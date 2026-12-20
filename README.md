# Real-Time Audio DSP Bench (`realtime-audio-dsp-bench`)

A lightweight **C + Python** audio signal-processing benchmark built to evaluate noise reduction for speech and voice communication in noisy environments.

Implements a **Direct Form II Transposed Biquad High-Pass Filter** and **RMS Energy Detector** in pure C (`libdsp.dll`, zero external dependencies) wrapped via Python `ctypes`, paired with frame-based spectral subtraction, automated `pytest` validation, and objective SNR / real-time factor (RTF) benchmarking.

## Benchmark Results (4 s, 16 kHz Mono)

| Input SNR (dB) | Output SNR (dB) | SNR Gain (dB) | C+DSP RTF |
| ---: | ---: | ---: | ---: |
| 0.00 | 4.70 | +4.70 | 0.0051x |
| 5.00 | 5.08 | +0.08 | 0.0044x |
| 10.00 | 5.16 | -4.84 | 0.0044x |

*Note: Runs over 200x faster than real time (`0.0044x` RTF). At high input SNR (10 dB), aggressive magnitude subtraction (`alpha=1.5`) introduces mild speech distortion that reduces raw sample-level SNR—highlighting the classic noise-suppression vs. speech-distortion tradeoff.*

## Spectrogram Comparison (5 dB SNR + 50 Hz Rumble)
![Spectrogram Comparison](plots/spectrogram_comparison.png)

## Build & Run (Windows / MinGW-w64)
```powershell
# 1. Compile C library
cd c_dsp
gcc -O2 -Wall -Wextra -shared -o libdsp.dll biquad.c -lm
cd ..

# 2. Install Python dependencies
pip install -r requirements.txt

# 3. Run automated tests (verifies 0.0 max diff between Python and C)
python -m pytest -v

# 4. Run benchmark & generate spectrogram
python -m src.evaluate