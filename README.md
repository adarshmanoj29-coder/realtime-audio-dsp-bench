# Real-Time Audio DSP Bench (`realtime-audio-dsp-bench`)

A lightweight **C + Python** audio signal-processing benchmark built to evaluate noise reduction for speech and voice communication in noisy environments.

Implements a **Direct Form II Transposed Biquad High-Pass Filter** and **RMS Energy Detector** in pure C (`libdsp.dll`, zero external dependencies) wrapped via Python `ctypes`, paired with frame-based spectral subtraction, automated `pytest` validation, and objective SNR / real-time factor (RTF) benchmarking.

## Benchmark Results (4 s, 16 kHz Mono)

| Input SNR (dB) | Output SNR (dB) | SNR Gain (dB) | C+DSP RTF |
| ---: | ---: | ---: | ---: |
| 0.00 | 11.52 | +11.52 | 0.0046x |
| 5.00 | 16.22 | +11.22 | 0.0044x |
| 10.00 | 20.98 | +10.98 | 0.0044x |

*Note: Output SNR is measured against the high-pass-filtered clean signal, so the filter's phase shift is not counted as noise. The pipeline gives about +11 dB SNR gain at every input level. RTF covers the whole chain (C high-pass + Python spectral subtraction), processed offline on a desktop CPU.*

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