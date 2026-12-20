# Real-Time Audio DSP Bench (`realtime-audio-dsp-bench`)

A small **C + Python** audio DSP benchmark for noise reduction in voice signals.

A Direct Form II Transposed **biquad high-pass filter** and an **RMS level** function are written in plain C (no external dependencies), built as a shared library (`libdsp.dll` on Windows, `libdsp.so` on Linux) and called from Python via `ctypes`. They are combined with STFT **spectral subtraction**, `pytest` checks that the C and Python implementations match, and an objective **SNR / real-time factor (RTF)** benchmark.

> **Test signal:** synthetic harmonic bursts (160-220 Hz fundamentals plus two harmonics) mixed with white noise and a 50 Hz rumble. Real speech recordings and PESQ/STOI metrics are planned next.

## Benchmark Results (4 s, 16 kHz mono, synthetic signal)

| Input SNR (dB) | Output SNR (dB) | SNR Gain (dB) | RTF |
| ---: | ---: | ---: | ---: |
| 0.00 | 11.52 | +11.52 | 0.0046x |
| 5.00 | 16.22 | +11.22 | 0.0044x |
| 10.00 | 20.98 | +10.98 | 0.0044x |

*Output SNR is measured against the high-pass-filtered clean signal, so the filter's phase shift is not counted as noise. The pipeline gives about +11 dB SNR gain at every input level. RTF covers the whole chain (C high-pass + Python spectral subtraction), processed offline on a desktop CPU.*

## Spectrogram Comparison (5 dB SNR + 50 Hz Rumble)

![Spectrogram Comparison](plots/spectrogram_comparison.png)

## Build & Run

### Windows (MinGW-w64)

```powershell
cd c_dsp
mingw32-make
cd ..
pip install -r requirements.txt
python -m pytest -v
python -m src.evaluate
```

### Linux / macOS

```bash
cd c_dsp && make && cd ..
pip install -r requirements.txt
python -m pytest -v
python -m src.evaluate
```

## Project Structure

```text
c_dsp/      biquad.c, biquad.h, Makefile    C filter + RMS, built as a shared library
src/        c_wrapper.py                    ctypes wrapper for the C library
            dsp_baseline.py                 Python reference biquad + spectral subtraction
            evaluate.py                     SNR / RTF benchmark, WAVs and spectrogram
tests/      test_dsp.py                     C/Python parity, stability, SNR tests
```

## Limitations and Next Steps

- Synthetic test signal; real speech plus PESQ/STOI evaluation to come.
- Noise spectrum is estimated from the first 10 frames only, so it assumes stationary noise.
- Spectral subtraction runs offline on the whole file, not frame by frame as a stream.
- C code uses double precision; a fixed-point (Q15) port is planned.
- Planned extension: acoustic echo cancellation (NLMS / frequency-domain adaptive filter) with double-talk detection.