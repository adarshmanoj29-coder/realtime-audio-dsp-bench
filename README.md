# Real-Time Audio DSP Bench (`realtime-audio-dsp-bench`)

Speakerphone-style **acoustic echo cancellation (AEC)** and noise reduction, built from a
Python prototype down to **fixed-point C**, and evaluated on simulated rooms with real speech.

- **Echo cancellers:** time-domain NLMS, NLMS + Geigel double-talk detector, partitioned-block
  frequency-domain adaptive filter (PBFDAF), and PBFDAF with a foreground/background two-filter structure
- **Embedded-style C:** streaming NLMS in 32-bit float and **Q15 fixed-point** (Q30 taps, 64-bit
  accumulators), built with `make`, called from Python via `ctypes`
- **Evaluation:** ERLE, near-end SNR and **STOI** during double-talk, recovery after an echo-path
  change, processing cost; 11 `pytest` tests (C/Python parity, fixed-point accuracy, overflow)
- **Earlier part:** C biquad high-pass filter + STFT spectral subtraction benchmark (see below)

## Test setup

`aec/simulate.py` builds three rooms with `pyroomacoustics` (image-source method) and a speakerphone
whose microphone sits 10 cm from its loudspeaker:

| Room | Size (m) | RT60 |
| --- | --- | ---: |
| office | 5 x 4 x 3 | 0.2 s |
| meeting | 7 x 5 x 3 | 0.5 s |
| reverb | 10 x 8 x 4 | 0.9 s |

Each 12 s, 16 kHz scenario uses real speech from **Mini LibriSpeech** (dev-clean-2) and contains:
far-end-only speech, **double-talk** from 5 to 8 s (near-end talker 5 dB *quieter* than the echo),
an **echo-path change** at 9 s (loudspeaker moved by about 40 cm), and background noise at 30 dB SNR.
The echo path has 6 dB of echo return loss. Ground-truth echo and near-end signals are saved, so all
metrics are measured against the true components.

## Results: echo cancellation (1024-tap filters)

| Room | Variant | ERLE (dB) | ERLE after path change (dB) | Near-end SNR in double-talk (dB) | STOI in double-talk | Time for 12 s (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| meeting | mic, no AEC | - | - | -5.0 | 0.57 | - |
| meeting | NLMS | 24.7 | 13.9 | 0.2 | 0.71 | 1.50 |
| meeting | NLMS + Geigel | 15.7 | 14.6 | -2.9 | 0.74 | 1.18 |
| meeting | PBFDAF | 20.0 | 7.3 | 2.3 | 0.78 | 0.09 |
| meeting | **PBFDAF two-filter** | 19.9 | 5.4 | **11.9** | **0.90** | 0.13 |
| office | mic, no AEC | - | - | -5.0 | 0.64 | - |
| office | NLMS | 30.9 | 15.1 | -0.1 | 0.79 | 1.47 |
| office | NLMS + Geigel | 22.3 | 16.0 | 3.9 | 0.83 | 1.19 |
| office | PBFDAF | 33.5 | 9.6 | 4.4 | 0.84 | 0.11 |
| office | **PBFDAF two-filter** | 32.3 | 7.2 | **22.7** | **0.98** | 0.13 |
| reverb | mic, no AEC | - | - | -5.0 | 0.45 | - |
| reverb | NLMS | 22.2 | 12.7 | -0.2 | 0.66 | 1.49 |
| reverb | NLMS + Geigel | 15.2 | 13.1 | -3.5 | 0.64 | 1.16 |
| reverb | PBFDAF | 20.0 | 8.0 | 0.6 | 0.65 | 0.10 |
| reverb | **PBFDAF two-filter** | 20.3 | 6.8 | **13.4** | **0.86** | 0.13 |

![ERLE over time, meeting room](docs/compare_meeting.png)

**What the results show**

- Plain NLMS removes 22-31 dB of echo, but during double-talk the near-end speech drives the filter
  away from the echo path (ERLE collapses inside the orange region of the plot).
- The **Geigel detector misses about 40% of double-talk** in this setup: with the near-end talker 5 dB
  below the echo, the mic peak rarely exceeds half the far-end peak. Its false alarms also slow
  convergence (lower ERLE).
- The **two-filter PBFDAF** keeps a good echo-path estimate through double-talk without an explicit
  detector: near-end SNR improves by **12-23 dB** over NLMS and STOI rises to 0.86-0.98, at about
  **11x less compute** than time-domain NLMS.
- Trade-off: the frequency-domain variants re-converge more slowly after the echo-path change
  (5-10 dB vs 13-16 dB for NLMS over the following 2 s).

## Results: C implementation (NLMS, 1024 taps)

| Version | ERLE meeting / office / reverb (dB) | Max difference vs Python | Time per sample | CPU at 16 kHz |
| --- | --- | ---: | ---: | ---: |
| Python float64 (reference) | 24.7 / 30.9 / 22.2 | - | 7.7 us | 12.4% |
| C float32 | 24.7 / 30.9 / 22.2 | < 0.0001 | 1.1 us | 1.8% |
| **C fixed-point Q15** | 24.7 / 30.9 / 22.2 | 0.0001 | 2.1 us | 3.3% |

The Q15 version uses 16-bit samples, Q30 filter taps, 64-bit accumulators and one 64-bit division per
sample (normalised step size). Its output stays within about half a quantisation step (rms) of the
float version. Timings are on a desktop x86 CPU, not a DSP.

## How it works

- **NLMS** (`aec/nlms.py`, `aec_c/nlms_aec.c`): adaptive FIR filter `w` estimates the echo path;
  `e = d - w^T x`, update `w += mu * e * x / (x^T x + eps)`. The regulariser `eps` stops the update
  from exploding when the far end is silent.
- **Geigel DTD** (`aec/nlms.py`): flags double-talk when `|mic| > 0.5 * max|far|` over the filter
  length, with a 15 ms hangover; adaptation is frozen while it is on.
- **PBFDAF** (`aec/fdaf.py`): overlap-save, 256-sample blocks, 4 partitions (1024 taps), per-bin power
  normalisation and the gradient constraint.
- **Two-filter structure** (`aec/fdaf.py`): a background filter always adapts; the foreground filter
  produces the output and is replaced by the background only when the background error is clearly
  lower. If the background diverges (error above the mic level and twice the foreground error), it is
  reset to the foreground.

## Earlier part: biquad high-pass + spectral subtraction

A Direct Form II Transposed biquad high-pass filter and an RMS level function in C, combined with STFT
spectral subtraction, on a synthetic test signal (harmonic bursts + white noise + 50 Hz rumble):

| Input SNR (dB) | Output SNR (dB) | SNR gain (dB) |
| ---: | ---: | ---: |
| 0.00 | 11.52 | +11.52 |
| 5.00 | 16.22 | +11.22 |
| 10.00 | 20.98 | +10.98 |

Output SNR is measured against the high-pass-filtered clean signal, so the filter's phase shift is not
counted as noise.

## Build & Run

### Windows (MinGW-w64)

```powershell
pip install -r requirements.txt
cd c_dsp; mingw32-make; cd ..
cd aec_c; mingw32-make; cd ..
python -m pytest -v
python -m src.evaluate            # biquad + spectral subtraction benchmark
python aec\simulate.py            # needs Mini LibriSpeech in speech_data/ (see below)
python aec\run_aec.py             # echo-canceller comparison, plots in aec_results/
python aec\run_c_aec.py           # Python vs C float vs C Q15
```

### Linux / macOS

```bash
pip install -r requirements.txt
make -C c_dsp && make -C aec_c
python -m pytest -v
python -m src.evaluate
python aec/simulate.py && python aec/run_aec.py && python aec/run_c_aec.py
```

**Speech data:** download `dev-clean-2.tar.gz` (Mini LibriSpeech, about 126 MB) from
[OpenSLR resource 31](https://www.openslr.org/31/) and extract it into `speech_data/`.

## Project Structure

```text
aec/        simulate.py     room simulation (3 rooms, double-talk, echo-path change)
            nlms.py         NLMS + Geigel double-talk detector
            fdaf.py         PBFDAF + two-filter structure
            run_aec.py      comparison of all variants: ERLE, near-end SNR, STOI, plots
            c_aec.py        ctypes wrapper for the C echo cancellers
            run_c_aec.py    Python vs C float vs C Q15
            run_nlms.py     first NLMS/Geigel baseline experiment
aec_c/      nlms_aec.c/.h   streaming NLMS in float and Q15 fixed-point, Makefile
c_dsp/      biquad.c/.h     biquad high-pass + RMS in C, Makefile
src/        c_wrapper.py, dsp_baseline.py, evaluate.py   biquad + spectral subtraction benchmark
tests/      test_aec.py, test_dsp.py                     11 pytest tests
docs/       compare_meeting.png
```

## Limitations and Next Steps

- Simulated shoebox rooms with one speakerphone geometry; no real recordings yet.
- 1024 taps (64 ms) is shorter than the reverberant tails at RT60 0.5-0.9 s, which limits ERLE there.
- Faster re-convergence of the frequency-domain filter after echo-path changes (step-size control).
- No residual echo suppression stage yet (Wiener-type post-filter).
- PESQ is not included (the `pesq` package has no Windows wheel); STOI and SNR are used instead.
- The fixed-point port covers NLMS; a fixed-point PBFDAF needs a fixed-point FFT.
- A short MUSHRA-style listening test of the output signals is planned.
