"""
Compare echo-canceller variants on every simulated room.

Variants
  NLMS                 time-domain NLMS, 1024 taps, always adapting
  NLMS + Geigel        NLMS frozen while the Geigel detector flags double-talk
  PBFDAF               frequency-domain filter, 1024 taps, always adapting
  PBFDAF two-filter    frequency-domain filter with foreground/background structure

Metrics
  ERLE (dB)            echo removed while only the far end talks (2 s to double-talk start)
  ERLE after change    echo removed from 1 s after the echo-path change to the end
  near SNR in DT (dB)  near-end speech vs everything else in the output during double-talk
                       (the mic input itself is about -5 dB here)
  STOI in DT           speech intelligibility of the near-end talker in the output during
                       double-talk (0 to 1, higher is better), using the clean near-end as reference
  time (s)             processing time for the 12 s file on this computer
Outputs: aec_results/compare_<room>.png, aec_results/out_<room>_<variant>.wav, summary json.
"""
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from pystoi import stoi

from fdaf import run_pbfdaf
from nlms import geigel_dtd, nlms_aec

DATA = Path("aec_data")
OUT = Path("aec_results")
L = 1024


def smooth_power(x, fs, win_s=0.1):
    k = int(win_s * fs)
    return np.convolve(x ** 2, np.ones(k) / k, mode="same")


def erle_curve(echo, y, fs):
    return 10 * np.log10((smooth_power(echo, fs) + 1e-12) / (smooth_power(echo - y, fs) + 1e-12))


def db_ratio(sig, err):
    return 10 * np.log10(np.sum(sig ** 2) / (np.sum(err ** 2) + 1e-12))


def variants(far, mic):
    dtd = geigel_dtd(far, mic, L)
    return {
        "NLMS": lambda: nlms_aec(far, mic, L=L, mu=0.5)[:2],
        "NLMS + Geigel": lambda: nlms_aec(far, mic, L=L, mu=0.5, freeze=dtd)[:2],
        "PBFDAF": lambda: run_pbfdaf(far, mic, block=256, partitions=L // 256, mu=0.5),
        "PBFDAF two-filter": lambda: run_pbfdaf(far, mic, block=256, partitions=L // 256,
                                                mu=0.5, two_filter=True),
    }


def main():
    OUT.mkdir(exist_ok=True)
    rows = []
    for room_dir in sorted(p for p in DATA.iterdir() if p.is_dir()):
        info = json.loads((room_dir / "info.json").read_text())
        fs = info["fs"]
        far, _ = sf.read(room_dir / "far.wav")
        mic, _ = sf.read(room_dir / "mic.wav")
        echo, _ = sf.read(room_dir / "echo.wav")
        near, _ = sf.read(room_dir / "near.wav")
        dt_a, dt_b = (int(t * fs) for t in info["double_talk_s"])
        change = int(info["path_change_s"] * fs)

        rows.append({
            "room": room_dir.name, "rt60": info["rt60_target_s"], "variant": "mic (no AEC)",
            "erle_db": 0.0, "erle_after_change_db": 0.0,
            "near_snr_dt_db": db_ratio(near[dt_a:dt_b], mic[dt_a:dt_b] - near[dt_a:dt_b]),
            "stoi_dt": stoi(near[dt_a:dt_b], mic[dt_a:dt_b], fs),
            "time_s": 0.0,
        })
        t = np.arange(len(mic)) / fs
        fig, ax = plt.subplots(figsize=(11, 4.5))
        for name, run in variants(far, mic).items():
            t0 = time.perf_counter()
            e, y = run()
            elapsed = time.perf_counter() - t0
            n = len(e)                       # block methods may drop the last partial block
            ec, nr = echo[:n], near[:n]
            rows.append({
                "room": room_dir.name, "rt60": info["rt60_target_s"], "variant": name,
                "erle_db": db_ratio(ec[2 * fs:dt_a], ec[2 * fs:dt_a] - y[2 * fs:dt_a]),
                "erle_after_change_db": db_ratio(ec[change + fs:], ec[change + fs:] - y[change + fs:]),
                "near_snr_dt_db": db_ratio(nr[dt_a:dt_b], e[dt_a:dt_b] - nr[dt_a:dt_b]),
                "stoi_dt": stoi(nr[dt_a:dt_b], e[dt_a:dt_b], fs),
                "time_s": elapsed,
            })
            ax.plot(t[:n], erle_curve(ec, y, fs), lw=0.8, label=name)
            slug = name.lower().replace(" + ", "_").replace(" ", "_").replace("-", "_")
            sf.write(OUT / f"out_{room_dir.name}_{slug}.wav", e, fs)
        ax.axvspan(*info["double_talk_s"], color="orange", alpha=0.15)
        ax.axvline(info["path_change_s"], color="red", ls="--", lw=1)
        ax.set_ylim(-20, 45)
        ax.set_xlabel("time (s)")
        ax.set_ylabel("ERLE (dB)")
        ax.set_title(f"{room_dir.name} (RT60 {info['rt60_target_s']} s): orange = double-talk, "
                     f"red = echo-path change")
        ax.legend(loc="upper right", ncol=2, fontsize=8)
        fig.tight_layout()
        fig.savefig(OUT / f"compare_{room_dir.name}.png", dpi=120)
        plt.close(fig)

    print(f"{'room':8s} {'variant':18s} {'ERLE':>6s} {'after':>7s} {'near SNR':>9s} {'STOI':>6s} {'time':>6s}")
    print(f"{'':8s} {'':18s} {'(dB)':>6s} {'change':>7s} {'in DT':>9s} {'in DT':>6s} {'(s)':>6s}")
    for r in rows:
        print(f"{r['room']:8s} {r['variant']:18s} {r['erle_db']:6.1f} {r['erle_after_change_db']:7.1f} "
              f"{r['near_snr_dt_db']:9.1f} {r['stoi_dt']:6.2f} {r['time_s']:6.2f}")
    (OUT / "aec_summary.json").write_text(json.dumps(rows, indent=2))
    print(f"\nPlots and output audio saved in {OUT}/")


if __name__ == "__main__":
    main()
