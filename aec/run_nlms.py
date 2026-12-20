"""
Run the NLMS echo canceller on every simulated room and report the results.

Metrics
  ERLE (echo return loss enhancement) = 10*log10( E[echo^2] / E[(echo - y)^2] )
      how many dB of echo the canceller removes; computed from the true echo
  Near-end SNR during double-talk     = how clean the near-end speech is in the output
Outputs: aec_results/erle_<room>.png, aec_results/out_<room>.wav, a summary table.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

from nlms import geigel_dtd, nlms_aec

DATA = Path("aec_data")
OUT = Path("aec_results")
L, MU = 1024, 0.5


def smooth_power(x, fs, win_s=0.1):
    k = int(win_s * fs)
    return np.convolve(x**2, np.ones(k) / k, mode="same")


def erle_curve(echo, y, fs):
    return 10 * np.log10((smooth_power(echo, fs) + 1e-12) / (smooth_power(echo - y, fs) + 1e-12))


def db_ratio(sig, err):
    return 10 * np.log10(np.sum(sig**2) / (np.sum(err**2) + 1e-12))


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

        dtd = geigel_dtd(far, mic, L)
        # far end counts as active where its recent peak is above 10% of its overall peak
        far_peak = np.convolve(np.abs(far), np.ones(L), mode="full")[:len(far)] / L
        far_active = far_peak > 0.1 * far_peak.max()
        single_talk = far_active.copy()
        single_talk[dt_a:dt_b] = False
        single_talk[:fs] = False
        results = {}
        for label, freeze in [("no DTD", None), ("Geigel DTD", dtd)]:
            e, y, _ = nlms_aec(far, mic, L=L, mu=MU, freeze=freeze)
            results[label] = (e, y)

        e, y = results["Geigel DTD"]
        sf.write(OUT / f"out_{room_dir.name}.wav", e, fs)

        def seg(a, b):  # mean ERLE (dB) over a far-end-only segment
            return db_ratio(echo[a:b], echo[a:b] - y[a:b])

        for label, (e_, y_) in results.items():
            noise_and_near = near[dt_a:dt_b]
            rows.append({
                "room": room_dir.name, "rt60": info["rt60_target_s"], "variant": label,
                "erle_steady_db": db_ratio(echo[2 * fs:dt_a], echo[2 * fs:dt_a] - y_[2 * fs:dt_a]),
                "erle_after_change_db": db_ratio(echo[change + fs:], echo[change + fs:] - y_[change + fs:]),
                "near_snr_dt_db": db_ratio(noise_and_near, e_[dt_a:dt_b] - noise_and_near),
                "dtd_on_pct_in_dt": 100 * dtd[dt_a:dt_b].mean(),
                "dtd_false_pct": 100 * dtd[single_talk].mean(),
            })

        t = np.arange(len(mic)) / fs
        fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
        ax[0].plot(t, mic, lw=0.4, label="mic")
        ax[0].plot(t, results["Geigel DTD"][0], lw=0.4, label="AEC output")
        ax[0].legend(loc="upper right")
        ax[0].set_ylabel("amplitude")
        for label, (_, y_) in results.items():
            ax[1].plot(t, erle_curve(echo, y_, fs), lw=0.8, label=label)
        ax[1].set_ylabel("ERLE (dB)")
        ax[1].set_xlabel("time (s)")
        ax[1].legend(loc="lower right")
        for a in ax:
            a.axvspan(*info["double_talk_s"], color="orange", alpha=0.15)
            a.axvline(info["path_change_s"], color="red", ls="--", lw=1)
        ax[0].set_title(f"NLMS AEC, {room_dir.name} (RT60 {info['rt60_target_s']} s), "
                        f"L={L}, mu={MU}  |  orange = double-talk, red = echo-path change")
        fig.tight_layout()
        fig.savefig(OUT / f"erle_{room_dir.name}.png", dpi=120)
        plt.close(fig)

    hdr = f"{'room':8s} {'RT60':>5s} {'variant':11s} {'ERLE':>7s} {'ERLE after':>10s} {'near SNR':>9s} {'DTD on':>7s} {'DTD false':>9s}"
    print(hdr)
    print(f"{'':8s} {'(s)':>5s} {'':11s} {'(dB)':>7s} {'change(dB)':>10s} {'in DT(dB)':>9s} {'in DT':>7s} {'alarms':>9s}")
    for r in rows:
        print(f"{r['room']:8s} {r['rt60']:5.1f} {r['variant']:11s} {r['erle_steady_db']:7.1f} "
              f"{r['erle_after_change_db']:10.1f} {r['near_snr_dt_db']:9.1f} "
              f"{r['dtd_on_pct_in_dt']:6.0f}% {r['dtd_false_pct']:8.0f}%")
    (OUT / "nlms_summary.json").write_text(json.dumps(rows, indent=2))
    print(f"\nPlots and output audio saved in {OUT}/")


if __name__ == "__main__":
    main()
