"""
Compare the Python NLMS reference with the C float and C fixed-point (Q15) versions.

For each room: ERLE while only the far end talks, the difference between C float and
Python output, and processing cost per sample (and as % of one CPU core at 16 kHz).
"""
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from c_aec import nlms_c_float, nlms_c_q15
from nlms import nlms_aec

DATA = Path("aec_data")
L, MU = 1024, 0.5


def erle_db(echo, mic, e, a, b):
    """ERLE from the output: echo power / residual echo power, with residual = e - (mic - echo)."""
    resid = e[a:b] - (mic[a:b] - echo[a:b])
    return 10 * np.log10(np.sum(echo[a:b] ** 2) / (np.sum(resid ** 2) + 1e-12))


def main():
    rows = []
    for room_dir in sorted(p for p in DATA.iterdir() if p.is_dir()):
        info = json.loads((room_dir / "info.json").read_text())
        fs = info["fs"]
        far, _ = sf.read(room_dir / "far.wav")
        mic, _ = sf.read(room_dir / "mic.wav")
        echo, _ = sf.read(room_dir / "echo.wav")
        a, b = 2 * fs, int(info["double_talk_s"][0] * fs)

        t0 = time.perf_counter(); e_py, _, _ = nlms_aec(far, mic, L=L, mu=MU); t_py = time.perf_counter() - t0
        t0 = time.perf_counter(); e_f = nlms_c_float(far, mic, L=L, mu=MU); t_f = time.perf_counter() - t0
        t0 = time.perf_counter(); e_q = nlms_c_q15(far, mic, L=L, mu=MU); t_q = time.perf_counter() - t0

        n = len(mic)
        for name, e, t in [("Python float64", e_py, t_py), ("C float32", e_f, t_f), ("C fixed Q15", e_q, t_q)]:
            rows.append({
                "room": room_dir.name, "version": name,
                "erle_db": erle_db(echo, mic, e, a, b),
                "max_diff_vs_python": float(np.max(np.abs(e - e_py))),
                "us_per_sample": 1e6 * t / n,
                "cpu_pct_at_16k": 100 * t / (n / fs),
            })

    print(f"L = {L} taps, mu = {MU}")
    print(f"{'room':8s} {'version':15s} {'ERLE':>6s} {'max diff':>9s} {'us/sample':>10s} {'CPU @16k':>9s}")
    for r in rows:
        print(f"{r['room']:8s} {r['version']:15s} {r['erle_db']:6.1f} {r['max_diff_vs_python']:9.4f} "
              f"{r['us_per_sample']:10.2f} {r['cpu_pct_at_16k']:8.1f}%")
    Path("aec_results").mkdir(exist_ok=True)
    Path("aec_results/c_summary.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
