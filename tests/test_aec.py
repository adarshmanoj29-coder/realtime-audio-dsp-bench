"""Tests for the echo cancellers: Python NLMS, PBFDAF, and the C float / Q15 versions."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "aec"))

from c_aec import nlms_c_float, nlms_c_q15  # noqa: E402
from fdaf import run_pbfdaf  # noqa: E402
from nlms import nlms_aec  # noqa: E402

FS = 16000


def make_echo_case(seed=0, seconds=3.0, taps=256):
    """Coloured-noise far end through a random decaying echo path, plus a little noise."""
    rng = np.random.default_rng(seed)
    n = int(seconds * FS)
    far = np.convolve(rng.standard_normal(n), [1.0, 0.7, 0.3], mode="same")
    far *= 0.3 / np.max(np.abs(far))
    h = rng.standard_normal(taps) * np.exp(-np.arange(taps) / 40.0) * 0.1
    echo = np.convolve(far, h)[:n]
    mic = echo + 1e-4 * rng.standard_normal(n)
    return far, mic, echo


def erle_db(echo, e, start):
    """Near-end is silent here, so the whole output is residual echo (+ tiny noise)."""
    resid = e[start:]
    return 10 * np.log10(np.sum(echo[start:] ** 2) / np.sum(resid ** 2))


def test_python_nlms_converges():
    far, mic, echo = make_echo_case()
    e, _, _ = nlms_aec(far, mic, L=256)
    assert erle_db(echo, e, FS) > 25


def test_pbfdaf_converges():
    far, mic, echo = make_echo_case()
    e, _ = run_pbfdaf(far, mic, block=64, partitions=4)
    assert erle_db(echo[: len(e)], e, FS) > 25


def test_c_float_matches_python():
    far, mic, _ = make_echo_case(seconds=1.0)
    e_py, _, _ = nlms_aec(far, mic, L=256)
    e_c = nlms_c_float(far, mic, L=256)
    assert np.max(np.abs(e_py - e_c)) < 1e-3


def test_c_q15_close_to_float():
    far, mic, echo = make_echo_case()
    e_f = nlms_c_float(far, mic, L=256)
    e_q = nlms_c_q15(far, mic, L=256)
    assert abs(erle_db(echo, e_f, FS) - erle_db(echo, e_q, FS)) < 3.0
    assert np.sqrt(np.mean((e_f - e_q) ** 2)) < 10 / 32767     # within ~10 LSB rms


def test_c_q15_zero_input_gives_zero_output():
    z = np.zeros(4000)
    assert np.all(nlms_c_q15(z, z, L=256) == 0)


def test_c_q15_full_scale_does_not_overflow():
    rng = np.random.default_rng(1)
    far = np.sign(rng.standard_normal(8000)) * 0.999
    mic = -far
    e = nlms_c_q15(far, mic, L=256)
    assert np.all(np.isfinite(e)) and np.max(np.abs(e)) <= 1.0 + 1e-9
