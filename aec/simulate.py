"""
Simulate speakerphone recordings for acoustic echo cancellation (AEC) experiments.

For each room, the loudspeaker plays far-end speech, the room adds echo,
and a near-end talker speaks part of the time. Background noise is added.

Outputs per scenario (16 kHz WAV, in aec_data/<room>/):
  far.wav   - far-end signal sent to the loudspeaker (the AEC reference input)
  mic.wav   - microphone signal = echo + near-end speech + noise
  echo.wav  - echo component alone (ground truth, for ERLE)
  near.wav  - near-end speech as it arrives at the mic (ground truth, for PESQ/STOI)
  info.json - room settings, timing of double-talk and echo-path change
"""
import json
import random
from pathlib import Path

import numpy as np
import pyroomacoustics as pra
import soundfile as sf

FS = 16000
DURATION_S = 12.0
SPEECH_DIR = Path("speech_data")
OUT_DIR = Path("aec_data")

# name: (room dimensions in m, target RT60 in s)
ROOMS = {
    "office":   ([5.0, 4.0, 3.0], 0.2),
    "meeting":  ([7.0, 5.0, 3.0], 0.5),
    "reverb":   ([10.0, 8.0, 4.0], 0.9),
}

LOUDSPEAKER_POS_A = [2.0, 2.0, 1.0]   # speakerphone on the table
LOUDSPEAKER_POS_B = [2.3, 1.7, 1.0]   # device moved -> echo path change
MIC_POS = [2.1, 2.0, 1.0]             # mic 10 cm from loudspeaker
TALKER_POS = [3.2, 2.6, 1.5]          # near-end person in the room

DOUBLE_TALK = (5.0, 8.0)   # seconds where near-end person also speaks
PATH_CHANGE_S = 9.0        # loudspeaker moves at this time
NOISE_SNR_DB = 30.0        # background noise relative to the mic signal
ERL_DB = 6.0               # echo return loss: echo is 6 dB quieter than the far-end reference
SER_DB = -5.0              # near-end speech to echo ratio during double-talk (echo 5 dB louder)


def speakers(speech_dir: Path) -> dict:
    """Group .flac files by speaker ID (LibriSpeech: <spk>/<chapter>/<file>.flac)."""
    groups = {}
    for f in sorted(speech_dir.rglob("*.flac")):
        spk = f.parent.parent.name
        groups.setdefault(spk, []).append(f)
    return groups


def concat_speech(files, length, rng):
    """Concatenate random utterances of one speaker until `length` samples."""
    out = np.zeros(0)
    files = list(files)
    rng.shuffle(files)
    i = 0
    while out.size < length:
        x, fs = sf.read(files[i % len(files)])
        assert fs == FS, f"expected {FS} Hz, got {fs}"
        out = np.concatenate([out, x, np.zeros(int(0.2 * FS))])
        i += 1
    return out[:length]


def room_rirs(dim, rt60):
    """RIRs from loudspeaker A, loudspeaker B and the talker to the mic."""
    absorption, max_order = pra.inverse_sabine(rt60, dim)
    room = pra.ShoeBox(dim, fs=FS, materials=pra.Material(absorption), max_order=max_order)
    for pos in (LOUDSPEAKER_POS_A, LOUDSPEAKER_POS_B, TALKER_POS):
        room.add_source(pos)
    room.add_microphone(MIC_POS)
    room.compute_rir()
    return [np.asarray(room.rir[0][s]) for s in range(3)]


def convolve(x, h, n):
    return np.convolve(x, h)[:n]


def main(seed: int = 0):
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    n = int(DURATION_S * FS)

    groups = speakers(SPEECH_DIR)
    if len(groups) < 2:
        raise SystemExit(f"Need speech from at least 2 speakers in {SPEECH_DIR}/")
    far_spk, near_spk = rng.sample(sorted(groups), 2)

    far = concat_speech(groups[far_spk], n, rng)
    near_dry = np.zeros(n)
    a, b = (int(t * FS) for t in DOUBLE_TALK)
    near_dry[a:b] = concat_speech(groups[near_spk], b - a, rng)

    far *= 0.5 / (np.max(np.abs(far)) + 1e-12)
    near_dry *= 0.5 / (np.max(np.abs(near_dry)) + 1e-12)

    for name, (dim, rt60) in ROOMS.items():
        rir_a, rir_b, rir_talker = room_rirs(dim, rt60)

        # echo path change: before PATH_CHANGE_S use loudspeaker A, after use B
        c = int(PATH_CHANGE_S * FS)
        echo = convolve(far, rir_a, n)
        echo[c:] = convolve(far, rir_b, n)[c:]

        # set the reference level so the echo path has ERL_DB of loss (needed by the Geigel detector)
        erl_now = 10 * np.log10(np.mean(far**2) / np.mean(echo**2))
        far_ref = far * 10 ** ((ERL_DB - erl_now) / 20)

        near = convolve(near_dry, rir_talker, n)
        # set near-end level so near/echo power during double-talk equals SER_DB
        ser_now = np.mean(near[a:b] ** 2) / np.mean(echo[a:b] ** 2)
        near *= np.sqrt(10 ** (SER_DB / 10) / ser_now)
        clean_mic = echo + near
        noise = np_rng.standard_normal(n)
        noise *= np.sqrt(np.mean(clean_mic**2) / (10 ** (NOISE_SNR_DB / 10)) / np.mean(noise**2))
        mic = clean_mic + noise

        peak = max(np.max(np.abs(mic)), np.max(np.abs(far_ref)))
        scale = 0.9 / peak  # same scale for all files keeps them consistent

        out = OUT_DIR / name
        out.mkdir(parents=True, exist_ok=True)
        for fname, sig in [("far", far_ref), ("mic", mic), ("echo", echo), ("near", near)]:
            sf.write(out / f"{fname}.wav", sig * scale, FS)

        info = {
            "room_dim_m": dim, "rt60_target_s": rt60,
            "fs": FS, "duration_s": DURATION_S,
            "far_speaker": far_spk, "near_speaker": near_spk,
            "double_talk_s": DOUBLE_TALK, "path_change_s": PATH_CHANGE_S,
            "noise_snr_db": NOISE_SNR_DB, "erl_db": ERL_DB,
            "ser_db": round(10 * np.log10(np.mean(near[a:b]**2) / np.mean(echo[a:b]**2)), 1),
        }
        (out / "info.json").write_text(json.dumps(info, indent=2))
        print(f"{name:8s} RT60={rt60}s  near/echo during double-talk = {info['ser_db']} dB  -> {out}/")


if __name__ == "__main__":
    main()
