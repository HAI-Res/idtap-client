"""The vocal voice: IDTAP's one Klatt voice (HAI-Res/idtap-klatt, Rust), shared with the web app and the Swift app.

A vocal track is described the way the voice's front end takes it (`sing::Track` in idtap-klatt): f0 and gain
every 10 ms, and one span per sounding trajectory with its vowel and consonants. A span carries what the
trajectory's own fields say (`vowel`, `start_consonant_ipa`, `end_consonant_ipa`, as projected from the
syllable tier for the legacy pack), and, where the piece has a syllable tier, the syllable's pack keys and
timing, so packs the legacy fields cannot carry (Jyutping, Kurmanji) are sung too and a Jyutping final follows
its measured formant track. The front end turns that into the 70 control rows of the Klatt-parameter model's
voice (the gestures are this package's own `gestures.py` rules, ported); the voice renders them at 44.1 kHz.

The library comes from the `idtap-klatt` package:

    pip install "idtap-klatt @ git+https://github.com/HAI-Res/idtap-klatt@<commit in KLATT_COMMIT>"

(a Rust toolchain builds it). Where it is not installed, `render.render_vocal` sings the track with the built-in
Python voice instead (`kernels.klatt_voice`, `gestures.py`, `consonants.py`, `vowels.py`), which is also the
reference the voice's front end is generated from and tested against, and what the Klatt corpus uses.
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import numpy as np

from ..enums import Instrument
from .. import syllables as SYL
from .control import SILENCE_ID, extract_track_control

SR = 44100
FRAME_RATE = 100.0
KLATT_COMMIT_FILE = os.path.join(os.path.dirname(__file__), "KLATT_COMMIT")


def _klatt():
    try:
        import idtap_klatt
    except ImportError as e:
        with open(KLATT_COMMIT_FILE) as f:
            commit = f.read().strip()
        raise ImportError(
            "IDTAP's Klatt voice is not installed: pip install "
            f"\"idtap-klatt @ git+https://github.com/HAI-Res/idtap-klatt@{commit}\" (needs Rust)") from e
    return idtap_klatt


HOP = 441       # samples per frame of rows from the front end (10 ms)
HOP_5MS = 225   # and from the 5 ms Klatt-parameter models (5.1 ms: 196 frames a second)


def render_rows(rows, hop: int = HOP, seed: int = 0, n: Optional[int] = None) -> np.ndarray:
    """Plays control rows through the voice: `rows` is (70, frames), a frame every `hop` samples at 44.1 kHz
    (`HOP_5MS` for rows written by the 5 ms models). Returns `n` float64 samples, by default the rows' own
    length. Raises ImportError where `idtap_klatt` is not installed."""
    rows = np.asarray(rows, dtype=np.float64)
    if rows.ndim != 2 or rows.shape[0] != 70:
        raise ValueError(f"rows must be (70, frames), got {rows.shape}")
    return _klatt().render_rows(rows, rows.shape[1] * int(hop) if n is None else int(n), seed=seed, hop=int(hop))


def available() -> bool:
    """Whether the `idtap_klatt` package can be imported."""
    try:
        _klatt()
    except ImportError:
        return False
    return True


def _key(x: Any) -> Optional[str]:
    """A pack key, or None for anything that is not a string."""
    return x if isinstance(x, str) else None


def _keys(x: Any) -> Any:
    """An onset or coda: a pack key or a cluster (list) of keys. Anything else is None: the voice rejects
    the whole track on a field of another type."""
    if isinstance(x, list):
        return x if x and all(isinstance(k, str) for k in x) else None
    return _key(x)


def _syllables(piece, inst_idx: int) -> Dict[str, Dict[str, Any]]:
    """trajectory uniqueId -> the syllable it is sung in (pack keys, timing, first/last), from the tier."""
    try:
        pack = piece._pack_or_none()
        view = piece._tier_view()
        track = view["phraseGrid"][inst_idx]
    except (AttributeError, IndexError, KeyError):
        return {}
    if pack is None or not SYL.vocal_track(view, inst_idx):
        return {}
    starts = dict(zip((t.unique_id for t in piece.all_trajectories(inst_idx, 0)), piece.traj_start_times(inst_idx, 0)))
    durs = {t.unique_id: t.dur_tot for t in piece.all_trajectories(inst_idx, 0)}
    out: Dict[str, Dict[str, Any]] = {}
    groups, _ = SYL.spans(track)
    for syl, trajs in groups:
        uids = [t["uniqueId"] for t in trajs]
        if not uids or uids[0] not in starts:
            continue
        lyric = syl.get("lyric")
        base = {"start": starts[uids[0]], "duration": sum(durs.get(u, 0.0) for u in uids), "pack": pack["id"],
                "onset": _keys(syl.get("onset")), "nucleus": _key(syl.get("nucleus")),
                "coda": _keys(syl.get("coda")),
                "lyric_vowel": _key(lyric.get("vowel")) if isinstance(lyric, dict) else None}
        for i, u in enumerate(uids):
            out[u] = dict(base, first=i == 0, last=i == len(uids) - 1)
    return out


def track_spec(piece, inst_idx: int, uniform_vowel: bool = False, consonants: bool = True,
               vowel_space=None) -> Dict[str, Any]:
    """The vocal track as the voice's front end takes it (idtap-klatt `sing::Track`)."""
    ctrl = extract_track_control(piece, inst_idx, 0, FRAME_RATE)
    try:
        trajs = piece.all_trajectories(inst_idx, 0)
    except (IndexError, KeyError):
        trajs = []
    sounding = [t for t in trajs if t.id != SILENCE_ID and t.dur_tot > 0]
    tier = _syllables(piece, inst_idx)
    spans: List[Dict[str, Any]] = []
    for traj, sp in zip(sounding, ctrl.spans):
        s: Dict[str, Any] = {"start": sp.start, "end": sp.end}
        # strings only: the projection of a tier with a non-string key leaves it on the trajectory
        if sp.vowel and isinstance(sp.vowel, str):
            s["vowel"] = sp.vowel
        if sp.start_consonant and isinstance(sp.start_consonant, str):
            s["onset"] = sp.start_consonant
        if sp.end_consonant and isinstance(sp.end_consonant, str):
            s["coda"] = sp.end_consonant
        if traj.unique_id in tier:
            s["syllable"] = tier[traj.unique_id]
        spans.append(s)
    female = False
    try:
        female = piece.instrumentation[inst_idx] == Instrument.Vocal_F
    except (AttributeError, IndexError):
        pass
    spec: Dict[str, Any] = {"f0": ctrl.f0.tolist(), "gain": ctrl.gain.tolist(), "spans": spans,
                            "female": female, "consonants": consonants, "uniform_vowel": uniform_vowel,
                            "seed": int(inst_idx), "dur_tot": float(ctrl.dur_tot)}
    if vowel_space is not None:
        from .vowels import VOWELS
        measured = {v: [float(x) for x in vowel_space.get(v)] for v in VOWELS
                    if vowel_space.get(v) is not None}
        spec["vowel_space"] = measured
    return spec


def render_vocal(piece, inst_idx: int, sr: float = SR, control_rate: Optional[float] = None,
                 uniform_vowel: bool = False, consonants: bool = True, vowel_space=None) -> np.ndarray:
    """A vocal track through the shared voice. `control_rate` is accepted for compatibility and ignored: the
    voice's rows are 10 ms frames (100 a second). The voice renders at 44.1 kHz; another `sr` is reached by
    linear interpolation. Raises ImportError where `idtap_klatt` is not installed (`render.render_vocal`
    falls back to the built-in voice)."""
    K = _klatt()
    spec = track_spec(piece, inst_idx, uniform_vowel=uniform_vowel, consonants=consonants, vowel_space=vowel_space)
    rows = K.sing_rows(spec)
    n44 = int(round(spec["dur_tot"] * SR)) + 1           # the length every other renderer uses
    y = K.render_rows(rows, n44, seed=int(inst_idx))
    if sr != SR:
        n = int(round(spec["dur_tot"] * sr)) + 1
        y = np.interp(np.arange(n) * (SR / sr), np.arange(n44), y)
    return y
