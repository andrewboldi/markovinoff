"""The in-browser engine (static/engine, JavaScript), run with the Deno that yt-dlp already brings: its own tests
(tests/js), and the parts librosa and the Python engine define, compared with them on the synthetic piece."""
import json
import os
import shutil
import subprocess
from pathlib import Path

import librosa
import numpy as np
import pytest
from conftest import piece

from markovinoff import engine as E

JS = Path(__file__).parent / "js"


@pytest.fixture(scope="module")
def deno():
    try:
        import deno as _deno
        path = _deno.find_deno_bin()
    except Exception:  # noqa: BLE001 - fall back to a deno on PATH
        path = shutil.which("deno")
    if not path:
        pytest.skip("no Deno to run the browser engine with")
    return path


def run_js(deno, tmp_path, request: dict) -> dict:
    (tmp_path / "request.json").write_text(json.dumps(request))
    r = subprocess.run([deno, "run", "--allow-read", "--no-check", str(JS / "oracle.mjs"), str(tmp_path / "request.json")],
                       capture_output=True, text=True, timeout=300, env={**os.environ, "NO_COLOR": "1"})
    assert r.returncode == 0, r.stderr[-3000:]
    return json.loads(r.stdout)


def test_the_browser_engine_passes_its_own_tests(deno):
    r = subprocess.run([deno, "test", "--allow-read", "--no-check", str(JS)], capture_output=True, text=True,
                       timeout=600, env={**os.environ, "NO_COLOR": "1"})
    assert r.returncode == 0, (r.stdout + r.stderr)[-5000:]


def busy(sr: int, seconds: float = 20.0, seed: int = 0) -> np.ndarray:
    """Notes 30 to 300 ms apart (a frame is 23 ms), at random pitches and levels: onsets close enough together that
    every setting of the peak picking matters."""
    rng = np.random.default_rng(seed)
    y, t = np.zeros(int(seconds * sr)), 0.2
    tt = np.arange(int(1.0 * sr)) / sr
    while t < seconds - 1.2:
        f0 = 440.0 * 2 ** ((rng.integers(40, 90) - 69) / 12)
        note = rng.uniform(0.05, 0.3) * np.exp(-rng.uniform(2, 8) * tt) * (1 - np.exp(-tt * 400.0))
        i = int(t * sr)
        y[i:i + len(tt)] += note * sum(0.5 ** h * np.sin(2 * np.pi * f0 * (h + 1) * tt) for h in range(3))
        t += rng.uniform(0.03, 0.3)
    return y.astype(np.float32)


@pytest.mark.parametrize("kind", ["piece", "busy"])
def test_the_browser_engine_hears_the_onsets_python_hears(deno, tmp_path, kind):
    sr = E.SR_A
    y = piece(sr=sr)[0] if kind == "piece" else busy(sr)
    y.astype(np.float32).tofile(tmp_path / "mono.f32")
    js = run_js(deno, tmp_path, {"mono": str(tmp_path / "mono.f32"), "sr": sr})
    np.testing.assert_allclose(js["strength"], librosa.onset.onset_strength(y=y, sr=sr, hop_length=E.HOP),
                               rtol=1e-4, atol=1e-5)
    on = E.onset_frames(y, sr)
    assert len(on) >= 64
    assert js["onsets"] == on.tolist()
    np.testing.assert_allclose(js["attacks"], E.attack_times(y, sr, on), rtol=0, atol=1e-9)


def test_peak_picking_is_librosas(deno, tmp_path):
    rng = np.random.default_rng(0)
    cases = []
    for k in range(12):
        x = np.round(rng.random(400) * 4) / 4  # plateaus and ties
        p = dict(pre_max=1 + k % 3, post_max=1 + k % 2, pre_avg=4 + k % 3, post_avg=5 - k % 3, delta=0.1 * (1 + k % 3),
                 wait=k % 3)
        cases.append((x, p))
    js = run_js(deno, tmp_path, {"peaks": [{"x": x.tolist(), **p} for x, p in cases]})
    for (x, p), got in zip(cases, js["peaks"]):
        assert got == librosa.util.peak_pick(x, **p).tolist(), p


def test_the_mel_bank_is_librosas(deno, tmp_path):
    js = run_js(deno, tmp_path, {"mel": {"sr": E.SR_A, "n_fft": 2048}})
    np.testing.assert_allclose(np.array(js["mel"]), librosa.filters.mel(sr=E.SR_A, n_fft=2048), rtol=1e-5, atol=1e-9)


def test_the_window_cost_is_pythons(deno, tmp_path):
    rng = np.random.default_rng(1)
    F = (-60 * rng.random((300, 84))).astype(np.float32)
    on = [20, 43, 44, 120, 200, 257, 290]  # the first and the last two windows leave the recording
    js = run_js(deno, tmp_path, {"cost": {"F": F.tolist(), "on": on}})
    got = np.array([np.inf if v is None else v for v in js["cost"]]).reshape(len(on), len(on))
    want = E.window_cost(F, np.array(on))
    assert (np.isinf(got) == np.isinf(want)).all()
    np.testing.assert_allclose(got[np.isfinite(want)], want[np.isfinite(want)], rtol=1e-4, atol=1e-2)
