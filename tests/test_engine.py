import json
from fractions import Fraction

import numpy as np
import pytest
import soundfile as sf
from conftest import A, A_APART, B, C, D, decode_gray, ffmpeg_children, make_video, piece, read_stripes

from markovinoff import engine
from markovinoff.engine import Segment, UserError


def test_working_fps_is_a_whole_rate_of_at_most_30():
    assert [engine.working_fps(f) for f in (23.98, 24.0, 25.0, 29.97, 30.0, 50.0, 59.94, 120.0)] == \
        [24, 24, 25, 30, 30, 25, 30, 30]
    assert engine.working_fps(0.0) == 30 and engine.working_fps(float("nan")) == 30


def test_prepare_makes_a_constant_rate_working_copy(tmp_path):
    """1080p at 29.97 fps becomes 1280x720 at 30 fps, with 48 kHz stereo sound and one tiny frame per frame."""
    src = tmp_path / "src.mkv"
    make_video(src, 2.0, fps="30000/1001", size=(1920, 1080))
    seen = []
    vid = engine.prepare(str(src), tmp_path, lambda stage, f: seen.append((stage, f)))
    assert (vid["fps"], vid["w"], vid["h"]) == (30, 1280, 720)
    assert engine.probe(str(tmp_path / "video.mp4"))["fps"] == pytest.approx(30.0)
    assert (tmp_path / "tiny.gray").stat().st_size == pytest.approx(60 * 64 * 36, abs=2 * 64 * 36)
    info = sf.info(str(tmp_path / "audio.wav"))
    assert (info.samplerate, info.channels) == (48000, 2) and info.duration == pytest.approx(2.0, abs=0.05)
    assert seen and all(stage == "prepare" and 0 <= f <= 1 for stage, f in seen)


def test_a_video_over_the_limit_is_cut_to_its_beginning(tmp_path):
    """A video longer than limit_s is not turned away: its working copy is its first limit_s seconds, picture and
    sound alike, and remix says how long the original was."""
    src = tmp_path / "src.mkv"
    make_video(src, 3.0)
    vid = engine.prepare(str(src), tmp_path, lambda *a: None, limit_s=1.0)
    assert sf.info(str(tmp_path / "audio.wav")).duration == pytest.approx(1.0, abs=0.05)
    assert (tmp_path / "tiny.gray").stat().st_size == pytest.approx(30 * 64 * 36, abs=2 * 64 * 36)
    assert vid["cropped_from"] == pytest.approx(3.0, abs=0.05)
    assert engine.prepare(str(src), tmp_path, lambda *a: None, limit_s=10.0)["cropped_from"] is None


def test_prepare_keeps_a_portrait_video_upright_and_small(tmp_path):
    src = tmp_path / "src.mkv"
    make_video(src, 1.0, size=(1080, 1920))
    vid = engine.prepare(str(src), tmp_path, lambda *a: None)
    assert vid["h"] == 720 and vid["w"] < vid["h"] and vid["w"] % 2 == 0


def test_a_video_without_sound_is_turned_away_kindly(tmp_path):
    src = tmp_path / "src.mkv"
    make_video(src, 1.0, audio=False)
    with pytest.raises(UserError, match="no sound"):
        engine.prepare(str(src), tmp_path, lambda *a: None)


def test_a_file_that_is_not_a_video_is_turned_away_kindly(tmp_path):
    p = tmp_path / "notes.txt"
    p.write_text("not a video")
    with pytest.raises(UserError):
        engine.probe(str(p))


def test_band_plan_times_each_jump_on_the_frame_where_the_picture_cuts():
    segs = [Segment(0.0, 5.01), Segment(2.0, 7.5), Segment(9.0, 12.0)]
    log = [{"src_from": 5.01, "src_to": 2.0}, {"src_from": 7.5, "src_to": 9.0}]
    plan = engine.frame_plan(segs, Fraction(30))
    band = engine.band_plan(plan, log, 30, 12.0)
    assert [j["t_out"] * 30 for j in band["jumps"]] == [plan[0][1], plan[0][1] + plan[1][1]]
    assert band["length"] == sum(n for _, n in plan) / 30
    assert [(s["src_start"] * 30, s["src_end"] * 30) for s in band["segments"]] == \
        [pytest.approx((m0, m0 + n)) for m0, n in plan]


def test_remix_cuts_the_picture_exactly_with_the_sound(tmp_path, piece_video):
    """End to end on the synthetic piece: the chain jumps between the two copies of section A, and every frame
    of the result is the source frame the plan says, so picture and sound stay together."""
    stages = []
    band = engine.remix(str(piece_video), tmp_path, lambda stage, f: stages.append(stage))
    assert band["jumps"], "the two copies of A should give the chain a jump"
    assert all(abs(abs(j["src_to"] - j["src_from"]) - A_APART) < 0.1 for j in band["jumps"]), band["jumps"]
    assert json.loads((tmp_path / "plan.json").read_text()) == band
    got = read_stripes(decode_gray(tmp_path / "result.mp4"))
    want = np.concatenate([np.arange(round(s["src_start"] * 30), round(s["src_end"] * 30)) for s in band["segments"]])
    assert len(got) == len(want)
    assert (got == want).mean() > 0.99
    assert set(engine.STAGES) <= set(stages)
    assert sorted(p.name for p in tmp_path.iterdir() if p.name != "src.mkv.wav") == \
        ["plan.json", "result.mp4", "src.mkv"]  # the working files are gone


def test_a_piece_that_never_repeats_itself_is_left_as_it_was(tmp_path):
    """No two moments of A B C D sound alike, so there is nowhere to jump: the result is the original, rather than a
    walk through the least bad of many rough matches."""
    y, sr = piece(sections=(A, B, C, D))
    src = tmp_path / "src.mkv"
    make_video(src, len(y) / sr, sections=(A, B, C, D))
    band = engine.remix(str(src), tmp_path, lambda *a: None)
    assert band["jumps"] == []
    assert len(band["segments"]) == 1 and band["segments"][0]["src_start"] == 0.0


class Stop(Exception):
    pass


@pytest.mark.parametrize("stage", ["prepare", "render"])
def test_stopping_partway_leaves_no_ffmpeg_behind(piece_video, tmp_path, stage):
    """A job can stop at any progress report (the person left, or something failed); its ffmpeg processes must
    not be left running, or blocked forever on a pipe nobody reads, or unreaped."""
    def report(s, f):
        if s == stage and f < 1.0:
            raise Stop
    with pytest.raises(Stop):
        engine.remix(str(piece_video), tmp_path, report)
    assert ffmpeg_children() == []
