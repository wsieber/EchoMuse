import shutil
import wave

import pytest

import em_wake_sound as ws

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


def _wav(path, seconds, rate=22050):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x10\x00" * int(seconds * rate))


@needs_ffmpeg
def test_decodes_to_48k_mono_s16(tmp_path):
    _wav(tmp_path / "beep.wav", 0.5)
    pcm = ws.decode(str(tmp_path / "beep.wav"))
    assert pcm and abs(len(pcm) / 2 / ws.SPEAKER_RATE - 0.5) < 0.01


@needs_ffmpeg
def test_long_files_are_cut_to_max_seconds(tmp_path):
    _wav(tmp_path / "long.wav", 5)
    pcm = ws.decode(str(tmp_path / "long.wav"))
    assert len(pcm) / 2 / ws.SPEAKER_RATE == pytest.approx(ws.MAX_SECONDS, abs=0.01)


def test_unreadable_file_keeps_the_builtin_tone(tmp_path):
    assert ws.decode(str(tmp_path / "missing.mp3")) is None
