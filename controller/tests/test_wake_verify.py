import asyncio

import numpy as np
import pytest

import em_wake_verify as wv


def _settings(**kw):
    base = dict(mode="enforce", ha_url="http://ha:8123", ha_token="t",
                stt_engine="stt.x", language="en", threshold=0.65, phrase="")
    base.update(kw)
    return wv.Settings(**base)


def _ring(seconds=1.5, amplitude=300):
    ring = wv.Ring()
    frame = (np.full(1280, amplitude, dtype="<i2")).tobytes()  # 80 ms
    for _ in range(int(seconds / 0.08)):
        ring.feed(frame)
    return ring


@pytest.fixture(autouse=True)
def _no_post_roll(monkeypatch):
    monkeypatch.setattr(wv, "POST_ROLL_S", 0)


@pytest.mark.parametrize("model,phrase", [
    ("hey_jarvis_v0.1", "hey jarvis"),
    ("hey_jarvis", "hey jarvis"),
    ("/data/oww_models/okay_nabu.onnx", "okay nabu"),
    ("alexa_v0.1", "alexa"),
])
def test_phrase_for_model(model, phrase):
    assert wv.phrase_for_model(model) == phrase


# Scores match the ESPHome component's on the same transcripts.
@pytest.mark.parametrize("text,phrase,score", [
    ("Hey, Jarvis.", "hey jarvis", 1.0),
    ("Hey Jarvis, what time is it?", "hey jarvis", 1.0),
    ("Okay, now Boo.", "okay nabu", 1.0),
    ("Okay, now we go.", "okay nabu", 0.62),
    ("Starkman.", "star command", 1.0),
    ("Stark, ma'am.", "star command", 1.0),
    ("Start now.", "star command", 0.36),
    ("Tony Stark.", "star command", 0.36),
    ("Elfrid.", "alfred", 0.67),
    ("Turn up.", "okay nabu", 0.12),
    ("是的。", "hey jarvis", 0.0),
])
def test_match_score(text, phrase, score):
    assert wv.match_score(text, phrase) == pytest.approx(score, abs=0.01)


def test_ring_keeps_the_last_buffer_seconds():
    ring = wv.Ring()
    for i in range(40):
        ring.feed(bytes([i % 256, 0]) * 1280)
    pcm = ring.snapshot()
    assert len(pcm) == wv.BUFFER_BYTES
    assert pcm[-2] == 39


def test_boost_raises_quiet_clips_and_caps_the_gain():
    quiet = np.full(100, 200, dtype="<i2").tobytes()
    out, peak, gain = wv.boost(quiet)
    assert (peak, gain) == (200, 32.0)
    assert np.frombuffer(out, dtype="<i2")[0] == 6400
    loud = np.full(100, 20000, dtype="<i2").tobytes()
    assert wv.boost(loud) == (loud, 20000, 1.0)


def test_settings_default_off_and_inactive_without_a_token():
    s = wv.settings_from_env({})
    assert s.mode == "off" and not s.active
    s = wv.settings_from_env({"WAKE_VERIFY_MODE": "enforce", "WAKE_VERIFY_HA_URL": "http://x",
                              "WAKE_VERIFY_STT_ENGINE": "stt.x"})
    assert not s.active
    assert wv.settings_from_env({"WAKE_VERIFY_MODE": "bogus"}).mode == "off"


def _run(coro):
    return asyncio.run(coro)


def test_accepts_the_wake_word_and_rejects_other_speech():
    async def says(text):
        async def stt(pcm, settings):
            return text
        return await wv.check("d", _ring(), "hey_jarvis_v0.1", _settings(), stt)
    assert _run(says("Hey, Jarvis.")).accept
    assert not _run(says("Shoes. I mean. Gushers.")).accept


def test_log_mode_never_stands_a_wake_down():
    async def stt(pcm, settings):
        return "Gushers."
    assert _run(wv.check("d", _ring(), "hey_jarvis", _settings(mode="log"), stt)).accept


def test_fails_open_on_errors_and_timeouts(monkeypatch):
    async def broken(pcm, settings):
        raise RuntimeError("HTTP 500")

    async def slow(pcm, settings):
        await asyncio.sleep(1)
        return "Gushers."
    assert _run(wv.check("d", _ring(), "hey_jarvis", _settings(), broken)).reason == "error"
    monkeypatch.setattr(wv, "DECISION_TIMEOUT_S", 0.05)
    assert _run(wv.check("d", _ring(), "hey_jarvis", _settings(), slow)).reason == "timeout"


def test_off_or_unconfigured_skips_the_check():
    called = []

    async def stt(pcm, settings):
        called.append(1)
        return ""
    assert _run(wv.check("d", _ring(), "hey_jarvis", _settings(mode="off"), stt)).accept
    assert _run(wv.check("d", _ring(), "hey_jarvis", _settings(ha_token=""), stt)).accept
    assert not called
