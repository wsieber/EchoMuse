"""Speech-to-text check of a controller-scored wake.

A second opinion on every wake the controller's openWakeWord scorer fires: the
last 1.5 s of the Echo's microphone, which holds the whole wake word, goes to
Home Assistant's speech-to-text API, and the transcript must contain the wake
word. A false fire from TV or room conversation is stood down the way an
arbitration loss is: nothing plays, nothing reaches the Assist pipeline.

It only applies to "On the controller" listening (owwOnDevice "off"). A wake
the Echo detects itself arrives with only the last 260 ms of the word
(listen.WakeLead), which is not enough to transcribe, so those go ahead
unchecked.

The check never makes a device deaf. The wake goes ahead unchecked when the
check is off or unconfigured, when speech-to-text fails or returns an error,
and when no verdict arrives within DECISION_TIMEOUT_S.

The same check runs as an ESPHome component on the user's other satellites
(github.com/wsieber/XVF3800 components/wake_verify); the transcript matcher
here is a port of that component's, so a phrase scores the same everywhere.

Configuration, from the environment (.env):

    WAKE_VERIFY_MODE       off (default), log or enforce. "log" checks and
                           logs what it would do but never stands a wake down.
    WAKE_VERIFY_HA_URL     Home Assistant's base URL, e.g. http://192.168.1.2:8123
    WAKE_VERIFY_HA_TOKEN   a long-lived access token
    WAKE_VERIFY_STT_ENGINE the speech-to-text entity, e.g. stt.faster_whisper
    WAKE_VERIFY_LANGUAGE   sent in X-Speech-Content (default en)
    WAKE_VERIFY_THRESHOLD  minimum match score, 0-1 (default 0.65)
    WAKE_VERIFY_PHRASE     the wake phrase to match; by default it is derived
                           from the model name (hey_jarvis_v0.1 -> "hey jarvis")
"""
from __future__ import annotations

import asyncio
import collections
import logging
import os
import re
import time
from dataclasses import dataclass

import numpy as np

log = logging.getLogger("echomuse.wake_verify")

SAMPLE_RATE = 16000
SAMPLE_WIDTH = 2
BUFFER_SECONDS = 1.5
BUFFER_BYTES = int(BUFFER_SECONDS * SAMPLE_RATE * SAMPLE_WIDTH)
# Waited after the crossing so the end of the word is in the clip; the scorer
# crosses a frame or two before the word ends.
POST_ROLL_S = 0.2
# How long a wake waits for its verdict before it goes ahead unchecked.
DECISION_TIMEOUT_S = 1.5
# Quiet clips are boosted to this peak (-6 dBFS), by at most MAX_GAIN so near
# silence stays quiet: the local engine invents text for faint audio.
TARGET_PEAK = 16384
MAX_GAIN = 32.0

MODES = ("off", "log", "enforce")

# Second halves of "Nabu" that speech-to-text writes after "now": "Okay, now
# boo.", "Okay, now who?".
_NABU_TAILS = frozenset({"boo", "bu", "who", "wu", "woo", "lou", "poo", "vu", "voo"})

# How speech-to-text writes "Star Command" said from across a room:
# "Starkman.", "Stark, ma'am.".
_STARKMAN_WORDS = frozenset({"starkman", "starkmann", "starkmen"})
_STARK_TAILS = frozenset({"man", "maam", "mam", "men"})


@dataclass(frozen=True)
class Settings:
    mode: str
    ha_url: str
    ha_token: str
    stt_engine: str
    language: str
    threshold: float
    phrase: str

    @property
    def active(self) -> bool:
        return self.mode != "off" and bool(self.ha_url and self.ha_token and self.stt_engine)


def settings_from_env(env=os.environ) -> Settings:
    mode = env.get("WAKE_VERIFY_MODE", "off").strip().lower()
    if mode not in MODES:
        log.warning(f"WAKE_VERIFY_MODE={mode!r} is not one of {MODES}; the check is off")
        mode = "off"
    try:
        threshold = float(env.get("WAKE_VERIFY_THRESHOLD", "0.65"))
    except ValueError:
        threshold = 0.65
    return Settings(
        mode=mode,
        ha_url=env.get("WAKE_VERIFY_HA_URL", "").strip().rstrip("/"),
        ha_token=env.get("WAKE_VERIFY_HA_TOKEN", "").strip(),
        stt_engine=env.get("WAKE_VERIFY_STT_ENGINE", "").strip(),
        language=env.get("WAKE_VERIFY_LANGUAGE", "en").strip() or "en",
        threshold=min(max(threshold, 0.0), 1.0),
        phrase=env.get("WAKE_VERIFY_PHRASE", "").strip(),
    )


SETTINGS = settings_from_env()


# ── Audio ────────────────────────────────────────────────────────────────────

class Ring:
    """The last BUFFER_SECONDS of one device's 16 kHz mono microphone frames."""

    def __init__(self, max_bytes: int = BUFFER_BYTES):
        self._frames: collections.deque[bytes] = collections.deque()
        self._bytes = 0
        self._max = max_bytes

    def feed(self, pcm: bytes) -> None:
        if not pcm:
            return
        self._frames.append(pcm)
        self._bytes += len(pcm)
        while self._frames and self._bytes - len(self._frames[0]) >= self._max:
            self._bytes -= len(self._frames.popleft())

    def snapshot(self) -> bytes:
        pcm = b"".join(self._frames)
        return pcm[-self._max:] if len(pcm) > self._max else pcm

    def clear(self) -> None:
        self._frames.clear()
        self._bytes = 0


def boost(pcm: bytes) -> tuple[bytes, int, float]:
    """(boosted pcm, original peak, gain) — a quiet clip raised to TARGET_PEAK."""
    samples = np.frombuffer(pcm[: len(pcm) // 2 * 2], dtype="<i2")
    if samples.size == 0:
        return pcm, 0, 1.0
    peak = int(np.max(np.abs(samples.astype(np.int32))))
    if peak <= 0:
        return pcm, 0, 1.0
    gain = min(MAX_GAIN, max(1.0, TARGET_PEAK / peak))
    if gain == 1.0:
        return pcm, peak, 1.0
    out = np.clip(samples.astype(np.float32) * gain, -32768, 32767).astype("<i2")
    return out.tobytes(), peak, gain


# ── Matching ─────────────────────────────────────────────────────────────────

def phrase_for_model(model: str) -> str:
    """The spoken phrase of an openWakeWord model name: hey_jarvis_v0.1 -> hey jarvis."""
    name = os.path.basename(model or "")
    name = re.sub(r"\.(onnx|tflite)$", "", name)
    name = re.sub(r"_v\d+(\.\d+)*$", "", name)
    return re.sub(r"[_\-]+", " ", name).strip()


def words_of(text: str) -> list[str]:
    """Lowercase letters and digits, "ok" read as "okay", "okay now boo"
    (and the other _NABU_TAILS) read as "okay nabu", and "starkman" or
    "stark man" (and the other _STARK_TAILS) read as "star command"."""
    words = [w for w in re.split(r"[^0-9a-z']+", (text or "").lower().replace("'", "")) if w]
    words = ["okay" if w == "ok" else w for w in words]
    joined: list[str] = []
    i = 0
    while i < len(words):
        if (0 < i < len(words) - 1 and words[i - 1] == "okay" and words[i] == "now"
                and words[i + 1] in _NABU_TAILS):
            joined.append("nabu")
            i += 2
            continue
        if words[i] in _STARKMAN_WORDS:
            joined += ["star", "command"]
            i += 1
            continue
        if words[i] == "stark" and i < len(words) - 1 and words[i + 1] in _STARK_TAILS:
            joined += ["star", "command"]
            i += 2
            continue
        joined.append(words[i])
        i += 1
    return joined


def _similarity(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    prev = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] != b[j - 1]))
        prev = cur
    return 1.0 - prev[-1] / max(len(a), len(b))


def match_score(transcript: str, phrase: str) -> float:
    """Best edit-distance similarity between the phrase (spaces removed) and any
    run of neighbouring words in the transcript, one word more or fewer."""
    heard = words_of(transcript)
    target_words = words_of(phrase)
    target = "".join(target_words)
    n = len(target_words)
    best = 0.0
    for length in range(max(n - 1, 1), n + 2):
        for start in range(0, len(heard) - length + 1):
            best = max(best, _similarity("".join(heard[start:start + length]), target))
    return best


# ── Speech to text ───────────────────────────────────────────────────────────

async def transcribe(pcm: bytes, settings: Settings, session=None) -> str:
    """Home Assistant's /api/stt/<engine> on 16 kHz 16-bit mono PCM."""
    import aiohttp

    url = f"{settings.ha_url}/api/stt/{settings.stt_engine}"
    headers = {
        "Authorization": f"Bearer {settings.ha_token}",
        "Content-Type": "application/octet-stream",
        "X-Speech-Content": (
            "format=wav; codec=pcm; sample_rate=16000; bit_rate=16; channel=1; "
            f"language={settings.language}"
        ),
    }
    own = session is None
    session = session or aiohttp.ClientSession()
    try:
        async with session.post(url, data=pcm, headers=headers,
                                timeout=aiohttp.ClientTimeout(total=3)) as resp:
            body = await resp.json(content_type=None)
            if resp.status != 200 or body.get("result") != "success":
                raise RuntimeError(f"HTTP {resp.status}: {str(body)[:120]}")
            return str(body.get("text") or "")
    finally:
        if own:
            await session.close()


@dataclass
class Verdict:
    accept: bool
    reason: str


_counts = {"checked": 0, "rejected": 0}


async def check(device_id: str, ring: Ring, model: str, settings: Settings = SETTINGS,
                stt=transcribe) -> Verdict:
    """Whether a controller-scored wake should go ahead. Never raises."""
    if not settings.active:
        return Verdict(True, "check off")
    phrase = settings.phrase or phrase_for_model(model)
    try:
        await asyncio.sleep(POST_ROLL_S)
        pcm, peak, gain = boost(ring.snapshot())
        started = time.monotonic()
        text = await asyncio.wait_for(stt(pcm, settings), DECISION_TIMEOUT_S)
        ms = (time.monotonic() - started) * 1000
    except asyncio.TimeoutError:
        log.warning(f"[{device_id}] No verdict within {DECISION_TIMEOUT_S}s — waking unchecked")
        return Verdict(True, "timeout")
    except Exception as e:  # noqa: BLE001 - any failure wakes, never deafens
        log.warning(f"[{device_id}] '{phrase}' not checked, waking anyway: {e}")
        return Verdict(True, "error")

    score = match_score(text, phrase)
    ok = score >= settings.threshold
    _counts["checked"] += 1
    if not ok:
        _counts["rejected"] += 1
    outcome = "ACCEPT" if ok else "REJECT"
    if settings.mode == "log":
        outcome = "WOULD " + outcome
    log.info(
        f"[{device_id}] {outcome} '{phrase}' score={score:.2f} heard={text!r} "
        f"({ms:.0f} ms, {len(pcm) / (SAMPLE_RATE * SAMPLE_WIDTH):.1f}s clip, "
        f"peak {peak} x{gain:.1f}) [{_counts['checked']} checked, "
        f"{_counts['rejected']} rejected]"
    )
    if ok or settings.mode == "log":
        return Verdict(True, f"score {score:.2f}")
    return Verdict(False, f"heard {text!r}, score {score:.2f}")
