"""A custom wake sound: an audio file played by the controller when a wake goes ahead.

The built-in wake sound (#120) is a tone the Echo generates itself, so it cannot
be changed. When WAKE_SOUND_FILE names an audio file (any format ffmpeg reads),
it is decoded once at startup to the speaker's wire format and played instead,
at the point the built-in tone would have played: after arbitration and the
speech-to-text check (em_wake_verify) have let the wake go ahead, so a ceded or
rejected wake stays silent.

It plays at the Echo's current volume, not at Wake sound level, and only for a
wake this controller scored ("On the controller" listening). A wake the Echo
detects itself gets its cue from listen_ack on the Echo.

    WAKE_SOUND_FILE   e.g. /app/data/wake_sound.mp3; unset keeps the built-in tone
"""
from __future__ import annotations

import logging
import os
import subprocess

log = logging.getLogger("echomuse.wake_sound")

SPEAKER_RATE = 48000
# Longer than any acknowledgement should be; a wrong file must not talk over
# the command.
MAX_SECONDS = 2.0


def decode(path: str) -> bytes | None:
    """The file as mono 16-bit 48 kHz PCM, or None if it cannot be read."""
    try:
        out = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", path, "-t", str(MAX_SECONDS),
             "-ac", "1", "-ar", str(SPEAKER_RATE), "-f", "s16le", "-"],
            capture_output=True, timeout=10, check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError) as e:
        log.warning(f"Wake sound {path!r} could not be decoded, keeping the built-in tone: {e}")
        return None
    if not out:
        log.warning(f"Wake sound {path!r} decoded to nothing, keeping the built-in tone")
        return None
    log.info(f"Wake sound: {path} ({len(out) / 2 / SPEAKER_RATE:.2f}s)")
    return out


def _load() -> bytes | None:
    path = os.environ.get("WAKE_SOUND_FILE", "").strip()
    return decode(path) if path else None


PCM: bytes | None = _load()
