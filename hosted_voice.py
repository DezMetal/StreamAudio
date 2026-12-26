# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 D-Net Lab <https://lab.dnet.live>
#
# Part of StreamAudio, created and maintained by D-Net Lab.
# Attribution is required on redistribution; the D-Net Lab name is not
# licensed by Apache-2.0 (see TRADEMARKS.md).
"""A line made into sound by ElevenLabs, as it is made.

One HTTP request a line, straight to their streaming endpoint: raw 16-bit sound comes
back while the rest is still being made, so it is heard at once and can be stopped at
once. No SDK and no MCP: a tool call hands over a finished file, too late for talk.

The key is the person's own (ELEVENLABS_API_KEY, or `key` set by the host). It is never
kept in a settings file here. What is said goes to ElevenLabs to be spoken.
"""
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np

RATE = 24000                    # raw sound above this needs one of their larger plans
SERVER = "https://api.elevenlabs.io"

DEFAULTS = {
    "voice_id": "UiDW9qKjB9LaJDdoINsZ",
    "model_id": "eleven_v4",    # "eleven_v4_turbo" starts sooner; both take directions and speak 90+ languages
    "language_code": None,      # None: told from the words, so English and Japanese can mix
    "stability": 0.5,           # lower is more expressive and less even
    "similarity_boost": 0.75,
}


class Trouble(Exception):
    """Why a line could not be made there. `rest` is how long not to ask again."""

    def __init__(self, words, rest=15.0):
        super().__init__(words)
        self.rest = rest


def _why(e):
    """An answer that was not sound, in words somebody can act on."""
    try:
        said = json.loads(e.read(4000)).get("detail")
        said = said if isinstance(said, dict) else {"message": str(said or "")}
    except Exception:
        said = {}
    kind, words = str(said.get("status") or said.get("code") or ""), str(said.get("message") or "").strip()[:200]
    if "quota" in kind or "credit" in kind:
        return Trouble("ElevenLabs says the credits for this key are used up.", 600)
    if e.code == 401:
        return Trouble("ElevenLabs did not accept the key.%s" % (" " + words if words else ""), 60)
    if e.code == 429:
        return Trouble("ElevenLabs is busy with other lines on this key.", 3)
    return Trouble("ElevenLabs could not make that line (%s).%s" % (e.code, " " + words if words else ""), 30)


class HostedVoice:
    def __init__(self, settings=None, key=None):
        self.settings = dict(DEFAULTS, **{k: v for k, v in (settings or {}).items() if v not in (None, "")})
        self.key = key

    def _key(self):
        return (self.key or os.environ.get("ELEVENLABS_API_KEY") or "").strip()

    @property
    def ready(self):
        return bool(self._key())

    def _request(self, text):
        s = self.settings
        body = {"text": text, "model_id": s["model_id"],
                "voice_settings": {"stability": float(s["stability"]),
                                   "similarity_boost": float(s["similarity_boost"])}}
        if s.get("language_code"):
            body["language_code"] = s["language_code"]
        return urllib.request.Request(
            "%s/v1/text-to-speech/%s/stream?output_format=pcm_%d"
            % (SERVER, urllib.parse.quote(str(s["voice_id"]), safe=""), RATE),
            json.dumps(body).encode("utf-8"),
            {"xi-api-key": self._key(), "Content-Type": "application/json"})

    def _open(self, text, wanted):
        for again in (True, False):
            try:
                return urllib.request.urlopen(self._request(text), timeout=20)
            except urllib.error.HTTPError as e:
                with e:
                    trouble = _why(e)
                if e.code != 429 or not again:
                    raise trouble
            except (OSError, ValueError) as e:
                raise Trouble("ElevenLabs could not be reached (%s)." % (getattr(e, "reason", None) or e))
            time.sleep(0.8)                     # one line ahead of a small plan's limit
            if not wanted():
                return None

    def speak(self, text, wanted=lambda: True):
        """The sound of `text`, piece by piece, int16 at RATE. Raises Trouble."""
        if not self.ready:
            raise Trouble("ElevenLabs needs a key before it can speak.", 5)
        answer = self._open(text, wanted)
        if answer is None:
            return
        with answer:
            odd = b""
            while wanted():
                try:
                    data = answer.read1(RATE // 5)
                except (OSError, ValueError) as e:
                    raise Trouble("The sound from ElevenLabs stopped part way (%s)." % e)
                if not data:
                    return
                data = odd + data
                odd = data[len(data) // 2 * 2:]
                if len(data) > 1:
                    yield np.frombuffer(data[:len(data) - len(odd)], dtype="<i2").astype(np.int16)
