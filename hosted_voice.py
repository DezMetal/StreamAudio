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

Sound is never written to disk, with one exception the host has to ask for: a stock line,
one the program itself says over and over ("Couldn't hear that"), is kept the first time
and played from there after that, so it is paid for once. See `keep_in`.
"""
import hashlib
import http.client
import json
import logging
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

KEPT_AT_MOST = 200              # stock lines kept; the one longest unused goes first
RATE = 24000                    # raw sound above this needs one of their larger plans
SERVER = "https://api.elevenlabs.io"

DEFAULTS = {
    "voice_id": "UiDW9qKjB9LaJDdoINsZ",
    "model_id": "eleven_v4",    # "eleven_v4_turbo" starts sooner; both take directions and speak 90+ languages
    "language_code": None,      # None: told from the words, so English and Japanese can mix
    "stability": 0.5,           # lower is more expressive and less even
    "similarity_boost": 0.75,
    "usd_per_1k": None,         # dollars per 1,000 characters; None: LIST_PRICE
}

#: Their published price per 1,000 characters (elevenlabs.io/pricing/api, 2026-12-26). A
#: plan's included characters are already paid for, so this is what a line is worth.
LIST_PRICE = {"eleven_v4": 0.08, "eleven_v4_turbo": 0.04, "eleven_v3": 0.08, "eleven_multilingual_v2": 0.08,
              "eleven_flash_v2_5": 0.04, "eleven_turbo_v2_5": 0.04}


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
        #: Called for each line made: characters, credits (as they count it, or None), usd (or None), model.
        self.on_cost = None
        #: Asked before each line: a sentence saying why it may not be spent on, or None.
        self.refused = None
        #: Asked with each line: the folder to keep its sound in if it is a stock line, else None.
        self.keep_in = None
        self._plan, self._plan_at, self._plan_lock = None, None, threading.Lock()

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
            except (OSError, ValueError, http.client.HTTPException) as e:
                raise Trouble("ElevenLabs could not be reached (%s)." % (getattr(e, "reason", None) or e))
            time.sleep(0.8)                     # one line ahead of a small plan's limit
            if not wanted():
                return None

    def _count(self, text, headers):
        credits = str(headers.get("character-cost") or "")
        price = self.settings.get("usd_per_1k")
        price = LIST_PRICE.get(self.settings["model_id"]) if price is None else float(price)
        if self.on_cost is not None:
            try:
                self.on_cost(characters=len(text), credits=int(credits) if credits.isdigit() else None,
                             usd=None if price is None else round(len(text) * price / 1000, 6),
                             model=self.settings["model_id"])
            except Exception as e:              # the line is paid for; let it be heard
                logger.warning("What a line cost could not be kept: %s", e)

    def plan(self, fresh=60):
        """What this key's plan has used: {used, limit, resets, over}, or {trouble}. Asked of
        them at most every `fresh` seconds; it waits for the answer, so not on a window's thread."""
        with self._plan_lock:
            now = time.monotonic()
            if self._plan is None or now - self._plan_at >= fresh:
                self._plan_at = now
                try:
                    ask = urllib.request.Request(SERVER + "/v1/user/subscription", headers={"xi-api-key": self._key()})
                    with urllib.request.urlopen(ask, timeout=10) as answer:
                        got = json.load(answer)
                    over = got.get("current_overage") or {}
                    self._plan = {"used": int(got["character_count"]), "limit": int(got["character_limit"]),
                                  "resets": got.get("next_character_count_reset_unix"),
                                  "over": "%s %s" % (over.get("amount"), str(over.get("currency") or "").upper())
                                  if float(over.get("amount") or 0) else None}
                except urllib.error.HTTPError as e:
                    with e:
                        self._plan = {"trouble": "This key may not read the plan (it needs User: read)."
                                      if e.code in (401, 403) else "ElevenLabs did not say (%s)." % e.code}
                except (OSError, ValueError, KeyError, TypeError) as e:
                    self._plan = {"trouble": "ElevenLabs did not say (%s)." % type(e).__name__}
            return dict(self._plan)

    def plan_words(self, fresh=60):
        """The same, as a line to read."""
        p = self.plan(fresh)
        if "trouble" in p:
            return "ElevenLabs plan: " + p["trouble"]
        words = "ElevenLabs plan: {:,} of {:,} used".format(p["used"], p["limit"])
        if p["resets"]:
            words += ", starts again " + time.strftime("%d %B", time.localtime(p["resets"])).lstrip("0")
        return words + (". Over the plan so far: %s" % p["over"] if p["over"] else "") + "."

    def _kept_as(self, text):
        """Where a stock line's sound is, in this voice as it is set now. None for all other talk."""
        folder = self.keep_in and self.keep_in(text)
        if not folder:
            return None
        s = self.settings
        same = json.dumps([text, RATE] + [s.get(k) for k in ("voice_id", "model_id", "language_code",
                                                             "stability", "similarity_boost")])
        return Path(folder) / (hashlib.sha256(same.encode("utf-8")).hexdigest()[:32] + ".pcm")

    def _keep(self, path, sound):
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            part = path.with_suffix(".%d.part" % threading.get_ident())
            part.write_bytes(sound)
            os.replace(part, path)
            for old in sorted(path.parent.glob("*.pcm"), key=lambda p: p.stat().st_mtime)[:-KEPT_AT_MOST]:
                old.unlink()
        except OSError as e:                    # it was heard; it will be paid for again
            logger.warning("A stock line could not be kept, so it costs again next time: %s", e)

    def speak(self, text, wanted=lambda: True):
        """The sound of `text`, piece by piece, int16 at RATE. Raises Trouble."""
        path = self._kept_as(text)
        try:
            sound = path.read_bytes() if path else b""
        except OSError:
            sound = b""
        if sound:
            try:
                os.utime(path)
            except OSError:
                pass
            for at in range(0, len(sound), RATE // 5):
                if not wanted():
                    return
                yield np.frombuffer(sound[at:at + RATE // 5], dtype="<i2").astype(np.int16)
            return
        if not self.ready:
            raise Trouble("ElevenLabs needs a key before it can speak.", 5)
        no = self.refused and self.refused()
        if no:
            raise Trouble(no, 60)
        answer = self._open(text, wanted)
        if answer is None:
            return
        self._count(text, answer.headers)
        heard = bytearray()
        with answer:
            odd = b""
            while wanted():
                try:
                    data = answer.read1(RATE // 5)
                except (OSError, ValueError, http.client.HTTPException) as e:
                    raise Trouble("The sound from ElevenLabs stopped part way (%s)." % e)
                if not data:
                    if path and heard:
                        self._keep(path, bytes(heard[:len(heard) // 2 * 2]))
                    return
                if path:
                    heard += data
                data = odd + data
                odd = data[len(data) // 2 * 2:]
                if len(data) > 1:
                    yield np.frombuffer(data[:len(data) - len(odd)], dtype="<i2").astype(np.int16)
