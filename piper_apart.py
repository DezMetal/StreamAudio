# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 D-Net Lab <https://lab.dnet.live>
#
# Part of StreamAudio, created and maintained by D-Net Lab.
# Attribution is required on redistribution; the D-Net Lab name is not
# licensed by Apache-2.0 (see TRADEMARKS.md).
"""Piper in a program of its own, beside the one that speaks.

Piper is GPL-3.0. A host under another licence does not load it into itself:
with `"piper": {"apart": true}` in the settings, `Voice` starts this file as a
program, hands it text and is handed sound. A crash in there is a line not
said, never a host gone.

`Apart` stands where a PiperVoice does: `config.sample_rate`, and
`synthesize(text, how)` giving pieces with `audio_int16_bytes`.

IT ENDS WITH ITS HOST. It reads what to say from the pipe the host holds, and
that pipe closes when the host does, killed included. `on_started(pid)` is for
a host with a way of its own to tie it down.

What passes, host to it: one line of JSON for each text. Back: a length (4
bytes) and that much sound, as often as there are pieces, then a length of 0;
or -1, a length and why it could not be done.
"""
import json
import logging
import os
import struct
import subprocess
import sys
import threading
from types import SimpleNamespace

logger = logging.getLogger("StreamAudio")
FAILED = -1


class Apart:
    def __init__(self, model_path, config_path):
        with open(config_path, encoding="utf-8") as f:
            rate = json.load(f)["audio"]["sample_rate"]
        if not os.path.isfile(model_path):
            raise FileNotFoundError(model_path)
        self.config = SimpleNamespace(sample_rate=rate)
        self._files = str(model_path), str(config_path)
        self._lock, self._beside, self._closed = threading.Lock(), None, False
        #: Called with the process id each time it is started, and with why when a line could not be made.
        self.on_started = self.on_trouble = None

    def start(self):
        """Load it now, so the first line does not wait for that."""
        with self._lock:
            self._running()

    def _running(self):
        if self._closed:
            raise RuntimeError("the voice was put away")
        if self._beside is None or self._beside.poll() is not None:
            if self._beside is not None:
                self._beside.stdin.close(), self._beside.stdout.close()
            hidden = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
            self._beside = subprocess.Popen([sys.executable, os.path.abspath(__file__), *self._files], stdin=subprocess.PIPE,
                                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, **hidden)
            if self.on_started:
                self.on_started(self._beside.pid)
        return self._beside

    def synthesize(self, text, how=None):
        """The sound of `text`. All of it is taken before any is handed on, so a line cut off leaves nothing in the pipe."""
        try:
            with self._lock:
                made = self._ask(self._running(), text, how)
        except Exception as e:
            if self._closed:
                return
            if self.on_trouble:
                self.on_trouble(str(e))
            raise
        for piece in made:
            yield SimpleNamespace(audio_int16_bytes=piece)

    @staticmethod
    def _ask(beside, text, how):
        def take(n):
            got = beside.stdout.read(n)
            if len(got) < n:
                raise RuntimeError("the voice stopped")     # the next line starts it again
            return got
        try:
            beside.stdin.write(json.dumps({"text": text, "how": vars(how) if how else {}}).encode("ascii") + b"\n")
            beside.stdin.flush()
        except OSError:
            raise RuntimeError("the voice stopped") from None
        made = []
        while True:
            n, = struct.unpack("<i", take(4))
            if n == FAILED:
                raise RuntimeError(take(struct.unpack("<i", take(4))[0]).decode("utf-8"))
            if n == 0:
                return made
            made.append(take(n))

    def close(self):
        """Put away, and its memory with it. Whatever is being made is dropped."""
        self._closed = True
        beside, self._beside = self._beside, None
        if beside is not None:
            beside.kill()
            beside.wait()
            beside.stdin.close(), beside.stdout.close()


def _speak(model, config):
    """The program: Piper, and nothing of the host's."""
    # What a library prints must not land in the sound.
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(os.open(os.devnull, os.O_WRONLY), 1)
    voice = why = None
    try:
        from piper import PiperVoice, SynthesisConfig
        voice = PiperVoice.load(model, config)
        for _ in voice.synthesize("Hello."):        # the first one made is the slow one
            pass
    except Exception as e:
        why = e
    for line in sys.stdin.buffer:
        try:
            if voice is None:
                raise why
            ask = json.loads(line)
            for piece in voice.synthesize(ask["text"], SynthesisConfig(**ask["how"])):
                sound = piece.audio_int16_bytes
                if sound:
                    out.write(struct.pack("<i", len(sound)) + sound)
            out.write(struct.pack("<i", 0))
        except Exception as e:
            words = ("%s: %s" % (type(e).__name__, e)).encode("utf-8")
            out.write(struct.pack("<ii", FAILED, len(words)) + words)
        out.flush()


if __name__ == "__main__":
    _speak(*sys.argv[1:3])
