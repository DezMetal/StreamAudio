# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 D-Net Lab <https://lab.dnet.live>
"""Where the silence in a spoken reply comes from, measured.

    python3 tools/queue_timing.py <settings.json> [--workers N]
    python3 tools/queue_timing.py <settings.json> --aloud     hear it instead

Speaks a reply through the real SpeechQueue and the real voice, into a stand-in
for the speakers that takes exactly as long as real ones and makes no sound.
Prints when the first sound came, and every silence between two sentences.
Sentences arrive one after another, as a model streams them.
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

REPLIES = {
    "short first": ["Exactly.",
                    "The readings settled after the storm passed, and the beach has been "
                    "quiet ever since, so I only wrote down the changes that mattered.",
                    "Nothing else needs you right now.",
                    "I'll say so if that changes."],
    "ordinary": ["I looked through the log and found the place where it stopped.",
                 "The second worker was still busy with an older request.",
                 "It picked up again a moment later, and nothing was lost."],
}


class Speakers:
    """Blocks for as long as the sound lasts, and keeps the times."""
    plays = []

    def __init__(self, samplerate, channels=1, dtype="int16", **_):
        self.rate, self.active, self.until = samplerate, True, 0.0

    def start(self): self.active = True
    def stop(self): pass
    def abort(self): self.active = False
    def close(self): pass

    def write(self, data):
        now = time.perf_counter()
        begin = max(now, self.until)
        self.until = begin + len(data) / self.rate
        Speakers.plays.append((begin, self.until))
        # A real device returns once the sound is in its buffer, not played out.
        time.sleep(max(0.0, self.until - time.perf_counter() - 0.1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("settings")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--every", type=float, default=0.3, help="seconds between sentences arriving")
    ap.add_argument("--aloud", action="store_true", help="play it on the real speakers")
    args = ap.parse_args()

    import main as sa
    if not args.aloud:
        sa.sd.OutputStream = Speakers
    with open(args.settings, encoding="utf-8") as fh:
        settings = json.load(fh)
    settings = settings.get("stream_audio", settings)
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "settings.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(settings, fh)
        voice = sa.Voice(settings_path=path, headless=True)
    if voice._rvc_init_thread:
        voice._rvc_init_thread.join()
    print("converter:", voice.rvc_converter, "ready:", voice._rvc_ready)

    convert_s, sound_s = [0.0], [0.0]
    if voice.rvc_converter is not None:
        real = voice.rvc_converter.convert

        def timed(audio, rate, *a, **k):
            t = time.perf_counter()
            out = real(audio, rate, *a, **k)
            convert_s[0] += time.perf_counter() - t
            sound_s[0] += len(audio) / rate
            return out
        voice.rvc_converter.convert = timed

    for name, sentences in REPLIES.items():
        q = sa.SpeechQueue(voice, headless=True, num_workers=args.workers)
        q.start()
        Speakers.plays, convert_s[0], sound_s[0] = [], 0.0, 0.0
        begin = time.perf_counter()
        for s in sentences:
            q.enqueue(s)
            time.sleep(args.every)
        while not q.is_empty() and time.perf_counter() - begin < 120:
            time.sleep(0.05)
        if args.aloud:
            time.sleep(1.5)
            q.stop()
            continue
        plays = sorted(Speakers.plays)
        gaps = [b[0] - a[1] for a, b in zip(plays, plays[1:]) if b[0] - a[1] > 0.02]
        print("%-12s first sound %.2fs | silences %s | %d pieces, %.1fs of sound | "
              "converting took %.2fx real time" % (
                  name, plays[0][0] - begin, ["%.2f" % g for g in gaps], len(plays),
                  sum(b - a for a, b in plays), convert_s[0] / max(sound_s[0], 1e-6)))
        q.stop()


if __name__ == "__main__":
    main()
