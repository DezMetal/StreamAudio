# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 D-Net Lab <https://lab.dnet.live>
"""What a reply must never do: lose a sentence, stall, or stop mid-word.

    python3 test_speech_queue.py

The real SpeechQueue and the real chunking, with a stand-in for the voice model,
the converter and the speakers. Every sentence is a constant number, so what
reached the speakers says exactly which sentences were heard, and in what order.
"""
import threading
import time
import types
import unittest

import numpy as np

import main as sa

RATE = 22050
OUT = 40000


class Speakers:
    speed = 20.0        # plays this many times faster than real ones

    def __init__(self, samplerate, channels=1, dtype="int16", **_):
        self.rate, self.active, self.until = samplerate, True, 0.0
        Speakers.heard, Speakers.rate_opened = [], samplerate

    def start(self): self.active = True
    def stop(self): pass
    def abort(self): self.active = False
    def close(self): pass

    def write(self, data):
        begin = max(time.perf_counter(), self.until)
        self.until = begin + len(data) / self.rate / self.speed
        Speakers.heard.append((begin, self.until, np.array(data)))
        time.sleep(max(0.0, self.until - time.perf_counter()))


class Clock:
    """The queue's clock, sped up as much as the speakers are."""
    def __getattr__(self, name): return getattr(time, name)
    def perf_counter(self): return time.perf_counter() * Speakers.speed


class Piper:
    """Text is '<number> <seconds>'; the sound is that number, that long."""
    config = types.SimpleNamespace(sample_rate=RATE)

    def synthesize(self, text, _cfg=None):
        n, seconds = text.split()
        if n == "bad":
            raise ValueError("a sentence the voice cannot say")
        audio = np.full(int(float(seconds) * RATE), int(n) * 100, np.int16)
        yield types.SimpleNamespace(audio_int16_bytes=audio.tobytes())


class Converter:
    target_sr = OUT

    def __init__(self, cost=0.0):
        self.cost, self.given = cost, []

    def convert(self, audio, sample_rate=RATE, output_rate=None, **_):
        self.given.append(len(audio) / sample_rate)
        time.sleep(self.cost * len(audio) / sample_rate / Speakers.speed)
        n = int(len(audio) * (output_rate or sample_rate) / sample_rate)
        return np.full(n, int(np.median(audio)), np.int16)


def make(cost=0.0):
    voice = sa.Voice.__new__(sa.Voice)
    voice.settings, voice._hosted_rests = {"piper": {}, "rvc": {}}, 0.0
    voice._pace = 0.8
    voice.headless, voice.console, voice.voice = True, None, Piper()
    voice.rvc_converter, voice._rvc_ready = Converter(cost), True
    voice._rvc_settings = {"enabled": True, "fast_mode": True, "model_path": "x.onnx"}
    voice._interrupted, voice._stream, voice._stream_users = False, None, 0
    voice._stream_spec = voice._stream_idle_timer = None
    voice._stream_lock = threading.Lock()
    return sa.SpeechQueue(voice, headless=True), voice


def numbers():
    """Which sentences were heard, in order."""
    out = []
    for _b, _e, data in Speakers.heard:
        for v in (data[len(data) // 4], data[-len(data) // 4]):
            n = int(round(v / 100))
            if n and (not out or out[-1] != n):
                out.append(n)
    return out


def drained(q, seconds=5.0):
    end = time.time() + seconds
    while time.time() < end:
        if q.is_empty():
            return True
        time.sleep(0.01)
    return False


class TheQueue(unittest.TestCase):
    def setUp(self):
        self._real, sa.sd.OutputStream = sa.sd.OutputStream, Speakers
        self._synth, sa._synth_config = sa._synth_config, lambda _s: None
        Speakers.heard, sa.time = [], Clock()

    def tearDown(self):
        sa.time = time
        sa.sd.OutputStream, sa._synth_config = self._real, self._synth

    def test_every_sentence_is_heard_in_order(self):
        q, _ = make(0.5)
        for n in range(1, 9):
            q.enqueue("%d 1.0" % n)
        self.assertTrue(drained(q), "the queue never emptied")
        self.assertEqual(numbers(), list(range(1, 9)))
        q.stop()

    def test_the_loudness_of_what_is_played_is_reported_twelve_times_a_second(self):
        q, _ = make()
        levels = []
        q.on_level = levels.append
        q.enqueue("5 1.0")              # one second of a constant sound, 500/32768 loud
        self.assertTrue(drained(q), "the queue never emptied")
        q.stop()
        sound = [v for v in levels if v > 0]
        self.assertTrue(10 <= len(sound) <= 18,
                        "one second should report about %d times, got %d" % (sa.LEVEL_HZ, len(sound)))
        for v in sound:
            self.assertAlmostEqual(v, 500 / 32768, places=4)
        self.assertEqual(levels[-1], 0.0, "the mouth did not close when the sentence ended")

    def test_a_host_that_fails_on_a_level_does_not_stop_the_voice(self):
        q, _ = make()
        def broken(_level): raise RuntimeError("the body went away")
        q.on_level = broken
        q.enqueue("1 1.0")
        q.enqueue("2 1.0")
        self.assertTrue(drained(q), "the queue never emptied")
        self.assertEqual(numbers(), [1, 2])
        q.stop()

    def test_a_sentence_right_after_an_interruption_is_heard(self):
        q, _ = make()
        q.enqueue("1 10")
        while not Speakers.heard:
            time.sleep(0.005)
        q.interrupt()
        q.enqueue("2 1.0")
        q.enqueue("3 1.0")
        self.assertTrue(drained(q), "the queue never emptied")
        self.assertEqual(numbers(), [1, 2, 3])
        q.stop()

    def test_an_interruption_stops_what_is_playing(self):
        q, _ = make()
        q.enqueue("1 30")
        while not Speakers.heard:
            time.sleep(0.005)
        q.interrupt()
        self.assertTrue(drained(q))
        time.sleep(0.2)
        heard = sum(len(d) for _b, _e, d in Speakers.heard) / Speakers.rate_opened
        self.assertLess(heard, 12, "kept playing the abandoned sentence")
        q.stop()

    def test_one_sentence_that_fails_does_not_hold_up_the_rest(self):
        q, _ = make()
        for text in ("1 1.0", "bad 1.0", "3 1.0"):
            q.enqueue(text)
        self.assertTrue(drained(q), "playback waited forever on the failed one")
        self.assertEqual(numbers(), [1, 3])
        q.stop()

    def test_a_long_sentence_is_not_converted_whole_before_it_is_heard(self):
        q, voice = make(0.7)
        q.enqueue("1 0.6")
        q.enqueue("2 8.0")
        self.assertTrue(drained(q))
        self.assertLess(max(voice.rvc_converter.given), 4.0)
        spans = [(b, e) for b, e, _ in Speakers.heard]
        gaps = [(b[0] - a[1]) * Speakers.speed for a, b in zip(spans, spans[1:])]
        self.assertLess(max(gaps), 3.0, "silence, in seconds of real speech")
        q.stop()

    def test_a_slow_machine_waits_first_and_does_not_stutter(self):
        q, voice = make(1.3)
        voice._pace = 1.3       # it has spoken before, so it knows its own speed
        q.enqueue("1 8.0")
        q.enqueue("2 8.0")
        q.enqueue("3 8.0")
        self.assertTrue(drained(q, 20))
        inside = []
        for a, b in zip(Speakers.heard, Speakers.heard[1:]):
            if abs(int(a[2][-1]) - int(b[2][0])) < 50:
                inside.append((b[0] - a[1]) * Speakers.speed)
        self.assertLess(max(inside), 1.0, "a hole inside a sentence")
        q.stop()

    def test_nothing_is_lost_or_repeated_where_the_pieces_join(self):
        q, _ = make()
        q.enqueue("5 9.0")
        self.assertTrue(drained(q))
        heard = np.concatenate([d for _b, _e, d in Speakers.heard])
        self.assertAlmostEqual(len(heard) / Speakers.rate_opened, 9.0, delta=0.05)
        self.assertTrue((np.abs(heard - 500) <= 2).all(), "the level moves at a join")
        q.stop()

    def test_the_converter_keeps_its_own_brightness(self):
        q, voice = make()
        q.enqueue("1 1.0")
        self.assertTrue(drained(q))
        self.assertEqual(Speakers.rate_opened, OUT)
        # Not converted (the converter is missing): same speed, same length.
        Speakers.heard, voice.rvc_converter = [], None
        q.enqueue("2 2.0")
        self.assertTrue(drained(q))
        self.assertAlmostEqual(
            sum(len(d) for _b, _e, d in Speakers.heard) / OUT, 2.0, delta=0.02)
        q.stop()


class Volume(unittest.TestCase):
    """How loud it is said: changed while it speaks, and never touching what was made."""

    def test_it_is_heard_at_the_next_write_and_leaves_the_audio_alone(self):
        written = []
        voice = sa.Voice.__new__(sa.Voice)
        voice.settings = {}
        voice._acquire_stream = lambda rate, channels: types.SimpleNamespace(write=written.append, active=True)
        voice._release_stream = lambda: None
        audio = np.full(4, 10000, dtype=np.int16)
        with voice._speaking_stream(RATE, 1) as st:
            st.write(audio)
            voice.volume = 0.5
            st.write(audio)
            voice.volume = 0
            st.write(audio)
            self.assertTrue(st.active)
        self.assertEqual([int(w[0]) for w in written], [10000, 2500, 0])
        self.assertEqual({w.dtype for w in written}, {np.dtype(np.int16)})
        self.assertEqual(int(audio[0]), 10000)

    def test_a_setting_that_is_no_number_is_full_volume(self):
        voice = sa.Voice.__new__(sa.Voice)
        for given, meant in (("loud", 1.0), (None, 1.0), (7, 1.0), (-1, 0.0), ("0.4", 0.4)):
            voice.settings = {"volume": given}
            self.assertEqual(voice.volume, meant)


if __name__ == "__main__":
    unittest.main(verbosity=1)
