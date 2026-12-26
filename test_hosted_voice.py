# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 D-Net Lab <https://lab.dnet.live>
"""ElevenLabs as the voice, through the real queue and a real HTTP server standing in
for theirs. No key, no credits. Only a repeated line is written to disk.

    python3 test_hosted_voice.py
"""
import http.server
import io
import json
import os
import tempfile
import threading
import time
import unittest
import wave

import numpy as np

import hosted_voice
import main as sa
from test_speech_queue import Converter, Piper, Speakers, drained, make, numbers


class Theirs(http.server.BaseHTTPRequestHandler):
    """Says the first number in the text, as sound, a tenth of a second at a time."""
    protocol_version = "HTTP/1.1"
    asked, fail, slow, seconds, gone, plans = [], None, 0.0, 0.5, 0, 0

    def log_message(self, *_): pass

    def do_GET(self):
        Theirs.plans += 1
        got = {"character_count": 1200, "character_limit": 75000, "next_character_count_reset_unix": 1799000000,
               "current_overage": {"amount": "0", "currency": "usd"}} if self.path == "/v1/user/subscription" else {}
        said = json.dumps(got if self.headers.get("xi-api-key") == "a-test-key" else {"detail": {}}).encode()
        self.send_response(200 if self.headers.get("xi-api-key") == "a-test-key" else 401)
        self.send_header("Content-Length", str(len(said)))
        self.end_headers()
        self.wfile.write(said)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Theirs.asked.append((self.path, self.headers.get("xi-api-key"), body, time.perf_counter()))
        if Theirs.fail:
            code, detail = Theirs.fail.pop(0) if isinstance(Theirs.fail, list) else Theirs.fail
            said = json.dumps({"detail": detail}).encode()
            self.send_response(code)
            self.send_header("Content-Length", str(len(said)))
            self.end_headers()
            self.wfile.write(said)
            return
        n = int("".join(c for c in body["text"] if c.isdigit()) or 1)
        self.send_response(200)
        self.send_header("character-cost", str(len(body["text"])))
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        try:
            left = int(Theirs.seconds * hosted_voice.RATE)
            while left > 0:
                # An odd number of bytes, so a sample is split between two pieces.
                part = np.full(min(left, 2400), n * 100, "<i2").tobytes()
                for bit in (part[:4001], part[4001:]):
                    if bit:
                        self.wfile.write(b"%x\r\n%s\r\n" % (len(bit), bit))
                        self.wfile.flush()
                left -= 2400
                time.sleep(Theirs.slow)
            self.wfile.write(b"0\r\n\r\n")
        except OSError:
            Theirs.gone += 1


class Hosted(unittest.TestCase):
    def setUp(self):
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Theirs)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self._was = (hosted_voice.SERVER, sa.sd.OutputStream, sa._synth_config)
        hosted_voice.SERVER = "http://127.0.0.1:%d" % self.server.server_port
        sa.sd.OutputStream, sa._synth_config = Speakers, lambda _s: None
        Theirs.asked, Theirs.fail, Theirs.slow, Theirs.seconds, Theirs.gone = [], None, 0.0, 0.5, 0
        Speakers.heard = []
        self.q, self.voice = make()
        self.voice.settings["engine"] = "elevenlabs"
        self.voice.on_cost = self.voice.refused = None
        self.voice.elevenlabs = self.voice._theirs(None, "a-test-key")
        self.voice._hosted_rests, self.voice._troubled, self.voice.on_trouble = 0.0, None, None
        self.told = []
        self.voice.on_trouble = self.told.append

    def tearDown(self):
        self.q.stop()
        self.server.shutdown()
        self.server.server_close()
        hosted_voice.SERVER, sa.sd.OutputStream, sa._synth_config = self._was

    def test_lines_are_heard_in_order_with_their_directions_sent(self):
        for t in ("[shy] 1 one", "2 two", "3 three"):
            self.q.enqueue(t)
        self.assertTrue(drained(self.q))
        self.assertEqual(numbers(), [1, 2, 3])
        self.assertEqual(Speakers.rate_opened, hosted_voice.RATE)
        path, key, body, _ = next(a for a in Theirs.asked if "1 one" in a[2]["text"])
        self.assertEqual((key, body["text"], body["model_id"]), ("a-test-key", "[shy] 1 one", "eleven_v4"))
        self.assertIn("/v1/text-to-speech/UiDW9qKjB9LaJDdoINsZ/stream?output_format=pcm_24000", path)
        heard = np.concatenate([d for _b, _e, d in Speakers.heard])
        self.assertEqual(set(heard.tolist()), {100, 200, 300}, "a sample split between two pieces was lost")

    def test_it_is_heard_while_the_rest_is_still_being_made(self):
        Theirs.seconds, Theirs.slow = 1.0, 0.1
        self.q.enqueue("7 a long line")
        self.assertTrue(drained(self.q))
        self.assertLess(Speakers.heard[0][0] - Theirs.asked[0][3], 0.6, "it waited for the whole line")

    def test_the_next_line_is_made_while_this_one_is(self):
        Theirs.seconds, Theirs.slow = 1.0, 0.1
        self.q.enqueue("1 a")
        self.q.enqueue("2 b")
        self.assertTrue(drained(self.q))
        self.assertLess(Theirs.asked[1][3] - Theirs.asked[0][3], 0.5)
        self.assertEqual(numbers(), [1, 2])

    def test_a_line_they_cannot_make_is_said_in_our_voice_and_said_why_once(self):
        Theirs.fail = (401, {"status": "invalid_api_key", "message": "Invalid API key"})
        self.q.enqueue("[whispers] 4 0.3")
        self.q.enqueue("5 0.3")             # Piper's stand-in takes "<number> <seconds>" and nothing else
        self.assertTrue(drained(self.q))
        self.assertEqual(numbers(), [4, 5])
        self.assertEqual(self.told, ["ElevenLabs did not accept the key. Invalid API key"])

    def test_a_busy_key_is_asked_once_more(self):
        Theirs.fail = [(429, {"status": "too_many_concurrent_requests"})]
        self.q.enqueue("6 x")
        self.assertTrue(drained(self.q))
        self.assertEqual((numbers(), self.told, len(Theirs.asked)), ([6], [], 2))

    def test_stopping_ends_it_there_and_the_next_line_is_heard(self):
        Theirs.seconds, Theirs.slow = 8.0, 0.05
        self.q.enqueue("8 long")
        time.sleep(0.5)
        self.q.interrupt()
        Theirs.seconds = 0.3
        self.q.enqueue("9 next")
        self.assertTrue(drained(self.q))
        self.assertEqual(numbers(), [8, 9])
        time.sleep(0.4)
        self.assertGreaterEqual(Theirs.gone, 1, "a stopped line went on being made, and paid for")

    def test_the_whole_sound_for_a_web_page_and_for_another_program(self):
        self.assertEqual(set(self.q._synthesize_to_buffer("3 x").tolist()), {300})
        with wave.open(io.BytesIO(self.voice.say("[sad] 2 x [bytes]", speak_override=False))) as w:
            self.assertEqual((w.getframerate(), w.getnframes()), (hosted_voice.RATE, int(0.5 * hosted_voice.RATE)))
        self.assertNotIn("bytes", Theirs.asked[-1][2]["text"])
        self.assertEqual(Speakers.heard, [])

    def test_a_host_can_give_its_settings_without_a_file(self):
        mine = {"engine": "elevenlabs", "model_path": "nowhere", "elevenlabs": {"voice_id": "v"}}
        voice = sa.Voice(mine, headless=True)
        voice.settings["elevenlabs"]["voice_id"] = "w"
        self.assertEqual((voice.hosted, voice.voice, voice.elevenlabs.settings["voice_id"]), (True, None, "v"))
        self.assertEqual(mine["elevenlabs"]["voice_id"], "v", "the host's own settings were written into")

    def test_what_a_line_cost_is_told_and_a_ceiling_is_kept(self):
        costs = []
        self.voice.on_cost = lambda **c: costs.append(c)
        self.voice.use(elevenlabs={"model_id": "eleven_v4_turbo"})      # a new voice still tells
        self.q.enqueue("1 abcdefghij")
        self.assertTrue(drained(self.q))
        self.assertEqual(costs, [{"characters": 12, "credits": 12, "usd": 0.00048, "model": "eleven_v4_turbo"}])
        self.voice.refused = lambda: "That is today's limit."
        self.q.enqueue("2 0.3")
        self.assertTrue(drained(self.q))
        self.assertEqual((len(costs), len(Theirs.asked), numbers()), (1, 1, [1, 2]), "our voice did not take over")
        self.assertEqual(self.told, ["That is today's limit."])

    def test_the_plan_is_asked_once_and_a_key_that_may_not_ask_says_so(self):
        Theirs.plans = 0
        words = self.voice.elevenlabs.plan_words()
        self.assertIn("1,200 of 75,000 used", words)
        self.voice.elevenlabs.plan_words()
        self.assertEqual(Theirs.plans, 1)
        self.assertIn("may not read the plan", hosted_voice.HostedVoice(key="other").plan_words())

    def test_a_stock_line_is_paid_for_once_and_her_talk_is_never_kept(self):
        with tempfile.TemporaryDirectory() as folder:
            self.voice.stock_folder, self.voice.stock = folder, {"4 system ready"}
            costs = []
            self.voice.on_cost = lambda **c: costs.append(c)
            for line in ("4 system ready", "7 hello", "4 system ready", "7 hello"):
                self.q.enqueue(line)
                self.assertTrue(drained(self.q))
            self.assertEqual(numbers(), [4, 7, 4, 7])
            self.assertEqual([a[2]["text"] for a in Theirs.asked], ["4 system ready", "7 hello", "7 hello"])
            self.assertEqual((len(costs), len(os.listdir(folder))), (3, 1))
            # Whole, sample for sample; and another voice is another recording.
            self.assertEqual(os.path.getsize(os.path.join(folder, os.listdir(folder)[0])),
                             int(Theirs.seconds * hosted_voice.RATE) * 2)
            self.voice.use("elevenlabs", {"voice_id": "somebody-else"})
            self.q.enqueue("4 system ready")
            self.assertTrue(drained(self.q))
            self.assertEqual((len(Theirs.asked), len(os.listdir(folder))), (4, 2))

    def test_a_stock_line_cut_short_is_not_kept(self):
        with tempfile.TemporaryDirectory() as folder:
            self.voice.stock_folder, self.voice.stock = folder, {"4 half"}
            said = sa._spoken_pieces(self.voice, "4 half", lambda: True, print)
            next(said)
            said.close()
            left = [True, True, False]
            list(sa._spoken_pieces(self.voice, "4 half", lambda: left.pop(0) if left else False, print))
            self.assertEqual(os.listdir(folder), [])

    def test_our_own_voice_keeps_its_repeated_lines_too(self):
        with tempfile.TemporaryDirectory() as folder:
            self.voice.use("streamaudio")
            self.voice.stock_folder, self.voice.stock = folder, {"4 0.5"}
            made = self.voice.rvc_converter.given
            for line in ("4 0.5", "7 0.5", "4 0.5"):
                self.q.enqueue(line)
                self.assertTrue(drained(self.q))
            self.assertEqual((numbers(), len(os.listdir(folder)), Theirs.asked), ([4, 7, 4], 1, []))
            self.assertAlmostEqual(sum(made), 1.0, delta=0.4)        # twice half a second, not three times
            # Without its converter it is another sound, and never takes the recording's place.
            self.voice.stock.add("5 0.5")
            self.voice.rvc_converter.convert = lambda *a, **k: 1 / 0
            self.q.enqueue("5 0.5")
            self.assertTrue(drained(self.q))
            self.assertEqual((5 in numbers(), len(os.listdir(folder))), (True, 1))

    def test_an_old_recording_is_played_at_once_and_made_again_after(self):
        with tempfile.TemporaryDirectory() as folder:
            self.voice.stock_folder, self.voice.stock = folder, set()
            self.voice.prepare(["4 hello"])                 # before anybody says it
            at, end = self.voice.kept_at("4 hello"), time.time() + 8
            while not at.exists() and time.time() < end:
                time.sleep(0.05)
            self.assertEqual((at.exists(), len(Theirs.asked), numbers()), (True, 1, []))
            long_ago = time.time() - 6 * 86400
            os.utime(at, (long_ago, long_ago))
            self.q.enqueue("4 hello")
            self.assertTrue(drained(self.q))
            self.assertEqual((numbers(), len(Theirs.asked)), ([4], 1))
            end = time.time() + 8
            while len(Theirs.asked) < 2 and time.time() < end:
                time.sleep(0.05)
            time.sleep(0.4)
            self.assertEqual(len(Theirs.asked), 2)
            self.assertGreater(at.stat().st_mtime, time.time() - 60)

    def test_the_converter_is_not_loaded_while_theirs_is_the_voice(self):
        loads = []

        def load():
            loads.append(1)
            self.voice.rvc_converter, self.voice._rvc_ready = Converter(), True
        self.voice._init_rvc_background = load
        self.voice.use("elevenlabs")
        self.assertIsNone(self.voice.rvc_converter)
        self.q.enqueue("2 x")
        self.assertTrue(drained(self.q))
        self.assertEqual((numbers(), loads), ([2], []))
        # They fail: ours says it, and waits for its converter rather than sound like somebody else.
        Theirs.fail = (401, {"message": "no"})
        self.q.enqueue("3 0.5")
        self.assertTrue(drained(self.q))
        self.assertEqual((numbers(), loads, len(self.voice.rvc_converter.given) > 0), ([2, 3], [1], True))

    def test_changing_back_is_our_voice_from_the_next_line(self):
        self.voice.use("streamaudio")
        self.q.enqueue("[laughs] 5 0.3")
        self.assertTrue(drained(self.q))
        self.assertEqual((numbers(), Theirs.asked), ([5], []))
        self.voice.voice = None
        self.assertRaises(ValueError, self.voice.use, "streamaudio")

    def test_without_our_voice_installed_it_still_speaks_and_a_failure_is_only_told(self):
        self.voice.voice = None
        self.q.enqueue("2 x")
        self.assertTrue(drained(self.q))
        self.assertEqual(numbers(), [2])
        self.voice.elevenlabs.key = ""
        self.q.enqueue("3 x")
        self.assertTrue(drained(self.q))
        self.assertEqual((numbers(), len(self.told)), ([2], 1))


if __name__ == "__main__":
    unittest.main()
