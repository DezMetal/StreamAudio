# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 D-Net Lab <https://lab.dnet.live>
"""Piper beside the program that speaks: the real Piper, a real voice from models/.

    python3 test_piper_apart.py
"""
import glob
import os
import subprocess
import sys
import tempfile
import time
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FOUND = sorted(glob.glob(os.path.join(HERE, "models", "*", "*.onnx.json")), key=lambda p: os.path.getsize(p[:-5]))


def alive(pid):
    out = subprocess.run(["tasklist", "/FI", "PID eq %d" % pid, "/NH"], capture_output=True, text=True).stdout
    return str(pid) in out


@unittest.skipUnless(FOUND, "no Piper voice in models/")
class Beside(unittest.TestCase):
    def settings(self):
        return {"model_path": FOUND[0][:-5], "config_path": FOUND[0], "piper": {"apart": True}, "rvc": {"enabled": False}}

    def test_a_line_is_made_and_piper_is_never_in_this_program(self):
        code = ("import sys, main; v = main.Voice(%r, headless=True)\n"
                "s = v._whole('One small step.', lambda: True)\n"
                "print(len(s) / v.output_rate, int(abs(s).max()), 'piper' in sys.modules)\n"
                "v.voice.close()" % self.settings())
        ran = subprocess.run([sys.executable, "-c", code], cwd=HERE, capture_output=True, text=True, timeout=60)
        seconds, loud, inside = ran.stdout.split()[-3:]
        self.assertGreater(float(seconds), 0.5, ran.stderr)
        self.assertGreater(int(loud), 1000)
        self.assertEqual(inside, "False")

    def test_one_that_dies_is_started_again_and_the_reason_is_told(self):
        import piper_apart
        told, started = [], []
        v = piper_apart.Apart(FOUND[0][:-5], FOUND[0])
        self.addCleanup(v.close)
        v.on_trouble, v.on_started = told.append, started.append
        self.assertTrue(list(v.synthesize("One.")))
        v._beside.kill()
        v._beside.wait()
        self.assertTrue(list(v.synthesize("Two.")))
        self.assertEqual((len(started), told), (2, []))
        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
            f.write(b"not a voice")
        self.addCleanup(os.remove, f.name)
        bad = piper_apart.Apart(f.name, FOUND[0])
        bad.on_trouble = told.append
        with self.assertRaises(RuntimeError):
            list(bad.synthesize("Three."))
        bad.close()
        self.assertEqual(len(told), 1)
        self.assertEqual(list(bad.synthesize("Put away.")), [])

    @unittest.skipUnless(os.name == "nt", "tasklist")
    def test_it_ends_when_its_host_is_killed(self):
        code = ("import piper_apart, time; v = piper_apart.Apart(%r, %r)\n"
                "list(v.synthesize('One.')); print(v._beside.pid, flush=True); time.sleep(60)" % (FOUND[0][:-5], FOUND[0]))
        host = subprocess.Popen([sys.executable, "-c", code], cwd=HERE, stdout=subprocess.PIPE, text=True)
        pid = int(host.stdout.readline())
        self.assertTrue(alive(pid))
        subprocess.run(["taskkill", "/F", "/PID", str(host.pid)], capture_output=True)
        host.wait(), host.stdout.close()
        end = time.time() + 10
        while alive(pid) and time.time() < end:
            time.sleep(0.2)
        self.assertFalse(alive(pid), "the voice outlived the program it spoke for")


if __name__ == "__main__":
    unittest.main()
