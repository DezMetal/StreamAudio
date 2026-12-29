# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 D-Net Lab <https://lab.dnet.live>
#
# Part of StreamAudio, created and maintained by D-Net Lab.
# Attribution is required on redistribution; the D-Net Lab name is not
# licensed by Apache-2.0 (see TRADEMARKS.md).
import copy
import sys
import time
import sounddevice as sd
from contextlib import contextmanager, nullcontext
import numpy as np
import re
import wave
import io
from random import choice, uniform, randint
import json
import os
import logging
from types import SimpleNamespace
# What our voice's changes of pitch and pace are made with. A host that ships only the
# hosted voice (hosted_voice.py), or Piper apart, may leave these out.
NOT_HERE = None
try:
    from audiotsm import wsola
    from audiotsm.io.array import ArrayReader, ArrayWriter
    from scipy.signal import resample
    from perlin_noise import PerlinNoise
except ImportError as e:
    NOT_HERE = str(e)
try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.progress import Progress
    from rich.syntax import Syntax
except ImportError:             # only colours a terminal
    Console = None
# --- NEW IMPORTS FOR DAEMON ---
from multiprocessing.connection import Listener, Client
import subprocess
import atexit
import threading
import queue

script_dir = os.path.dirname(os.path.abspath(__file__))

# For PyInstaller bundles: app_dir is where the exe lives (user-writable, persistent)
# script_dir points to _MEIPASS (temp, read-only bundled files)
if getattr(sys, 'frozen', False):
    app_dir = os.path.dirname(sys.executable)
else:
    app_dir = script_dir

if script_dir not in sys.path:
    sys.path.insert(0, script_dir)
from rvc_inference import RVC_ONNX_RATE, to_rate
import expression
import hosted_voice
import stock_lines
import piper_apart

SynthesisConfig = SimpleNamespace       # Piper's own, once Piper is in this program


def _load_piper(settings):
    """Our voice: in this program, or beside it (piper_apart.py) where the host asks for that."""
    global SynthesisConfig
    if (settings.get('piper') or {}).get('apart'):
        if not settings.get('model_path'):
            raise RuntimeError("our own voice is not set up here")
        return piper_apart.Apart(settings['model_path'], settings['config_path'])
    if NOT_HERE:
        raise RuntimeError("our own voice is not installed here (%s)" % NOT_HERE)
    from piper import PiperVoice, SynthesisConfig
    return PiperVoice.load(settings['model_path'], settings['config_path'])

# --- HELPER FUNCTIONS ---
def _update_settings(original, update):
    for key, value in update.items():
        if isinstance(value, dict) and key in original:
            original[key] = _update_settings(original.get(key, {}), value)
        else:
            original[key] = value
    return original

# --- SETTINGS ---
DEFAULT_SETTINGS = {
    # Whose voice: "streamaudio" (ours, made here) or "elevenlabs" (hosted_voice.py).
    "engine": "streamaudio",
    "elevenlabs": dict(hosted_voice.DEFAULTS),
    "model_path": os.path.join(script_dir, "models/femV1/en_US-hfc_female-medium.onnx"),
    "config_path": os.path.join(script_dir, "models/femV1/en_US-hfc_female-medium.onnx.json"),
    "start_phrases": ["initializing", "starting program", "hello", "ready", "initialize"],
    "stop_phrases": ["terminating", "ending program", "goodbye", "terminated", "shutting down"],
    "piper": {
        "speed": 1.0,
        "noise_scale": 0.67,
        "noise_w": 0.8
    },
    "dynamics": {
        "pause_comma_range": [50, 80],
        "pause_period_range": [110, 350],
        "noise_step": 0.2,
        "pitch_range": [-.3, 1.25],
        "pitch_deviation": 0.075,
        "scale_range": [0.85, 1.2],
        "scale_deviation": 0.075
    },
    "rvc": {
        "enabled": True,            # RVC enabled by default
        "model_path": None,         # settings_default.json names the one that comes with this
        "index_path": None,         # Optional path to .index file for better quality
        "pitch_shift": 1,           # Slight pitch adjustment
        "pitch_method": "rmvpe",    # Pitch extraction: rmvpe (best quality, slow), pm (fastest), harvest (balanced)
        "index_rate": 0.5,          # Feature search ratio (0.0-1.0)
        "protect": 0.5,             # Protection for voiceless consonants (0.0-0.5)
        "device": "cpu",            # Computation device: "cpu" or "cuda:0" (GPU recommended for speed)
        "fast_mode": True           # Skip dynamics processing for lower latency (recommended when RVC enabled)
    }
}

# Load settings_default.json if it exists (provides better defaults than hardcoded)
_default_settings_path = os.path.join(script_dir, "settings_default.json")
if os.path.exists(_default_settings_path):
    try:
        with open(_default_settings_path, 'r') as f:
            DEFAULT_SETTINGS = _update_settings(DEFAULT_SETTINGS, json.load(f))
    except Exception:
        pass  # Fall back to hardcoded defaults

# Resolve relative paths to be relative to script_dir (not CWD)
def _resolve_path(path):
    """Resolve path: check app_dir first (user-customizable), fallback to script_dir (bundled)."""
    if not path:
        return path
    if os.path.isabs(path):
        return path
    # Check user's install dir first (allows custom models)
    app_resolved = os.path.join(app_dir, path)
    if os.path.exists(app_resolved):
        return app_resolved
    # Fallback to bundled resources
    return os.path.join(script_dir, path)

# Fix model paths
DEFAULT_SETTINGS["model_path"] = _resolve_path(DEFAULT_SETTINGS.get("model_path"))
DEFAULT_SETTINGS["config_path"] = _resolve_path(DEFAULT_SETTINGS.get("config_path"))
if "rvc" in DEFAULT_SETTINGS and DEFAULT_SETTINGS["rvc"].get("model_path"):
    DEFAULT_SETTINGS["rvc"]["model_path"] = _resolve_path(DEFAULT_SETTINGS["rvc"]["model_path"])
if "rvc" in DEFAULT_SETTINGS and DEFAULT_SETTINGS["rvc"].get("index_path"):
    DEFAULT_SETTINGS["rvc"]["index_path"] = _resolve_path(DEFAULT_SETTINGS["rvc"]["index_path"])



# How long the output device stays open after she has stopped talking.
#
# Opening it is not free, and it was being opened and closed per call: a reply
# streamed as several fragments paid that setup once per fragment, at the front
# of each one, where it is heard. But the daemon stays hot between calls, so
# holding the device for the life of the process would mean holding it through
# hours of silence. So it is kept while she is talking and released once she
# has stopped -- armed by a timer that the next utterance cancels, never a loop
# watching for silence.
IDLE_STREAM_SECONDS = 20.0

# How often the loudness of what is being played is reported, per second.
# Playback is written to the device in slices this long, so the report is
# tied to the sound going out and costs no loop or timer of its own. 12 a
# second is enough for a mouth to follow speech.
LEVEL_HZ = 12

# How a sentence is cut up for the voice converter.
#
# Piper hands over a whole sentence at once, quickly (7s of speech in 0.4s).
# Converting is the slow part, between half and all of the time the speech itself
# lasts, and it was done on the whole sentence before any of it was played. After
# a short opening line that was heard as silence: "Exactly.", then five seconds
# of nothing (measured 2026-12-19, tools/queue_timing.py).
#
# So a sentence is converted in pieces, each cut at its quietest point. Each
# piece is converted with a little of the speech on both sides of it, which is
# then trimmed, so the converter never hears a word begin out of nowhere.
#
# How large the pieces are follows from how fast this computer converts. Slower
# than she speaks, the first piece has to be long enough that the rest keeps up;
# faster, it can be short. Nothing is held back once it is made.
SHORTEST_PIECE = 0.7
LONGEST_PIECE = 3.0
CONTEXT_BEFORE = 0.2
CONTEXT_AFTER = 0.06            # covers the ~25ms the model drops, and the fade
JOIN_FADE = 0.02


def _next_piece(ahead, pace):
    """Seconds of speech that can be made while `ahead` seconds are playing."""
    fits = ahead / (pace * 1.1) - CONTEXT_BEFORE - CONTEXT_AFTER
    return min(LONGEST_PIECE, max(SHORTEST_PIECE, fits))


def _first_piece(total, pace):
    """The shortest first piece the rest of the sentence can keep up with."""
    first = 1.0
    while first < total:
        ahead, left = first, total - first
        while left > 0:
            size = min(left, _next_piece(ahead, pace))
            work = (size + CONTEXT_BEFORE + CONTEXT_AFTER) * pace
            if work > ahead:
                break
            ahead, left = ahead - work + size, left - size
        if left <= 0:
            return first
        first += 0.2
    return total


def _quiet_cut(audio, rate, start, low, high):
    """The quietest point between `low` and `high` seconds after `start`."""
    if len(audio) - start <= int(rate * (high + 0.4)):
        return len(audio)
    low, high = start + int(rate * low), start + int(rate * high)
    win = max(1, int(rate * 0.02))
    level = np.convolve(np.abs(audio[low:high].astype(np.float32)), np.ones(win) / win, "same")
    edge = win // 2             # the window is not full there, so it reads too quiet
    return low + edge + int(np.argmin(level[edge:len(level) - edge]))


def _spoken_pieces(voice, text, go_on, say, wanted=None):
    """Speak `text` as pieces of sound at `voice.output_rate`, in order.

    The one way live speech is made, for SpeechQueue and say_fast alike. `go_on`
    is asked before each conversion: it may wait for its turn, and False ends it.
    `wanted` is the same question without the wait. ElevenLabs is asked only that:
    their computer does the work, so the next line can be made while this one is.

    What the program says over and over is played from its recording (stock_lines.py).
    """
    at = voice.kept_at(text)
    sound = stock_lines.played(at) if at else None
    if sound is not None:
        for i in range(0, len(sound), voice.output_rate // 10):
            if not (wanted or go_on)():
                return
            yield sound[i:i + voice.output_rate // 10]
        if stock_lines.old(at, voice.stock_days):
            voice.make_again(text)
        return
    yield from _made_pieces(voice, text, go_on, say, wanted, at)


def _made_pieces(voice, text, go_on, say, wanted=None, at=None):
    """The sound of `text`, made now. Kept at `at` if every bit of it was made, in the voice it is kept as."""
    whole, still = [], wanted or go_on
    if voice.hosted and time.monotonic() >= voice._hosted_rests:
        begun = False
        try:
            for piece in voice.elevenlabs.speak(text, still):
                begun = True
                if at:
                    whole.append(piece)
                yield piece
            if whole and still():
                stock_lines.keep(at, np.concatenate(whole))
            return
        except hosted_voice.Trouble as e:
            voice._hosted_trouble(e, say)
            if begun:
                return          # most of it was heard; not said twice
    hers, plain = not voice.hosted, voice._plain
    voice._need_converter(still)
    for piece in _our_pieces(voice, text, go_on, say):
        if at and hers:
            whole.append(piece)
        yield piece
    # Never one with the plain voice in it: the converter was not up yet, or failed.
    if whole and still() and voice._plain == plain and voice.converting == voice._converts:
        stock_lines.keep(at, np.concatenate(whole))


def _our_pieces(voice, text, go_on, say):
    """`text` in our own voice."""
    # It takes no direction.
    text = expression.plain(text)
    if voice.voice is None or not text.strip():
        return
    rate, out_rate = voice.voice.config.sample_rate, voice.output_rate
    fade = int(out_rate * JOIN_FADE)
    ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)

    for chunk in voice.voice.synthesize(text, _synth_config(voice.settings)):
        audio = np.frombuffer(chunk.audio_int16_bytes, dtype=np.int16)
        if not len(audio):
            continue
        if not voice.converting:
            if not go_on():
                return
            voice._plain += voice._converts
            yield to_rate(audio, rate, out_rate)
            continue

        start, made, tail, began_playing = 0, 0.0, None, None
        while start < len(audio):
            if not go_on():
                return
            if began_playing is None:
                # Never shorter than planned: the rest is counting on it.
                size = _first_piece(len(audio) / rate, voice._pace)
                end = _quiet_cut(audio, rate, start, size, size + 0.4)
            else:
                size = _next_piece(made - (time.perf_counter() - began_playing), voice._pace)
                end = _quiet_cut(audio, rate, start, max(0.5, size - 0.4), size)
            last = end == len(audio)
            lead = max(0, start - int(rate * CONTEXT_BEFORE))
            given = audio[lead:end + int(rate * CONTEXT_AFTER)]
            began = time.perf_counter()
            sound = voice._convert(given, say)
            pace = (time.perf_counter() - began) / (len(given) / rate)
            # Slower counts at once, faster is believed gradually: the cost of
            # being wrong is a hole in the middle of a sentence.
            voice._pace = max(pace, voice._pace + 0.3 * (pace - voice._pace))

            skip = int((start - lead) * out_rate / rate)
            want = int(end * out_rate / rate) - int(start * out_rate / rate)
            sound = sound[skip:] if last else sound[skip:skip + want + fade]
            if tail is not None and len(sound) >= fade:
                sound = sound.copy()
                sound[:fade] = np.rint(tail * (1 - ramp) + sound[:fade] * ramp)
            if not last:
                sound, tail = sound[:-fade], sound[-fade:].astype(np.float32)
            if began_playing is None:
                began_playing = time.perf_counter()
            made += len(sound) / out_rate
            start = end
            yield sound


# --- CORE CLASSES ---

_MARKUP = re.compile(r"\[/?(?:bold |dim )?(?:[a-z_]+)(?: [a-z_]+)*\]")
logger = logging.getLogger("StreamAudio")


def _level_for(text):
    """What a rich-marked line means when there is no console to colour it."""
    lowered = text.lower()
    if "debug" in lowered:
        return logging.DEBUG
    if "[red" in lowered or "[bold red" in lowered or "critical" in lowered or "error" in lowered:
        return logging.ERROR
    if "[yellow" in lowered or "[bold yellow" in lowered or "warning" in lowered or "failed" in lowered:
        return logging.WARNING
    return logging.INFO


def _say(console, headless, text, level=None):
    """Console when there is one; the logging module when there is not.

    Headless used to mean "some lines vanish and some print anyway", which is
    how a host application ended up with pitch statistics on its terminal.
    """
    if not headless and console is not None:
        console.print(text)
        return
    logger.log(level if level is not None else _level_for(text),
               _MARKUP.sub("", text).strip())


class DynamicsGenerator:
    def __init__(self, settings, seed=None):
        self.settings = settings
        if seed is None:
            seed = randint(1, 1000)
        self.seed = seed
        self.reset()

    def reset(self):
        self.noise_pos = 0
        self.pitch_noise = PerlinNoise(octaves=4, seed=self.seed)
        self.scale_noise = PerlinNoise(octaves=4, seed=self.seed + 1)

    def _map_noise_to_range(self, noise_val, value_range, deviation):
        center = (value_range[0] + value_range[1]) / 2
        span = (value_range[1] - value_range[0]) / 2
        return center + (noise_val * span * deviation)

    def process(self, text):
        parts = re.split(r'(\[dynamics=(?:on|off)\])', text, flags=re.IGNORECASE)
        processed_text = ""
        dynamics_on = True

        for part in parts:
            if not part: continue
            if re.match(r'\[dynamics=on\]', part, re.IGNORECASE):
                dynamics_on = True; continue
            elif re.match(r'\[dynamics=off\]', part, re.IGNORECASE):
                dynamics_on = False; continue

            if dynamics_on:
                sentences = re.split(r'(?<=[.?!])\s+', part)
                for sentence in sentences:
                    if not sentence.strip(): continue
                    self.noise_pos += self.settings['noise_step']
                    pitch_val = self._map_noise_to_range(self.pitch_noise(self.noise_pos), self.settings['pitch_range'], self.settings['pitch_deviation'])
                    scale_val = self._map_noise_to_range(self.scale_noise(self.noise_pos), self.settings['scale_range'], self.settings['scale_deviation'])
                    temp_sentence = f"[scale={scale_val:.2f}][pitch={pitch_val:.2f}]{sentence}"
                    temp_sentence = temp_sentence.replace(',', f', [pause={randint(*self.settings["pause_comma_range"])}]')
                    if temp_sentence.endswith('.') or temp_sentence.endswith(':'): temp_sentence = temp_sentence[:-1] + f'. [pause={randint(*self.settings["pause_period_range"])}]'
                    elif temp_sentence.endswith('?'): temp_sentence = temp_sentence[:-1] + f'? [pause={randint(*self.settings["pause_period_range"])}]'
                    elif temp_sentence.endswith('!'): temp_sentence = temp_sentence[:-1] + f'! [pause={randint(*self.settings["pause_period_range"])}]'
                    processed_text += temp_sentence + " "
            else:
                processed_text += part
        return f"{processed_text.strip()} [scale=1][pitch=0]"

def _synth_config(settings):
    """Piper's settings as Piper takes them, read from where they are written.

    Every synthesis path read settings["stream_audio"]["piper"], a key the
    settings file never has (a host writes its `stream_audio` block as the
    file itself, so `piper` is at the top), and set `noise_w`, a name Piper
    does not have (`noise_w_scale`). So speed, noise and noise width never
    applied: every voice played at Piper's defaults whatever its host
    configured (found 2026-12-13). Settings and models belong to each host
    (they are not in this repo); this reads whatever the host gave.
    `volume` is Piper's own gain, 1.0 unchanged.
    """
    piper_settings = (settings or {}).get('piper') \
        or (settings or {}).get('stream_audio', {}).get('piper', {}) or {}
    config = SynthesisConfig()
    speed = piper_settings.get('speed', 1.0)
    if speed and speed > 0:
        config.length_scale = 1.0 / speed
    config.noise_scale = piper_settings.get('noise_scale', 0.667)
    config.noise_w_scale = piper_settings.get('noise_w', 0.8)
    if piper_settings.get('volume') is not None:
        config.volume = float(piper_settings['volume'])
    return config


def _loudness(piece):
    """How loud a slice of 16-bit sound is, 0.0 (silence) to 1.0 (full scale)."""
    if not len(piece):
        return 0.0
    rms = float(np.sqrt(np.mean(np.square(piece.astype(np.float32)))))
    return min(1.0, rms / 32768.0)


class SpeechQueue:
    """
    Manages pre-buffering of TTS+RVC audio for seamless playback.

    Uses PARALLEL processing with ordered playback:
    - Multiple worker threads process sentences simultaneously
    - Sentences are assigned sequence numbers for ordering
    - Playback waits for audio in sequence order

    Key insight: While sentence N is playing, sentences N+1, N+2 are already processing.

    `on_level`, when given, is called as on_level(level) with the loudness (0.0
    to 1.0) of the sound being played, LEVEL_HZ times a second while she speaks,
    and with 0.0 when a sentence ends or is cut off. A host that moves a mouth
    to her voice sets it; it runs on the playback thread, so it must not block.
    """

    def _say(self, text, level=None):
        _say(getattr(self, "console", None), getattr(self, "headless", False), text, level)

    def __init__(self, voice_instance, headless=False, num_workers=2, on_level=None):
        self.voice = voice_instance
        self.headless = headless
        self.console = Console() if Console and not headless else None
        self.num_workers = num_workers
        self.on_level = on_level

        # Queues
        self.text_queue = queue.Queue()  # (sequence_id, text)
        self.audio_buffers = {}  # sequence_id -> list of audio chunks
        self.audio_ready = {}   # sequence_id -> Event (signals when all chunks are ready)
        self._buffer_lock = threading.Lock()

        # Playback coordination
        self._next_sequence = 0  # Next sequence number to assign
        self._playback_sequence = 0  # Next sequence number to play
        self._playback_ready = threading.Condition()

        # Control flags
        self._stop_event = threading.Event()
        self._interruptions = 0
        self._is_running = False

        # Threads
        self._worker_threads = []
        self._playback_thread = None

    def start(self):
        """Start background processing and playback threads."""
        if self._is_running:
            return

        self._stop_event.clear()
        self._is_running = True
        # Sequence numbers are never handed out twice. A slot that is gone is how
        # a worker knows its sentence was dropped, so a reused number would let
        # an abandoned sentence speak into a new one's place.

        # Start multiple worker threads for parallel processing
        for i in range(self.num_workers):
            t = threading.Thread(target=self._worker_loop, daemon=True, name=f"SpeechQueue-Worker-{i}")
            t.start()
            self._worker_threads.append(t)

        # Start playback thread
        self._playback_thread = threading.Thread(target=self._playback_loop, daemon=True, name="SpeechQueue-Playback")
        self._playback_thread.start()

        self._say(f"[green]✔ SpeechQueue started with {self.num_workers} workers[/green]")

    def stop(self):
        """Stop all threads and clear queues."""
        if not self._is_running:
            return

        self._stop_event.set()
        self._is_running = False

        # Wake up any waiting threads
        with self._playback_ready:
            self._playback_ready.notify_all()

        # Clear queues
        while not self.text_queue.empty():
            try:
                self.text_queue.get_nowait()
            except queue.Empty:
                break

        # Wait for threads to finish
        for t in self._worker_threads:
            if t.is_alive():
                t.join(timeout=1.0)
        self._worker_threads.clear()

        if self._playback_thread and self._playback_thread.is_alive():
            self._playback_thread.join(timeout=2.0)

        # Clear buffers
        with self._buffer_lock:
            self.audio_buffers.clear()
            self.audio_ready.clear()

        self._say("[yellow]SpeechQueue stopped[/yellow]")

    def enqueue(self, text: str):
        """
        Add text to be spoken (non-blocking).
        Assigns a sequence number for ordered playback.
        """
        if not self._is_running:
            self.start()

        if text and text.strip():
            # Assign the sequence and create its slot atomically. A host that
            # streams sentences can enqueue from more than one thread, and two
            # callers reading _next_sequence before either increments it would
            # collide on the same slot.
            with self._buffer_lock:
                seq_id = self._next_sequence
                self._next_sequence += 1
                self.audio_buffers[seq_id] = []
                self.audio_ready[seq_id] = threading.Event()

            self.text_queue.put((seq_id, text))
            # Playback may be parked waiting for exactly this sequence.
            with self._playback_ready:
                self._playback_ready.notify_all()

    def clear(self):
        """Clear pending utterances.

        Discarding queued TEXT is not enough. Every enqueued item also has a
        reserved buffer slot, and playback advances strictly in sequence order
        -- so dropping the text while leaving the slots behind leaves playback
        parked forever on a sequence whose audio will never be produced. The
        queue then appears to hang, and is_empty() never returns True again.

        So: drop the text, drop the slots, and fast-forward playback past
        everything that was discarded.
        """
        dropped = 0
        while not self.text_queue.empty():
            try:
                self.text_queue.get_nowait()
                dropped += 1
            except queue.Empty:
                break

        with self._buffer_lock:
            self.audio_buffers.clear()
            # Release anyone blocked on a slot that is now gone.
            for ev in self.audio_ready.values():
                ev.set()
            self.audio_ready.clear()
            # Nothing below _next_sequence will ever play now.
            self._playback_sequence = self._next_sequence

        with self._playback_ready:
            self._playback_ready.notify_all()

        if not self.headless and dropped:
            self._say(f"[yellow]SpeechQueue cleared ({dropped} pending)[/yellow]")

    def interrupt(self):
        """Interrupt current speech and drop everything waiting.

        What is enqueued AFTER this is spoken, however soon it comes. A flag held
        up for half a second used to discard that too: the first sentence of her
        next reply, taken off the queue and never spoken.
        """
        self._interruptions += 1
        self.clear()
        self.voice.stop()

    def is_empty(self):
        """Check if the queue has no pending or playing items."""
        with self._buffer_lock:
            has_buffers = bool(self.audio_buffers)
        return self.text_queue.empty() and not has_buffers

    def _wanted(self, seq_id):
        """Is this sentence still to be spoken? clear() takes its slot away."""
        with self._buffer_lock:
            return seq_id in self.audio_buffers and not self._stop_event.is_set()

    def _worker_loop(self):
        """Background worker that processes text into audio (parallel-safe)."""
        while not self._stop_event.is_set():
            try:
                seq_id, text = self.text_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                self._process_sentence(seq_id, text)
            except Exception as e:
                self._say(f"[red]Worker error, a sentence was not spoken: {e}[/red]")
            finally:
                # Whatever happened, this sentence is over. Playback goes strictly
                # in order, so one left open silences everything behind it.
                with self._buffer_lock:
                    ready = self.audio_ready.get(seq_id)
                    if ready is not None:
                        ready.set()
                with self._playback_ready:
                    self._playback_ready.notify_all()

    def _my_turn(self, seq_id):
        """Wait until every earlier sentence is converted. False if dropped.

        One conversion uses the whole processor. Two at once make the sentence
        someone is waiting for share it with one nobody has reached yet.
        """
        while self._wanted(seq_id):
            with self._buffer_lock:
                earlier = any(s < seq_id and not ready.is_set()
                              for s, ready in self.audio_ready.items())
            if not earlier:
                return True
            with self._playback_ready:
                self._playback_ready.wait(timeout=0.05)
        return False

    def _process_sentence(self, seq_id: int, text: str):
        """Make one sentence and put its pieces in its slot as they are ready."""
        for piece in _spoken_pieces(self.voice, text,
                                    lambda: self._my_turn(seq_id), self._say,
                                    lambda: self._wanted(seq_id)):
            with self._buffer_lock:
                if seq_id not in self.audio_buffers:
                    return
                self.audio_buffers[seq_id].append(piece)
            with self._playback_ready:
                self._playback_ready.notify_all()

    def _playback_loop(self):
        """Background thread that plays audio in sequence order."""
        while not self._stop_event.is_set():
            with self._buffer_lock:
                seq_id = self._playback_sequence
                waiting = seq_id in self.audio_buffers
            if not waiting:
                with self._playback_ready:
                    self._playback_ready.wait(timeout=0.1)
                continue
            try:
                # The voice's own stream: held between sentences, reopened when
                # the device went away, and silenced at once by voice.stop().
                with self.voice._speaking_stream(self.voice.output_rate) as stream:
                    self._play_sentence(seq_id, stream)
            except Exception as e:
                self._say(f"[red]Playback error: {e}[/red]")
            with self._buffer_lock:
                self.audio_buffers.pop(seq_id, None)
                self.audio_ready.pop(seq_id, None)
                # clear() may have moved playback on already. Stepping once more
                # from there skipped the next sentence, for good.
                if self._playback_sequence == seq_id:
                    self._playback_sequence += 1

    def _report_level(self, level):
        """Tell the host how loud the sound going out is. Never lets it break playback."""
        if self.on_level is None:
            return
        try:
            self.on_level(level)
        except Exception as e:
            self._say(f"[yellow]on_level failed: {e}[/yellow]")

    def _play_sentence(self, seq_id, stream):
        if stream is None:
            self._say("[red]Playback error: no output device, a sentence was not heard[/red]")
        # Written in slices of 1/LEVEL_HZ s, so each write is one loudness report.
        step = max(1, int(self.voice.output_rate / LEVEL_HZ))
        try:
            while self._wanted(seq_id):
                # Both read under one lock: the last piece is stored before the
                # sentence is marked finished, so finished and empty means all heard.
                with self._buffer_lock:
                    pieces, ready = self.audio_buffers.get(seq_id), self.audio_ready.get(seq_id)
                    piece = pieces.pop(0) if pieces else None
                    finished = ready is None or ready.is_set()
                if piece is None:
                    if finished:
                        return
                    with self._playback_ready:
                        self._playback_ready.wait(timeout=0.05)
                    continue
                for i in range(0, len(piece) if stream is not None else 0, step):
                    if not self._wanted(seq_id):
                        return
                    part = piece[i:i + step]
                    self._report_level(_loudness(part))
                    stream.write(part)
        finally:
            # Ended, finished or cut off: the mouth closes.
            self._report_level(0.0)

    def _synthesize_to_buffer(self, text: str) -> np.ndarray:
        """
        Synthesize text to audio buffer without playing.

        This uses the fast_mode path if RVC is enabled, otherwise falls back to full synthesis.
        Returns numpy array of int16 audio samples at `voice.output_rate`.
        """
        if self.voice.hosted:
            interruptions = self._interruptions
            return self.voice._whole(text, lambda: self._interruptions == interruptions)
        text = expression.plain(text)
        # Use the fast path which already handles RVC
        use_fast = (
            self.voice._rvc_settings.get('fast_mode', False)
            and self.voice.rvc_converter is not None
            and self.voice._rvc_ready
        )

        if use_fast:
            return self._synthesize_fast_to_buffer(text)
        else:
            return self._synthesize_full_to_buffer(text)

    def _synthesize_fast_to_buffer(self, text: str) -> np.ndarray:
        """Fast synthesis path with RVC - returns audio buffer."""
        synth_config = _synth_config(self.voice.settings)
        interruptions = self._interruptions

        chunk_buffer = []
        for chunk in self.voice.voice.synthesize(text, synth_config):
            if self._interruptions != interruptions:
                return None
            chunk_buffer.append(np.frombuffer(chunk.audio_int16_bytes, dtype=np.int16))

        if not chunk_buffer:
            return None
        return self.voice._convert(np.concatenate(chunk_buffer), self._say)

    def _synthesize_full_to_buffer(self, text: str) -> np.ndarray:
        """Full synthesis path with dynamics - returns audio buffer."""
        # Process with dynamics
        processed_text = self.voice.dynamics_generator.process(text)

        tag_regex = r'(\[pause=\d+\]|\[scale=[\d.]+\]|\[pitch=[\d.-]+\]|\[noise_scale=[\d.]+\]|\[noise_w=[\d.]+\])'
        parts = [p for p in re.split(tag_regex, processed_text) if p]

        sample_rate = self.voice.voice.config.sample_rate
        channels = 1
        synth_config = _synth_config(self.voice.settings)

        current_pitch_semitones = 0
        all_audio_data = []
        interruptions = self._interruptions

        for part in parts:
            if self._interruptions != interruptions:
                return None

            if part.startswith('[pause='):
                duration_ms = int(part.strip('[]').split('=')[1])
                silence = np.zeros(int(sample_rate * (duration_ms / 1000.0)), dtype=np.int16)
                all_audio_data.append(silence)
            elif part.startswith('[scale='):
                scale_val = float(part.strip('[]').split('=')[1])
                synth_config.length_scale = 1.0 / scale_val if scale_val != 0 else 1.0
            elif part.startswith('[pitch='):
                pitch_val = float(part.strip('[]').split('=')[1])
                current_pitch_semitones = -1 * pitch_val
            elif part.startswith('[noise_scale='):
                synth_config.noise_scale = float(part.strip('[]').split('=')[1])
            elif part.startswith('[noise_w='):
                synth_config.noise_w = float(part.strip('[]').split('=')[1])
            else:
                if not part.strip():
                    continue
                raw_chunks = [np.frombuffer(c.audio_int16_bytes, dtype=np.int16)
                             for c in self.voice.voice.synthesize(part, synth_config)]
                if not raw_chunks:
                    continue
                audio_int16 = np.concatenate(raw_chunks)
                final_part_audio = audio_int16

                if current_pitch_semitones != 0:
                    speed = 2.0 ** (current_pitch_semitones / 12.0)
                    audio_float32 = (audio_int16 / 32768.0).astype(np.float32)
                    reader = ArrayReader(audio_float32.reshape(channels, -1))
                    writer = ArrayWriter(channels=channels)
                    wsola(channels=channels, speed=speed).run(reader, writer)
                    stretched_audio = writer.data
                    resampled_audio = resample(stretched_audio, len(audio_int16), axis=1)
                    final_part_audio = (resampled_audio.flatten() * 32768.0).astype(np.int16)

                all_audio_data.append(final_part_audio)

        if not all_audio_data:
            return None

        final_audio = np.concatenate(all_audio_data)

        return self.voice._convert(final_audio, self._say)

class _AtVolume:
    """The output stream, with what is written to it turned down to the voice's volume.
    Asked at each write, so a change is heard within the sentence being said."""

    def __init__(self, stream, voice):
        self._stream, self._voice = stream, voice

    def write(self, audio):
        volume = self._voice.volume
        if volume < 1:
            # Squared: a share of loudness as it is heard, so half sounds like half.
            audio = (np.asarray(audio) * volume ** 2).astype(np.int16)
        return self._stream.write(audio)

    def __getattr__(self, name):
        return getattr(self._stream, name)


class Voice:
    def _say(self, text, level=None):
        _say(getattr(self, "console", None), getattr(self, "headless", False), text, level)

    def __init__(self, settings_path="settings.json", headless=False):
        self.console = Console() if Console else None
        self.headless = headless or Console is None
        # A DEEP copy. A shallow one shared the nested `piper` and `dynamics`
        # dicts between every Voice in a process, and _update_settings writes
        # into them in place: the second voice loaded (a talk-room guest)
        # rewrote the first one's speed and noise for good (2026-12-13).
        self.settings = copy.deepcopy(DEFAULT_SETTINGS)
        if isinstance(settings_path, dict):         # a host that keeps its own settings
            self.settings = _update_settings(self.settings, copy.deepcopy(settings_path))
        elif os.path.exists(settings_path):
            try:
                with open(settings_path, 'r') as f:
                    self.settings = _update_settings(self.settings, json.load(f))
                self._say(f"[green]✔ Loaded settings from {settings_path}[/green]")
            except Exception as e:
                self._say(f"[bold red]Error loading {settings_path}: {e}[/bold red]")

        #: See HostedVoice: told what each hosted line cost, and asked before one is made.
        self.on_cost = self.refused = None
        #: Lines the program itself says over and over, and the folder their recordings are
        #: kept in (stock_lines.py), whoever the voice is. Nothing else is ever kept.
        self.stock, self.stock_folder, self.stock_days = set(), None, stock_lines.REFRESH_DAYS
        self.elevenlabs = self._theirs(self.settings.get('elevenlabs'))
        self._hosted_rests = 0.0        # not asked again before this, after trouble
        #: Called with a sentence when ElevenLabs cannot speak and our voice, if
        #: there is one, does instead. Once for the same trouble, not once a line.
        self.on_trouble = None
        self._troubled = None
        self.dynamics_generator = None if NOT_HERE else DynamicsGenerator(self.settings['dynamics'], seed=1) # Use a fixed seed for deterministic tests
        self._interrupted = False

        # The one output stream, held between utterances. See IDLE_STREAM_SECONDS.
        self._stream = None
        self._stream_spec = None
        self._stream_users = 0
        self._stream_idle_timer = None
        self._stream_lock = threading.Lock()

        self._say("[cyan]Initializing TTS model...[/cyan]")
        start_time = time.time()
        #: Our voice. None where it is not installed, which only ElevenLabs can do without.
        self.voice = None
        try:
            self.voice = _load_piper(self.settings)
            self._say(f"[green]✔ Model loaded in {time.time() - start_time:.2f} seconds.[/green]")
        except Exception as e:
            if not self.hosted:
                raise
            self._say(f"[yellow]Only ElevenLabs can speak: {e}[/yellow]")

        # RVC voice converter - initialized in background to avoid blocking startup
        self.rvc_converter = None
        self._rvc_settings = self.settings.get('rvc', {})
        self._rvc_ready = False
        self._rvc_ready_callback = None
        # Seconds of conversion per second of speech, learned as she speaks.
        self._pace = 0.8

        # Loaded now only if this is the voice in use: it is over a gigabyte, and it sat
        # there unused all day while ElevenLabs spoke (2026-12-26).
        if not self.hosted:
            self._need_converter()

    # Seen by voices made without __init__ too (the tests' stand-ins).
    stock, stock_folder, stock_days = frozenset(), None, stock_lines.REFRESH_DAYS
    _plain = 0                      # times something was said without the converter it should have had
    _rvc_init_thread = _rvc_ready_callback = None
    _again, _again_lock = None, threading.Lock()

    @property
    def _converts(self):
        """Is our voice meant to go through the converter?"""
        return bool(self._rvc_settings.get('enabled') and self._rvc_settings.get('model_path'))

    def _need_converter(self, wanted=None):
        """Load the converter if our voice needs it and it is not here. With `wanted`, wait for
        one that was not loaded at the start, so she is not heard in another voice."""
        if self.voice is None or not self._converts or self._rvc_ready:
            return
        with self._again_lock:
            first = self._rvc_init_thread is None
            if first:
                self._say("[cyan]RVC voice conversion enabled - loading in background...[/cyan]")
                self._waits = wanted is not None
                self._rvc_init_thread = threading.Thread(target=self._init_rvc_background, daemon=True)
                self._rvc_init_thread.start()
        while wanted and self._waits and not self._rvc_ready and self._rvc_init_thread.is_alive() and wanted():
            self._rvc_init_thread.join(0.05)

    def kept_at(self, text):
        """Where the recording of a repeated line is, in this voice as it is set now. None for all other talk."""
        text = text.strip()
        if not self.stock_folder or text not in self.stock:
            return None
        if self.hosted:
            same = self.elevenlabs.sounds_like(text)
        else:
            s, r = self.settings, self._rvc_settings
            same = [expression.plain(text), self.output_rate, str(s.get('model_path')), s.get('piper'),
                    [r.get(k) for k in ('model_path', 'pitch_shift', 'index_path', 'index_rate', 'protect')]
                    if self._converts else None]
        return stock_lines.path(self.stock_folder, same)

    def prepare(self, lines):
        """Repeated lines known beforehand. Those with no recording yet are made while
        nothing is being said, so the first time is at once too."""
        for text in lines:
            text = str(text).strip()
            if text:
                self.stock.add(text)
                at = self.kept_at(text)
                if at and not at.exists():
                    self.make_again(text)

    def make_again(self, text):
        """Make the recording of a repeated line, once she has stopped talking."""
        with self._again_lock:
            if self._again is None:
                self._again, self._tried = queue.Queue(), set()
                threading.Thread(target=self._make_again, daemon=True, name="repeated lines").start()
        at = self.kept_at(text)
        if at and at not in self._tried:        # one that fails is tried again by the next run of the program
            self._tried.add(at)
            self._again.put((text, at))

    def _make_again(self):
        while True:
            text, at = self._again.get()
            quiet = 0
            while quiet < 4:                    # two seconds with nobody speaking
                time.sleep(0.5)
                quiet = 0 if self._stream_users else quiet + 1
            if at != self.kept_at(text):        # the voice has been changed since
                continue
            try:
                if self.hosted:                 # refused or out of reach, it is not made in another voice
                    sound = list(self.elevenlabs.speak(text))
                else:
                    self._need_converter()
                    if self._rvc_init_thread is not None:
                        self._rvc_init_thread.join()
                    before = self._plain
                    sound = list(_our_pieces(self, text, lambda: True, self._say))
                    if self._plain != before or self.converting != self._converts:
                        continue
                if sound:
                    stock_lines.keep(at, np.concatenate(sound))
                    self._tried.discard(at)
            except Exception as e:
                logger.warning("A repeated line could not be recorded: %s", e)

    @property
    def volume(self):
        """How loud everything this voice says is played, 0 to 1. Only the playing: a line kept,
        handed over as bytes or reported to a mouth (on_level) is as it was made."""
        try:
            return max(0.0, min(1.0, float(getattr(self, 'settings', {}).get('volume', 1.0))))
        except (TypeError, ValueError):
            return 1.0

    @volume.setter
    def volume(self, value):
        self.settings['volume'] = max(0.0, min(1.0, float(value)))

    @property
    def hosted(self):
        """Is ElevenLabs the voice in use?"""
        return self.settings.get('engine') == 'elevenlabs'

    def _theirs(self, settings, key=None):
        made = hosted_voice.HostedVoice(settings, key)
        made.on_cost = lambda **cost: self.on_cost and self.on_cost(**cost)
        made.refused = lambda: self.refused and self.refused()
        return made

    def use(self, engine=None, elevenlabs=None):
        """Change whose voice it is, from the next line on, with nothing loaded again.

        `elevenlabs`: any of hosted_voice.DEFAULTS. A host with a SpeechQueue calls
        its interrupt() first, so no line is left half in one voice.
        """
        if engine is not None and engine not in ('streamaudio', 'elevenlabs'):
            raise ValueError("no voice engine called %r" % (engine,))
        if engine == 'streamaudio' and self.voice is None:
            raise ValueError("StreamAudio's own voice is not installed here")
        if elevenlabs is not None:
            self.elevenlabs = self._theirs(elevenlabs, self.elevenlabs.key)
        if engine is not None:
            self.settings['engine'] = engine
        if not self.hosted:
            self._need_converter(lambda: False)     # the next line waits for it
        elif self._rvc_ready:                       # not used now, and over a gigabyte
            self.rvc_converter, self._rvc_ready, self._rvc_init_thread = None, False, None
        self._hosted_rests, self._troubled = 0.0, None

    def _hosted_trouble(self, trouble, say):
        self._hosted_rests = time.monotonic() + trouble.rest
        say(f"[yellow]{trouble}[/yellow]")
        if str(trouble) != self._troubled:
            self._troubled = str(trouble)
            if self.on_trouble is not None:
                try:
                    self.on_trouble(str(trouble))
                except Exception as e:
                    logger.debug("on_trouble failed: %s", e)

    def _whole(self, text, go_on):
        """All of `text` as one sound, or None: cut off, or nothing to say."""
        pieces = list(_spoken_pieces(self, text, go_on, self._say))
        return np.concatenate(pieces) if pieces and go_on() else None

    @property
    def converting(self):
        """Is the voice converter loaded and in use?"""
        return self._rvc_ready and self.rvc_converter is not None

    @property
    def output_rate(self):
        """The sample rate of everything she says aloud.

        An .onnx voice is made at 40 kHz and stays there. It was brought back
        down to Piper's 22050, which threw away everything above 11 kHz and left
        her sounding muffled (operator, by ear, 2026-12-19). Known from the
        settings, so it is the same before the converter has loaded.
        While ElevenLabs speaks it is theirs, for a line of ours in between as well.
        """
        if self.hosted or self.voice is None:
            return hosted_voice.RATE
        rvc = self._rvc_settings
        if rvc.get('enabled') and str(rvc.get('model_path') or '').lower().endswith('.onnx'):
            return RVC_ONNX_RATE
        return self.voice.config.sample_rate

    def _convert(self, audio, say):
        """Piper's sound in her own voice, at `output_rate`.

        A conversion that fails is said and the plain voice is used, so the words
        are still heard.
        """
        rate, out_rate = self.voice.config.sample_rate, self.output_rate
        if self.converting and len(audio):
            try:
                if getattr(self.rvc_converter, 'target_sr', None):
                    return self.rvc_converter.convert(audio, rate, output_rate=out_rate)
                return to_rate(self.rvc_converter.convert(audio, rate), rate, out_rate)
            except Exception as e:
                say(f"[yellow]RVC conversion failed: {e}[/yellow]")
        self._plain += self._converts
        return to_rate(audio, rate, out_rate)

    def set_rvc_ready_callback(self, callback):
        """Set a callback to be called when RVC is ready. Callback receives (success: bool, message: str)."""
        self._rvc_ready_callback = callback
        # If already ready, call immediately
        if self._rvc_ready:
            callback(self.rvc_converter is not None, "RVC already initialized")

    def _init_rvc_background(self):
        """Initialize RVC converter in background thread."""
        try:
            from rvc_inference import create_rvc_converter
            rvc_model = self._rvc_settings['model_path']
            # Resolve relative paths
            if not os.path.isabs(rvc_model):
                rvc_model = os.path.join(script_dir, rvc_model)

            # Determine if ONNX or PyTorch model
            is_onnx = rvc_model.lower().endswith('.onnx')

            rvc_start = time.time()

            if is_onnx:
                # ONNX model - use simpler params
                self.rvc_converter = create_rvc_converter(
                    model_path=rvc_model,
                    device=self._rvc_settings.get('device', 'cpu'),
                    pitch_shift=self._rvc_settings.get('pitch_shift', 0)
                )
            else:
                # PyTorch model - use full params
                self.rvc_converter = create_rvc_converter(
                    model_path=rvc_model,
                    index_path=self._rvc_settings.get('index_path'),
                    device=self._rvc_settings.get('device', 'cpu'),
                    pitch_method=self._rvc_settings.get('pitch_method', 'rmvpe'),
                    pitch_shift=self._rvc_settings.get('pitch_shift', 0),
                    index_rate=self._rvc_settings.get('index_rate', 0.5),
                    protect=self._rvc_settings.get('protect', 0.5)
                )


            # RVC is designed for real-time voice conversion - ready once loaded
            # Model stays "warm" (loaded) and becomes "hot" when TTS triggers
            self._say("[cyan]RVC model loaded and ready[/cyan]")


            load_time = time.time() - rvc_start
            self._rvc_ready = True
            self._say(f"[green]✔ RVC converter ready in {load_time:.2f} seconds.[/green]")

            # Notify via callback
            if self._rvc_ready_callback:
                self._rvc_ready_callback(True, f"RVC voice conversion ready ({load_time:.1f}s)")
        except Exception as e:
            self._rvc_ready = True  # Mark as "done" even on failure to prevent waiting forever
            self._say(f"[bold yellow]⚠ RVC initialization failed: {e}[/bold yellow]")
            self.rvc_converter = None

            # Notify via callback
            if self._rvc_ready_callback:
                self._rvc_ready_callback(False, f"RVC init failed: {e}")

    def reset_dynamics(self):
        self.dynamics_generator.reset()

    def stop(self):
        """Signals the current speech to stop.

        The device is held open between utterances now, so stopping has to
        discard what is already sitting in it. Letting it drain would play out
        the rest of the sentence she was told to abandon, and the next
        utterance would start queued behind it.
        """
        self._interrupted = True
        with self._stream_lock:
            if self._stream is not None:
                try:
                    self._stream.abort()
                except Exception as e:
                    logger.debug("Aborting the output stream: %s", e)

    @contextmanager
    def _speaking_stream(self, sample_rate, channels=1):
        """The one output stream, opened on demand and held while she talks.

        Yields None when the device cannot be opened, as the per-call opener
        this replaced did, so every caller keeps its own failure path.
        """
        st = self._acquire_stream(sample_rate, channels)
        try:
            yield None if st is None else _AtVolume(st, self)
        finally:
            self._release_stream()

    def _acquire_stream(self, sample_rate, channels):
        with self._stream_lock:
            if self._stream_idle_timer is not None:
                self._stream_idle_timer.cancel()
                self._stream_idle_timer = None

            # A different voice or sample rate cannot ride the open stream.
            if self._stream is not None and self._stream_spec != (sample_rate, channels):
                self._close_stream_locked()

            if self._stream is None:
                try:
                    stream = sd.OutputStream(samplerate=sample_rate, channels=channels, dtype='int16')
                    stream.start()
                    self._stream = stream
                    self._stream_spec = (sample_rate, channels)
                except Exception as e:
                    logger.error("%s", e)
                    self._stream = None
                    self._stream_spec = None
            elif not self._stream.active:
                # Aborted by stop(), or stopped because the device went away.
                try:
                    self._stream.start()
                except Exception as e:
                    logger.error("%s", e)
                    self._close_stream_locked()

            if self._stream is not None:
                self._stream_users += 1
            return self._stream

    def _release_stream(self):
        with self._stream_lock:
            self._stream_users = max(0, self._stream_users - 1)
            if self._stream_users or self._stream is None:
                return
            self._stream_idle_timer = threading.Timer(IDLE_STREAM_SECONDS, self._close_stream)
            self._stream_idle_timer.daemon = True
            self._stream_idle_timer.start()

    def _close_stream(self):
        with self._stream_lock:
            # Somebody started speaking between the timer firing and this
            # taking the lock.
            if self._stream_users:
                return
            self._close_stream_locked()

    def _close_stream_locked(self):
        self._stream_idle_timer = None
        stream, self._stream, self._stream_spec = self._stream, None, None
        if stream is None:
            return
        try:
            stream.stop()
            stream.close()
        except Exception as e:
            logger.debug("Closing the output stream: %s", e)


    def say_fast(self, text: str) -> None:
        """Fast-path TTS with RVC: she starts talking at once and does not stop.

        Making the sound and playing it are on separate threads: `st.write()`
        blocks until the device has taken the audio, so on one thread every join
        cost a full conversion in silence. How a sentence is cut up is
        _spoken_pieces, shared with SpeechQueue. The device is not opened per
        call; see IDLE_STREAM_SECONDS.
        """
        self._interrupted = False

        if not text.strip():
            return

        sample_rate = self.output_rate
        channels = 1

        self._say(f"[cyan]DEBUG: say_fast called for: '{text[:20]}...'[/cyan]")

        # The shared stream: already open if she spoke a moment ago, which is
        # the common case for a reply arriving as several fragments.
        stream_ctx = self._speaking_stream(sample_rate, channels)
        try:
            st = stream_ctx.__enter__()
        except Exception as e:
            self._say(f"[bold red]CRITICAL: Stream init Exception: {e}[/bold red]")
            return
        if st is None:
            self._say("[bold red]CRITICAL: Stream init FAILED (st is None)[/bold red]")
            stream_ctx.__exit__(None, None, None)
            return
        self._say("[green]DEBUG: Stream ready[/green]")

        # Unbounded on purpose: a bound would make the producer wait on the
        # speakers again, which is the gap this exists to close. Production is
        # slower than playback, so the queue holds a chunk or two.
        play_q = queue.Queue()

        def _drain():
            while True:
                piece = play_q.get()
                if piece is None:
                    return
                # Keep draining after an interrupt rather than returning, so
                # the producer never blocks on a reader that has gone away.
                if self._interrupted:
                    continue
                try:
                    if len(piece) > 0:
                        st.write(piece)
                except Exception as e:
                    self._say(f"[yellow]Playback failed: {e}[/yellow]")

        player = threading.Thread(target=_drain, daemon=True, name="say_fast-playback")
        player.start()

        try:
            for piece in _spoken_pieces(self, text, lambda: not self._interrupted, self._say):
                play_q.put(piece)

        finally:
            # The stream cannot be released until the last chunk is written.
            play_q.put(None)
            player.join()
            stream_ctx.__exit__(None, None, None)
            self._say("[cyan]DEBUG: Stream released[/cyan]")


    def _write_wav_to_buffer(self, audio_data, sample_rate, channels=1):
        buffer = io.BytesIO()
        with wave.open(buffer, 'wb') as wf:
            wf.setnchannels(channels)
            wf.setsampwidth(2) # 16-bit
            wf.setframerate(sample_rate)
            wf.writeframes(audio_data.tobytes())
        buffer.seek(0)
        return buffer.getvalue()

    def say(self, text, speak_override=None):
        self._interrupted = False
        speak_flag = True if speak_override is None else speak_override
        save_path_flag = None
        return_bytes_flag = False

        # If already interrupted before starting
        if self._interrupted: return None

        # Fast mode: bypass dynamics when RVC is ready and fast_mode is enabled
        # Only use fast path for simple speech (no special tags)
        use_fast = (
            (self.hosted or (self._rvc_settings.get('fast_mode', False)
                             and self.rvc_converter is not None
                             and self._rvc_ready))
            and speak_flag
            and not re.search(r'\[(save|bytes|speak|file)[=\]]', text, re.IGNORECASE)
        )
        if use_fast:
            self.say_fast(text)
            return None

        save_pattern = r"\[save=(?:'([^']*)'|\"([^\"]*)\"|([^\]\s]*))\]"
        file_pattern = r"\[file=(?:'([^']*)'|\"([^\"]*)\"|([^\]\s]*))\]"

        match = re.search(save_pattern, text, re.IGNORECASE)
        if match:
            save_path_flag = next((g for g in match.groups() if g is not None), None)
            if save_path_flag:
                text = text.replace(match.group(0), '', 1).strip()
        if re.search(r'\[bytes\]', text, re.IGNORECASE):
            return_bytes_flag, speak_flag = True, False
            text = re.sub(r'\[bytes\]', '', text, flags=re.IGNORECASE).strip()
        if re.search(r'\[speak=(false|off)\]', text, re.IGNORECASE):
            speak_flag = False
            text = re.sub(r'\[speak=(false|off)\]', '', text, flags=re.IGNORECASE).strip()

        def _replace_file_tag(match):
            filepath = next((g for g in match.groups() if g is not None), None)
            if filepath:
                try:
                    with open(filepath, 'r', encoding='utf-8') as f:
                        return f.read()
                except Exception as e:
                    self._say(f"[bold red]Error reading file {filepath}: {e}[/bold red]")
                    return ""
            return ""
        text = re.sub(file_pattern, _replace_file_tag, text, flags=re.IGNORECASE)

        if self.hosted:
            sound = self._whole(text, lambda: not self._interrupted)
            if sound is None:
                return None
            if speak_flag:
                with self._speaking_stream(self.output_rate) as st:
                    if st:
                        st.write(sound)
            return self._hand_over(sound, self.output_rate, save_path_flag, return_bytes_flag)
        text = expression.plain(text)

        processed_text = self.dynamics_generator.process(text)
        if not self.headless:
            self._say("\n---")
            self.console.print(Syntax(processed_text, "ssml", theme="monokai", line_numbers=False))

        tag_regex = r'(\[pause=\d+\]|\[scale=[\d.]+\]|\[pitch=[\d.-]+\]|\[noise_scale=[\d.]+\]|\[noise_w=[\d.]+\])'
        parts = [p for p in re.split(tag_regex, processed_text) if p]

        sample_rate, channels = self.voice.config.sample_rate, 1
        synth_config = _synth_config(self.settings)

        current_pitch_semitones = 0
        all_audio_data = []

        # When RVC is enabled, we need to collect all audio first, convert it, then play
        # So we disable streaming during synthesis and play after conversion
        rvc_enabled = self.rvc_converter is not None
        stream_during_synthesis = speak_flag and not rvc_enabled

        with (self._speaking_stream(sample_rate, channels) if stream_during_synthesis else nullcontext()) as st:
            progress_context = Progress(console=self.console) if not self.headless else nullcontext()
            with progress_context as progress:
                task = progress.add_task("[cyan]Synthesizing...", total=len(parts)) if not self.headless else None

                for part in parts:
                    if self._interrupted:
                        self._say("[yellow]Speech interrupted.[/yellow]")
                        break

                    if not self.headless: progress.advance(task)
                    if part.startswith('[pause='):
                        duration_ms = int(part.strip('[]').split('=')[1])
                        silence = np.zeros(int(sample_rate * (duration_ms / 1000.0)), dtype=np.int16)
                        if stream_during_synthesis and st: st.write(silence)
                        all_audio_data.append(silence)
                    elif part.startswith('[scale='):
                        scale_val = float(part.strip('[]').split('=')[1]); synth_config.length_scale = 1.0 / scale_val if scale_val != 0 else 1.0
                    elif part.startswith('[pitch='):
                        pitch_val = float(part.strip('[]').split('=')[1]); current_pitch_semitones = -1 * pitch_val
                    elif part.startswith('[noise_scale='):
                        synth_config.noise_scale = float(part.strip('[]').split('=')[1])
                    elif part.startswith('[noise_w='):
                        synth_config.noise_w = float(part.strip('[]').split('=')[1])
                    else:
                        if not part.strip(): continue
                        raw_chunks = [np.frombuffer(c.audio_int16_bytes, dtype=np.int16) for c in self.voice.synthesize(part, synth_config)]
                        if not raw_chunks: continue
                        audio_int16 = np.concatenate(raw_chunks)
                        final_part_audio = audio_int16

                        if current_pitch_semitones != 0:
                            speed = 2.0 ** (current_pitch_semitones / 12.0)
                            audio_float32 = (audio_int16 / 32768.0).astype(np.float32)
                            reader, writer = ArrayReader(audio_float32.reshape(channels, -1)), ArrayWriter(channels=channels)
                            wsola(channels=channels, speed=speed).run(reader, writer)
                            stretched_audio = writer.data
                            resampled_audio = resample(stretched_audio, len(audio_int16), axis=1)
                            final_part_audio = (resampled_audio.flatten() * 32768.0).astype(np.int16)

                        if stream_during_synthesis and st: st.write(final_part_audio)
                        all_audio_data.append(final_part_audio)

        self._say("---")
        final_audio = np.concatenate(all_audio_data) if all_audio_data else np.array([], dtype=np.int16)

        # Apply RVC voice conversion if enabled
        if self.rvc_converter is not None and len(final_audio) > 0 and not self._interrupted:
            self._say("[cyan]Applying RVC voice conversion...[/cyan]")
            final_audio, sample_rate = self._convert(final_audio, self._say), self.output_rate

        # Play audio after RVC conversion (if RVC was enabled and speak is on)
        if rvc_enabled and speak_flag and len(final_audio) > 0 and not self._interrupted:
            self._say("[cyan]Playing converted audio...[/cyan]")
            with self._speaking_stream(sample_rate, channels) as st:
                if st:
                    st.write(final_audio)

        return self._hand_over(final_audio, sample_rate, save_path_flag, return_bytes_flag)

    def _hand_over(self, audio, sample_rate, save_path, as_bytes, channels=1):
        """What a line asked for with [save=...] or [bytes]."""
        if save_path and not self._interrupted:
            with wave.open(save_path, 'wb') as wf:
                wf.setnchannels(channels); wf.setsampwidth(2); wf.setframerate(sample_rate)
                wf.writeframes(audio.tobytes())
            self._say(f"[bold green]Audio saved to {save_path}[/bold green]")
        if as_bytes and not self._interrupted:
            return self._write_wav_to_buffer(audio, sample_rate, channels)
        return None

# #############################################################################
# #################### NEW DAEMON AND CLI IMPLEMENTATION ####################
# #############################################################################

# --- DAEMON SETTINGS ---
ADDRESS = ('localhost', 6000)
AUTH_KEY = b'piper-tts-daemon-key'
PID_FILE = os.path.join(script_dir, "tts_daemon.pid")

def cleanup_pid_file():
    """Ensures the PID file is removed on exit."""
    if os.path.exists(PID_FILE):
        os.remove(PID_FILE)


def get_daemon_pid():
    """PID of the hot TTS daemon, or None if it is not running.

    Reads the PID file directly rather than pinging, so it is cheap enough to
    call on a hot path. May return a stale PID if the daemon died without
    running its atexit hook; callers should treat it as advisory.
    """
    try:
        with open(PID_FILE, "r", encoding="utf-8") as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return None


def audio_pids():
    """Every PID whose audio output belongs to StreamAudio.

    The daemon deliberately stays HOT between calls so synthesis is fast, which
    means it is a long-lived process that usually is NOT a child of whatever
    program is currently speaking -- it may well have been started by an
    earlier run entirely.

    Any host that ducks or mixes other applications' audio must exclude these,
    or it will turn down the very voice it is producing. Call this rather than
    assuming the daemon shares your PID or your process tree.

    Returns a set; empty when no daemon is running.
    """
    pids = set()
    pid = get_daemon_pid()
    if pid:
        pids.add(pid)
    return pids

def run_server():
    """The server process that holds the 'hot' Voice instance."""
    # Write PID to file and register cleanup
    with open(PID_FILE, 'w') as f:
        f.write(str(os.getpid()))
    atexit.register(cleanup_pid_file)

    # Initialize the voice model in headless mode
    print("Background TTS service starting...")
    tts_voice = Voice(settings_path="settings.json", headless=True)
    print("Background TTS service ready.")

    with Listener(ADDRESS, authkey=AUTH_KEY) as listener:
        while True:
            try:
                conn = listener.accept()
                with conn:
                    msg = conn.recv()
                    if msg == '--SHUTDOWN--':
                        conn.send('--ACK-SHUTDOWN--')
                        break # Exit the loop to shut down
                    elif msg == '--PING--':
                        conn.send('--PONG--')
                    else:
                        # Any other message is treated as text to speak
                        res = tts_voice.say(msg)
                        try:
                            if res is not None:
                                conn.send(res)
                            else:
                                conn.send(b'')
                        except Exception:
                            pass
            except Exception as e:
                print(f"Server error: {e}")

def is_server_running():
    """Checks if the server is running by pinging it."""
    if not os.path.exists(PID_FILE):
        return False
    try:
        with Client(ADDRESS, authkey=AUTH_KEY) as conn:
            conn.send('--PING--')
            # poll(1) waits for 1 second. It returns True if data is available.
            if conn.poll(1):
                return conn.recv() == '--PONG--'
            # If poll returns False, we timed out.
            return False
    except (FileNotFoundError, ConnectionRefusedError):
        # If connection fails, server is dead. Clean up stale PID file.
        cleanup_pid_file()
        return False

if __name__ == '__main__':
    # Mode 1: Run as the background daemon
    if len(sys.argv) > 1 and sys.argv[1] == '--daemon':
        run_server()
        sys.exit(0)

    console = Console()
    args = sys.argv[1:]

    # Mode 2: Act as a client to control or use the daemon
    if not args:
        console.print("[bold yellow]Usage:[/bold yellow]")
        console.print("  python main.py 'Text to speak'")
        console.print("  python main.py --status")
        console.print("  python main.py --clear")
        sys.exit(1)

    command = " ".join(args)

    if command == '--status':
        if is_server_running():
            console.print("[green]✔ TTS background service is running.[/green]")
        else:
            console.print("[yellow] TTS background service is not running.[/yellow]")
        sys.exit(0)

    if command == '--clear':
        if not is_server_running():
            console.print("[yellow]TTS background service was not running.[/yellow]")
            sys.exit(0)
        try:
            with Client(ADDRESS, authkey=AUTH_KEY) as conn:
                conn.send('--SHUTDOWN--')
                # Wait up to 5 seconds for an acknowledgement from the server
                if conn.poll(5):
                    conn.recv() # Read the acknowledgement to clear the buffer
                else:
                    console.print("[yellow]Warning: Did not receive shutdown confirmation.[/yellow]")

            console.print("[bold green]TTS background service stopped.[/bold green]")
        except Exception as e:
            console.print(f"[bold red]Error stopping service: {e}[/bold red]")
            console.print("[yellow]It may have already stopped. Forcing PID file cleanup.[/yellow]")
            cleanup_pid_file()
        sys.exit(0)

    # Default action: Speak an utterance
    if not is_server_running():
        console.print("[cyan]Starting TTS background service...[/cyan]")
        # Start the script itself as a detached background process
        # Using sys.executable ensures we use the same python interpreter
        subprocess.Popen(
            [sys.executable, __file__, '--daemon'],
            start_new_session=True # This detaches it from the current terminal
        )
        # Give it a moment to initialize the model
        time.sleep(5) # Adjust if model loading takes longer
        if not is_server_running():
            console.print("[bold red]Error: Failed to start the background service.[/bold red]")
            sys.exit(1)

    # Send the utterance to the server
    try:
        with Client(ADDRESS, authkey=AUTH_KEY) as conn:
            conn.send(command)
    except Exception as e:
        console.print(f"[bold red]Error communicating with TTS service: {e}[/bold red]")
