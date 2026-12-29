# StreamAudio

**A hot TTS daemon with a prosody engine.** Piper for synthesis, procedural
Perlin-noise dynamics for delivery, and optional RVC voice conversion — exposed
as a long-lived service so speech starts immediately instead of paying model
load cost on every utterance.

[![Licence: Apache-2.0](https://img.shields.io/badge/licence-Apache--2.0-blue.svg)](LICENSE)

> Created and maintained by **[D-Net Lab](https://lab.dnet.live)**
> *"With Accessibility Comes Understanding and Inspiration" · "From Mind To Matter"*
>
> *Pending its final release name. "StreamAudio" refers to this software under
> whatever it ends up called.*

---

## Licence and attribution

StreamAudio is free and open source under **[Apache-2.0](LICENSE)**. Use it,
modify it, build commercial products on it — no fee, no permission needed.

**What is asked in return is credit.** Apache-2.0 requires you to keep the
[`NOTICE`](NOTICE) file, retain copyright headers, and mark files you have
changed. The licence does **not** grant rights to the D-Net Lab name
(Apache-2.0 §6): you may say your product is *built on* StreamAudio, but you may
not claim you created it, present a fork as originally your own work, or use
D-Net Lab's name or marks as your own. See **[TRADEMARKS.md](TRADEMARKS.md)** —
it is short, and everything reasonable is permitted.

```
Powered by StreamAudio
Copyright (c) 2026 D-Net Lab — https://lab.dnet.live
Licensed under Apache-2.0
```

Open source runs on credit. Taking the name off takes the one thing the
arrangement was built to preserve.

## Voices are not included

StreamAudio ships no voice models. You supply your own `.onnx` Piper voice —
hundreds are published freely — and optionally an RVC model on top. This keeps
the repository tiny and leaves you unbound by anyone else's model licence. See
[VOICES.md](VOICES.md).

---

## Features

- **High-Quality TTS:** Powered by the fast and efficient Piper TTS engine.
- **Organic Procedural Dynamics:** Uses Perlin noise to generate smooth, continuous variations in pitch and speed, avoiding a robotic, monotonous delivery.
- **RVC Voice Conversion:** Transform the base voice into any custom voice using ONNX models (5x faster than PyTorch).
- **Highly Configurable:** All dynamic parameters (pitch range, speed variation, pause lengths, RVC settings) can be fine-tuned through a `settings.json` file.
- **SSML-like Tag Support:** Manually control speech dynamics using intuitive inline tags like `[pitch]`, `[scale]`, and `[pause]`.
- **Dual-Use Design:** Functions as both a standalone command-line tool and an importable Python module.
- **Multiple Output Options:**
  - Speak audio directly.
  - Save audio to a `.wav` file.
  - Return a complete in-memory `.wav` file as bytes for piping to other applications.
- **Rich CLI Experience:** Features a stylized interface with syntax highlighting and a live progress bar for synthesis.

## Requirements

- Python 3.9+
- The Python packages listed in `requirements.txt`.

## Installation

1.  **Clone the repository or download the `main.py` script.**

2.  **Install the required Python packages:**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Download a Piper TTS Model:** This script requires a model file (`.onnx`) and a config file (`.onnx.json`) from Piper. You can find a variety of high-quality voices here:
    [https://huggingface.co/rhasspy/piper-voices/tree/main](https://huggingface.co/rhasspy/piper-voices/tree/main)

4.  **Update the Model Path:** Open `stream_audio.py` or your `settings.json` and update the `model_path` and `config_path` to point to your downloaded Piper model files.

## Usage

### As a Standalone CLI

Simply run the script from your terminal with the text you want to speak.

```bash
python main.py "Hello, world!"
```

The script runs as a background service. You can use the following commands to manage it:
- `python main.py "Text to speak"`: Speaks the given text.
- `python main.py --status`: Checks if the service is running.
- `python main.py --clear`: Stops the background service.

### As a Python Module

Import the `Voice` class into your own Python scripts to add text-to-speech functionality.

```python
from main import Voice
import pyaudio
import wave
import io

# Initialize the voice. It can be headless to suppress console output.
# You can also point to a custom settings file.
my_voice = Voice(settings_path="custom_settings.json", headless=True)

# 1. Simple speech
my_voice.say("Hello from my application!")

# 2. Save to a file without speaking
my_voice.say('This will be saved. [save="output.wav"]', speak_override=False)

# 3. Get audio as a complete in-memory WAV file (bytes)
audio_bytes = my_voice.say("Generate audio bytes. [bytes]")

# Example of playing the returned bytes with PyAudio
if audio_bytes:
    audio_buffer = io.BytesIO(audio_bytes)
    with wave.open(audio_buffer, 'rb') as wf:
        p = pyaudio.PyAudio()
        stream = p.open(format=p.get_format_from_width(wf.getsampwidth()),
                        channels=wf.getnchannels(),
                        rate=wf.getframerate(),
                        output=True)
        
        data = wf.readframes(1024)
        while data:
            stream.write(data)
            data = wf.readframes(1024)
            
        stream.close()
        p.terminate()
```

## Configuration (`settings.json`)

To customize the voice's behavior, create a `settings.json` file in the same directory as the script. The script will automatically load it on startup. You only need to include the settings you wish to override.

**Example `settings.json` for a calm voice:**
```json
{
    "dynamics": {
        "noise_step": 0.4,
        "pitch_deviation": 0.2,
        "scale_deviation": 0.15
    }
}
```

### Whose voice: ours or ElevenLabs

Our own voice is the default. Somebody with an ElevenLabs key can switch to theirs, and
back, from one line to the next, with nothing loaded again:

```python
voice.use("elevenlabs")         # settings "engine"; the key is ELEVENLABS_API_KEY
voice.use("streamaudio")
```

`elevenlabs` in the settings holds `voice_id`, `model_id` (`eleven_v4`, or `eleven_v4_turbo`
to start sooner), `language_code` (none: told from the words), `stability` and
`similarity_boost`. The key is never kept in a settings file: set the variable, or
`voice.elevenlabs.key`.

- The sound is streamed in memory and played as it is made, through the same queue and the
  same output as ours. Nothing is written to disk, but for the repeated lines below.
- When a line cannot be made there, our voice says it if it is installed, and
  `voice.on_trouble(words)` is told once.
- What is said is sent to ElevenLabs, and uses the credits of that key. `voice.on_cost(characters,
  credits, usd, model)` is told of each line, `usd` at their list price (`usd_per_1k` in the settings
  changes it); `voice.refused()` may return a sentence to stop one being paid for; and
  `voice.elevenlabs.plan()` says how much of the plan is used.

### How a line is said

`[shy] you could just say hello` carries a way of speaking. ElevenLabs acts on it; our voice
leaves it out. It is never read aloud, and never shown: anything that displays the words uses
`expression.plain(text)`, and a clean-up before speech goes through
`expression.kept_through(text, clean)`. `expression.FOR_THE_MIND` tells a model it may do this.
Give a model its own earlier lines through `plain` too: it copies what it sees itself do.

### Key Dynamic Settings

- **`noise_step`**: Controls how quickly the procedural dynamics change. A lower value creates slower, more gradual shifts.
- **`pitch_range`**: The maximum possible pitch variation in semitones (e.g., `[-1.5, 1.5]`).
- **`pitch_deviation`**: The volatility of the pitch within its range (0.0 to 1.0). A lower value results in a calmer, more stable pitch.
- **`scale_range`**: The maximum possible speed variation (e.g., `[0.85, 1.25]`).
- **`scale_deviation`**: The volatility of the speed within its range (0.0 to 1.0). A lower value results in a more monotonous speed.

### Repeated lines

What a program says over and over ("One moment") is made once and played from its recording
after that, at once, whoever the voice is: ours or a hosted one, each has its own recordings.

```python
voice.stock_folder = "recordings"
voice.prepare(["One moment.", "Got it."])   # made now, while nothing is being said
voice.stock.add("Still going.")             # made the first time it is said
```

A recording older than `voice.stock_days` (5; 0 for never) is still played, and made again
afterwards. Whatever is not in `voice.stock` is never kept.

### RVC Voice Conversion Settings

Enable RVC to transform the base Piper voice into any custom voice. It takes over a gigabyte of memory, so it
is loaded only when ours is the voice in use. Add this to your `settings.json`:

```json
{
    "rvc": {
        "enabled": true,
        "model_path": "models/my_voice/voice.onnx",
        "pitch_shift": 0,
        "fast_mode": true
    }
}
```

**RVC Options:**

| Setting | Type | Default | Description |
|---------|------|---------|-------------|
| `enabled` | bool | `false` | Enable/disable RVC voice conversion |
| `model_path` | string | `null` | Path to `.onnx` RVC model file |
| `pitch_shift` | int | `0` | Pitch adjustment in semitones (-12 to +12) |
| `fast_mode` | bool | `true` | Skip dynamics processing for lower latency (recommended) |

**Requirements for RVC:**
- ONNX RVC model (`.onnx` file)
- Hubert embedder model (`vec-768-layer-12.onnx`) in the `models/` directory

### Piper Voice Settings

Control the base Piper TTS voice characteristics:

```json
{
    "stream_audio": {
        "piper": {
            "speed": 1.0,
            "noise_scale": 0.667,
            "noise_w": 0.8
        }
    }
}
```

| Setting | Default | Description |
|---------|---------|-------------|
| `speed` | `1.0` | Speech speed (>1 faster, <1 slower) |
| `noise_scale` | `0.667` | Voice volatility/expressiveness |
| `noise_w` | `0.8` | Phoneme length variation |

## Supported SSML-like Tags

You can insert these tags directly into the text to control the speech output.

| Tag                          | Description                                                                                             |
| ---------------------------- | ------------------------------------------------------------------------------------------------------- |
| `[pause=500]`                | Pauses for a specified number of milliseconds.                                                          |
| `[scale=0.8]`                | Sets the speech speed. **Note:** Lower values are **faster**, higher values are **slower**. `1.0` is normal. |
| `[pitch=-2.5]`               | Sets the pitch. **Note:** Lower values are **higher** pitched, higher values are **lower** pitched. `0` is normal. |
| `[dynamics=off]`             | Temporarily disables the procedural dynamics for the text that follows.                                 |
| `[dynamics=on]`              | Re-enables the procedural dynamics.                                                                     |
| `[file="path/to/file.txt"]`  | Reads the content from the specified text file and inserts it into the speech.                          |
| `[save="output.wav"]`        | Saves the final audio to a `.wav` file. Does not speak by default.                                      |
| `[bytes]`                    | Returns the final audio as a complete, in-memory `.wav` file (in bytes). Does not speak.                  |
| `[speak=off]`                | Disables audio playback for the current text (useful when saving or getting bytes).                     |
| `[noise_scale=0.8]`          | (Piper built-in) Controls the randomness in the synthesized audio. Piper's default is `0.667`.           |
| `[noise_w=0.9]`              | (Piper built-in) Varies the length of phonemes. Piper's default is `0.8`.                               |