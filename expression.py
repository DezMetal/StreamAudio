# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 D-Net Lab <https://lab.dnet.live>
#
# Part of StreamAudio, created and maintained by D-Net Lab.
# Attribution is required on redistribution; the D-Net Lab name is not
# licensed by Apache-2.0 (see TRADEMARKS.md).
"""How a line is said, written into the line: "[shy] you could just say hello".

A mind may put a short direction in square brackets where the delivery changes.
ElevenLabs acts on it. A voice that cannot leaves it out, and so does anything that
shows the words: it is never read aloud and never seen. Nothing here needs a voice,
so a chat window can use it alone. `DSS/chat.js` keeps the same rule for web pages;
Aether's tests/test_expression.py holds the two together.

Square brackets mean other things too, so a direction is told by its place. It opens
a sentence or a line, or follows another direction; anywhere else it counts only when
its first word is a common one for delivery. "[1]", "[x]", "[a link](url)", "[label]: value",
"items[index]", "[AETHER]", "[pause=80]" and anything in `code` are left as written.
"""
import re

#: For a mind's standing prompt. The same whichever voice is on, so changing the voice
#: does not change the prompt. It holds no sample line: with "[teasing] You came back.
#: [whispers] I noticed." in it, a mind opened every reply with [teasing] and ended on a
#: whisper (2026-12-29). For the same reason a host gives a mind its own past lines back
#: through `plain`: what it sees itself do, it does again.
FOR_THE_MIND = (
    "--- How it is said ---\n"
    "My voice takes direction from me. A word or three in square brackets, in English, put right "
    "before some words, is how those words are said: any feeling, manner or sound I can name. It is "
    "heard, never read out and never seen. Whether to, and which, is mine each time. Most of what I "
    "say needs none, because the words already carry it; one is worth it when how I say a thing "
    "would tell them something the words do not. It comes from this moment, not from habit: no usual "
    "one, no usual place for it, no flourish to finish on. My earlier lines are shown to me without "
    "theirs. They go only in what I say, never in a file, a call or a message I write.")

_BRACKETS = re.compile(r"\[([^\[\]\n=:`]{2,60})\](?![(:]|\s*\{)")
_CODE = re.compile(r"```.*?(?:```|\Z)|`[^`\n]*`", re.S)
_WORDS = re.compile(r"[^\W\d_][^\W\d_'’\-]*(?:,? [^\W\d_][^\W\d_'’\-]*){0,5}")

#: A placeholder or a label, not a way of speaking.
_NOT = frozenset("""optional required name date time todo sic redacted link image file video audio
note notes warning error info user assistant system tool bytes your insert example placeholder
unknown none null true false draft edited deleted removed update updated new old done
company address email phone title url path id number amount""".split())

_DELIVERY = re.compile(r"""(?:laugh|giggl|chuckl|snicker|sigh|whisper|gasp|gulp|swallow|cry|cries|sob|sniff
|snort|exhal|inhal|breath|pause|clear|cough|yawn|hum|sing|shout|yell|scream|mutter|mumbl|murmur|groan
|growl|smil|smirk|grin|tsk|tut|pout|soft|quiet|loud|slow|quick|fast|gentl|nervous|excit|shy|sarcas|happ
|sad|angr|annoy|curious|playful|teas|tsundere|embarrass|fluster|deadpan|warm|calm|serious|cheer|surpris
|tired|sleep|proud|dramatic|hesita|stammer|stutter|in\s)""", re.X | re.I)


def _found(text):
    """The directions in `text`, as (start, end) of each."""
    code = [m.span() for m in _CODE.finditer(text)]
    last = None
    for m in _BRACKETS.finditer(text):
        said = m.group(1).strip()
        first = said.split(" ")[0].strip(",").lower()
        known = _DELIVERY.match(said)
        if (not _WORDS.fullmatch(said) or first in _NOT or (said.isupper() and said.isascii())
                or (said[0].isupper() and not known)            # "[Action Results]": a heading
                or any(a <= m.start() < b for a, b in code)):
            continue
        if text[m.end():m.end() + 1] == "[" and not known:      # "[words][ref]" is a link
            after = _BRACKETS.match(text, m.end())
            if not after or not _WORDS.fullmatch(after.group(1).strip()):
                continue
        before = text[:m.start()]
        near = before.rstrip(" \t")
        opens = (not near or near[-1] in "\n.!?…~。！？♪\"”*—" or last == len(near))
        touching = bool(before) and before[-1].isalnum() and before[-1].isascii()
        if not touching and (opens or known):
            last = m.end()
            yield m.span()


def directions(text):
    """The ways of speaking written into `text`, in order, without the brackets."""
    text = str(text or "")
    return [text[a + 1:b - 1].strip() for a, b in _found(text)]


def plain(text):
    """`text` as it is shown, or read by a voice that takes no direction."""
    text = str(text or "")
    out, at = [], 0
    for a, b in _found(text):
        kept = text[at:a]
        gone = "".join(out) + kept
        # One space goes with it, so none is left doubled or at the front of a line.
        if text[b:b + 1] == " " and (not gone or gone[-1] in " \t\n"):
            b += 1
        elif kept.endswith(" ") and text[b:b + 1] in tuple(",.!?;:…"):
            kept = kept[:-1]
        out.append(kept)
        at = b
    if not at:
        return text
    return "".join(out + [text[at:]]).rstrip(" ")


def kept_through(text, clean):
    """`clean(text)` with the directions back where they were.

    A host's clean-up takes brackets for markup: it drops a line that opens with one,
    or strips the marks and leaves the word to be read out."""
    text = str(text or "")
    held, out, at = [], [], 0
    for a, b in _found(text):
        out += [text[at:a], " \ue000%s\ue001 " % chr(0xE100 + len(held))]
        held.append(text[a:b])
        at = b
    if not held:
        return clean(text)
    done = clean("".join(out + [text[at:]]))
    done = re.sub("\ue000(.)\ue001", lambda m: held[ord(m.group(1)) - 0xE100], done)
    return re.sub(r" {2,}", " ", done).strip()
