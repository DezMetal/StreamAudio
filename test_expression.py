# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 D-Net Lab <https://lab.dnet.live>
"""A direction is never shown or read out, and nothing else is taken for one.

    python3 test_expression.py

DSS/chat.js answers the same CASES (Aether's tests/test_expression.py)."""
import unittest

import expression

#: (as written, as shown)
CASES = [
    ("[tsundere] w-why are you looking at me like that?!\n[shy] you could just say hello y'know..",
     "w-why are you looking at me like that?!\nyou could just say hello y'know.."),
    ("Hello. [whispers] Come here.", "Hello. Come here."),
    ("[excited][laughs softly] We did it!", "We did it!"),
    ("[sad] [quietly] It is over.", "It is over."),
    ("Well, [sighs] fine.", "Well, fine."),
    ("Fine [Laughs]", "Fine"),
    ("Oh [laughs], really?", "Oh, really?"),
    ("[happy, breathless] You came!", "You came!"),
    ("[ささやき] こんにちは。[嬉しい]元気？", "こんにちは。元気？"),
    ("[sighs]", ""),
    # Not directions: every character stays.
    ("See [the docs](https://dnet.live) or [1].", "See [the docs](https://dnet.live) or [1]."),
    ("[words][1] and [words][ref-2]", "[words][1] and [words][ref-2]"),
    ("[x] done\n[ ] not done", "[x] done\n[ ] not done"),
    ("items[index] and row[sad]", "items[index] and row[sad]"),
    ("Dear [name], use [optional] flags", "Dear [name], use [optional] flags"),
    ("[optional] The path", "[optional] The path"),
    ("[note]: remember", "[note]: remember"),
    ("[AETHER] A note", "[AETHER] A note"),
    ("[Action Results] done", "[Action Results] done"),
    ("[filesystem.read] {\"path\": 1}", "[filesystem.read] {\"path\": 1}"),
    ("[pause=80] wait", "[pause=80] wait"),
    ("Write `[whispers] hi` to test", "Write `[whispers] hi` to test"),
    ("```\n[laughs]\n```", "```\n[laughs]\n```"),
    ("  two  spaces\n\n  kept ", "  two  spaces\n\n  kept "),
    ("", ""),
]


class Expression(unittest.TestCase):
    def test_what_is_shown(self):
        for written, shown in CASES:
            with self.subTest(written):
                self.assertEqual(expression.plain(written), shown)

    def test_the_directions_are_read(self):
        self.assertEqual(expression.directions("[shy] hi. [laughs softly] ok"), ["shy", "laughs softly"])

    def test_a_clean_up_that_eats_brackets_leaves_them(self):
        import re

        def clean(text):        # Aether's: a line that opens with a label goes, the marks go
            text = re.sub(r"^\[#?[a-z0-9_.]+\s*\].*$", "", text, flags=re.I | re.M)
            return re.sub(r"\s+", " ", re.sub(r"[*#_\[\]()]", " ", text)).strip()
        said = "[tsundere] w-why **are** you\n[shy] hello [2]"
        self.assertEqual(expression.kept_through(said, clean), "[tsundere] w-why are you [shy] hello 2")
        self.assertEqual(expression.kept_through("[result] it failed: x", lambda t: ""), "")


if __name__ == "__main__":
    unittest.main()
