# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 D-Net Lab <https://lab.dnet.live>
#
# Part of StreamAudio, created and maintained by D-Net Lab.
# Attribution is required on redistribution; the D-Net Lab name is not
# licensed by Apache-2.0 (see TRADEMARKS.md).
"""The recordings of what a program says over and over ("Got it", "One moment").

Whoever the voice is, ours or a hosted one, such a line is made once and played from its
recording after that: it is heard at once, and a paid voice is paid once. A recording older
than REFRESH_DAYS is still played, and made again afterwards, so it never sounds quite the
same for long. Nothing else that is said is ever kept (main.py `Voice.stock`).

A file is raw 16-bit sound, named for the words and for everything that makes the voice what
it is, so another voice is another recording. When it was made is its modified time; when it
was last played, its access time.
"""
import hashlib
import json
import logging
import os
import threading
import time
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

KEPT_AT_MOST = 200              # the one longest unplayed goes first
REFRESH_DAYS = 5.0


def path(folder, same):
    """Where the recording of `same` is: a list of the words and all that shapes their sound."""
    name = hashlib.sha256(json.dumps(same).encode("utf-8")).hexdigest()[:32]
    return Path(folder) / (name + ".pcm")


def played(at):
    """The recording there, or None. Noted as played now."""
    try:
        sound = at.read_bytes()
        if sound:
            os.utime(at, (time.time(), at.stat().st_mtime))
    except OSError:
        return None
    return np.frombuffer(sound, dtype="<i2").astype(np.int16) if sound else None


def old(at, days=REFRESH_DAYS):
    try:
        return days > 0 and time.time() - at.stat().st_mtime > days * 86400
    except OSError:
        return False


def keep(at, sound):
    try:
        at.parent.mkdir(parents=True, exist_ok=True)
        part = at.with_suffix(".%d.part" % threading.get_ident())
        part.write_bytes(np.asarray(sound, dtype="<i2").tobytes())
        os.replace(part, at)
        for gone in sorted(at.parent.glob("*.pcm"), key=lambda p: p.stat().st_atime)[:-KEPT_AT_MOST]:
            gone.unlink()
    except OSError as e:                        # it was heard; it is made again next time
        logger.warning("A repeated line could not be kept, so it is made again next time: %s", e)
