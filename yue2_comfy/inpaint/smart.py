"""Local verification for a word substitution whose timing is in doubt.

The score can narrow the search to a sung phrase. Only the sound can place
the cut. Keep both edges of an agreeing reading together and never expand
a failed word edit to the neighbouring lines.
"""

from __future__ import annotations

import bisect
import hashlib
import math
from dataclasses import dataclass

from .. import underlay
from ..asr import align
from . import lines


@dataclass(frozen=True)
class Guide:
    """Line and word bounds in seconds on the current audio clock."""

    first: float
    stop: float
    onset: float
    release: float


def guide(state, number, part):
    """Use only paired lines with one note per syllable on a voice-aligned grid."""
    clock = state.clock
    if not state.sheet or not clock or not clock.by_voice:
        return None
    laid = underlay.lay(state.sheet, state.lyrics)
    row = next((r for r in laid["lines"] if r["line"] == number), None)
    if not laid["paired"] or not row or row["kind"] != underlay.FIT:
        return None
    notes = sorted(state.sheet["notes"]["Vocal"], key=lambda n: (n["start"], n["pitch"]))
    notes = notes[row["first"]:row["stop"]]
    parts = underlay.parts_of(row["text"])
    if not notes or len(parts) != len(notes):
        return None
    words = [""] * len(part.words)
    for piece, index, _ in parts:
        if index >= len(words):
            return None
        words[index] += piece
    if [align.normal(w) for w in words] != [align.normal(w) for w in part.words]:
        return None

    def second(tick):
        if not clock.lines:
            return clock.seconds(tick)
        bar = max(0, min(len(clock.starts) - 2, bisect.bisect_right(clock.starts, tick) - 1))
        fraction = (tick - clock.starts[bar]) / (clock.starts[bar + 1] - clock.starts[bar])
        return clock.at(bar) + fraction * (clock.at(bar + 1) - clock.at(bar))

    def end(note):
        return second(note["start"] + note["length"])

    changed = [note for note, (_, i, _) in zip(notes, parts) if part.left <= i < part.end]
    return Guide(second(notes[0]["start"]), end(notes[-1]),
                 second(changed[0]["start"]), end(changed[-1]))


def agrees(times, start, stop, score):
    """Allow a pickup, but never start the edit more than one tick into the first note."""
    return score is None or (-.64 <= times[start][1] - score.onset <= .20 + lines.EARLY
                             and abs(times[stop - 1][2] - score.release) <= .80)


def window(times, part, score, duration):
    """Keep local passes on this line. Do not feed a long instrumental gap to the aligner."""
    if len(times) != part.total:
        return None
    row = times[part.offset:part.offset + len(part.words)]
    if any(align.normal(w) != align.normal(expected) for (w, _, _), expected in zip(row, part.words)):
        return None
    if score:
        a, b = score.first, score.stop
        if not any(a - .8 <= edge <= b + .8 for _, lo, hi in row for edge in (lo, hi)):
            return None
    else:
        a, b = row[0][1], row[-1][2]
        if (not all(math.isfinite(x) and 0 <= x <= duration for x in (a, b))
                or any(hi < lo or hi - lo > 4 for _, lo, hi in row)
                or any(y[1] - x[2] > 1.5 for x, y in zip(row, row[1:]))):
            return None
    a, b = max(0.0, a), min(duration, b)
    return (a, b) if .4 <= b - a <= 15 else None


def before_next_line(cut, part, times):
    """A local pass over the last word cannot see the next line's first consonant."""
    limit = part.offset + part.end
    if not cut or part.end != len(part.words) or limit >= len(times):
        return cut
    _, following, end = times[limit]
    if (not math.isfinite(following) or not following < end
            or any(getattr(times, "lost", ())[limit:limit + 1])):
        return None
    stop = min(cut[1], following - lines.EARLY)
    return (cut[0], stop) if stop - cut[0] >= .40 else None


def consensus(readings):
    """Require two independent windows to agree on both cuts within three 80 ms ticks."""
    pairs = [(max(abs(a - c), abs(b - d)), i, j)
             for i, (a, b) in enumerate(readings) for j, (c, d) in enumerate(readings[:i])]
    if not pairs:
        return None
    distance, i, j = min(pairs)
    if distance > .24 + 1e-6:
        return None
    return tuple((a + b) / 2 for a, b in zip(readings[i], readings[j]))


def locate(audio, rate, origin, span, part, score, duration, measure):
    """Retime the old line with three margins. Every accepted cut refers to the whole song."""
    readings = []
    seen = set()
    for pad in (.08, .20, .32):
        low = max(0, round((span[0] - pad - origin) * rate))
        high = min(audio.shape[-1], round((span[1] + pad - origin) * rate))
        if high <= low or (low, high) in seen:
            continue
        seen.add((low, high))
        clip = audio[..., low:high].contiguous()
        key = ("word", rate, hashlib.sha256(clip.numpy().data).hexdigest())
        heard = measure(clip, rate, " ".join(part.words), key)
        times = align.shifted(heard, origin + low / rate)
        cut = lines.timed_part(part, times, local=True)
        if cut is None or not agrees(times, part.left, part.end, score):
            continue
        a, b, _ = cut
        if times[part.end - 1][2] > origin + high / rate + .08:
            continue
        if part.end == len(part.words):
            b = min(b, span[1] + .20, duration)
        if .40 <= b - a and b <= duration and a >= span[0] - .55:
            readings.append((a, b))
    return consensus(readings)
