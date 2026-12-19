"""Which words of a song belong to which line of its lyrics, and the stretch a line is sung in.

A change of words is sung over the stretch the words themselves are sung in,
and only the song's own sound can say where that is: the score has a note for
every syllable but no idea which line the singer was on, and the sections of
the grid are whole verses. The times come from the forced aligner
(``asr.aligner``), one pair a word, and this module is the arithmetic on them:
the words of each line, the seconds a line runs, and the stretch to hand an
edit.

The stand measured the shape of that stretch on 2026-09-19, three songs by
three seeds: a region opening at the new line's own first word let the model
resume inside the old line and the words ran late, while a region opening at
the last word of the line before -- which the model then sings again, as a
singer runs into a line -- came back with every word sung, 9 of 9.

The same stand picked the best of several takes of new words by hearing
them, and ``heard`` is how it counted: how many of the words asked for a
recogniser hears sung, in their order. A retake is heard the same way against
the words the song sang there, ``within``, and the letters those words are
written in tell the recogniser which language to hear, ``language_of``.

A song that went on keeps the times its old lines had and has only its new
lines timed, on the new part of its sound (``added_after``, ``went_on``).
Given the whole song, the aligner lost them: on the 27 takes with new words of
the extension stand and a user's song it heard 0.79 of their words in the
spans it gave the new lines, against 0.90 timed on the new part alone. A song
whose sections moved keeps every word's time, carried along with the piece of
sound it is sung in (``carried_along``) and past the bars before its seams
that were sung again (``stretched``): those sing the same words in the same
place, so nothing needs hearing again.

A song is heard a section at a time (``sections``), each section of the
lyrics on the stretch of sound its section of the score is sung in. Heard
whole, the aligner loses its place in a long song and spreads the words it
lost evenly over the gap. Measured on 2026-10-12 on the 28 songs of the
words-under-notes stand, 38 to 312 seconds long, two ways. By the score: of
323 lines with a note for every syllable, the first word of 219 came back
within half a second of where the line's phrase starts for one pass over the
song as mixed, of 258 for one pass over its separated voice, and of 304 for
the pack's own hearing by sections; on the 27 songs whose sections pair by
name, 251 of 300 for the song as mixed a section at a time and 281 for the
separated voice. With no score in it: Qwen3-ASR, told the language, heard
each line where the times put it, and of the songs' 2300 words it wrote 1731
for the one pass and 1915 for the sections. A duet of 312 seconds had 6 of
its 26 lines on their phrases heard whole and 25 a section at a time, a
line of its second verse 15 seconds early and its last four in one instant;
a song of 38 seconds was right either way.

Standard library and the word rule the aligner counts by, so this runs
wherever the edit list runs, with no model and no torch.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .. import phrasing, underlay
from ..asr import align
from ..asr.align import normal, words_of
from . import ops

EARLY = 0.08
"""How far before the first word a stretch opens: one step of the aligner's clock, 80 ms.

The times come back on that grid, so a word's start is already up to a step
late; opening a step earlier is opening on the word rather than inside it."""


def sung_lines(lyrics: str) -> list:
    """``[(line number, [words])]`` for every line of ``lyrics`` with words in it, in order.

    Line numbers count from 0 over the lyrics as they are written, tags and
    blank lines included, which is how an edit names the lines it rewrites.
    """
    found = []
    for number, line in enumerate(str(lyrics or "").splitlines()):
        if ops.tagged(line):
            continue
        words = words_of(line)
        if words:
            found.append((number, words))
    return found


def heard_text(lyrics: str) -> str:
    """The sung lines of ``lyrics``, one to a line, which is the text the aligner is given.

    The words are the cleaned ones, so the list that comes back lines up with
    ``sung_lines`` word for word however the lyrics were punctuated.
    """
    return chr(10).join(" ".join(words) for _number, words in sung_lines(lyrics))


SECTION_EARLY = 0.4
"""Seconds before a section's first sung note that the stretch it is heard in opens.

A singer comes in ahead of the score more often than behind it, and a stretch
that opens on seconds of playing has its first word put where it opens
(``track.sings_from``), so it opens a little early and no more. Measured on
2026-10-12 on the 27 songs of the words-under-notes stand whose sections pair,
300 lines counted as the module says: 281, 285, 288 and 281 right opening
0.25, 0.4, 0.46 and 0.5 seconds early, then 274 at 0.54, 271 at 0.6 and 268
at 0.75 and at a second. Where a stretch closes changed nothing, from the next
section's first note to half a second before it."""

SECTION_CLEAR = 0.1
"""Seconds before the next section's first sung note that a section's stretch closes."""

SECTION_LEAST = 1.0
"""The shortest stretch a section is heard in, in seconds."""


def sections(lyrics: str, laid, seconds: float):
    """``[(start, stop, text)]``: the seconds each sung section of ``lyrics`` is heard in, with its lines; None when that cannot be told.

    ``laid`` is the score's sections as ``grid.layout`` lays them on the song,
    and ``seconds`` how long the song is. A section of the lyrics is a tag
    with sung lines under it, the lines before the first tag being a verse,
    and it is paired with a section of the score as the words drawn under
    the notes are: by name (``underlay.by_name``), as an edit pairs them,
    and by size where the names do not line up (``underlay.by_size``). On
    the stand's 27 songs whose names pair, sizes gave the same pairs; on the
    one whose names do not, 224 seconds long, sizes put 21 of 23 lines
    right where one pass over the song as mixed put 16. Its stretch runs from
    ``SECTION_EARLY`` before that section's first sung note to
    ``SECTION_CLEAR`` before the first sung note of the next one paired, so
    the playing between two sung sections is heard with the one before it,
    and the last runs to the end of the song. ``text`` is the section's lines
    as ``heard_text`` writes them, so the texts joined are ``heard_text`` of
    the lyrics, word for word.

    None when the sections cannot be paired either way, or when one would
    open past the end of the sound: a song that stops short of its score is
    heard whole.
    """
    blocks = []
    current = None
    for line in str(lyrics or "").splitlines():
        stripped = line.strip()
        tag = phrasing.TAG.fullmatch(stripped) if stripped else None
        if tag:
            current = [phrasing.label_of(tag.group(1)), [], 0]
            blocks.append(current)
            continue
        words = words_of(line)
        if not words:
            continue
        if current is None:
            current = ["verse", [], 0]
            blocks.append(current)
        current[1].append(" ".join(words))
        current[2] += len(underlay.parts_of(line))
    blocks = [block for block in blocks if block[1]]
    if not blocks:
        return None
    named = [(" ".join(str(section["name"]).lower().split()), section["notes"]) for section in laid]
    labels = [label for label, _rows, _count in blocks]
    pairs = underlay.by_name(labels, named)
    if pairs is None:
        pairs = underlay.by_size(labels, [count for _label, _rows, count in blocks], named)
    if pairs is None:
        return None
    opens = [section["start"] if section["sung"] is None else section["sung"] for section in laid]
    found = []
    for index, ((_label, rows, _count), at) in enumerate(zip(blocks, pairs)):
        start = max(0.0, opens[at] - SECTION_EARLY)
        stop = float(seconds)
        if index + 1 < len(pairs):
            stop = min(stop, max(start + SECTION_LEAST, opens[pairs[index + 1]] - SECTION_CLEAR))
        if stop - start < SECTION_LEAST:
            return None
        found.append((start, stop, chr(10).join(rows)))
    return found


def placed(lyrics: str, times) -> list:
    """``[(line number, start, stop)]`` in seconds for every sung line, from the aligner's word times.

    ``times`` is what ``asr.aligner.align`` returns for ``heard_text``: one
    ``(word, start, stop)`` for each word, in order. A line's start is its
    first word's start and its stop its last word's end.
    """
    lines = sung_lines(lyrics)
    wanted = sum(len(words) for _number, words in lines)
    if len(times) != wanted:
        raise ValueError("The song was heard word by word, but {} times came back for {} words. "
                         "The words the times were measured on are not these.".format(
                             len(times), wanted))
    found = []
    at = 0
    for number, words in lines:
        first, last = times[at], times[at + len(words) - 1]
        found.append((number, float(first[1]), float(last[2])))
        at += len(words)
    return found


def region(lyrics: str, times, first: int, stop: int):
    """The seconds to sing when lines ``first`` to ``stop`` of ``lyrics`` are rewritten.

    It opens at the last word of the line before -- the model sings that word
    again and runs from it into the new line -- and closes at the first word of
    the line after, each a step early. A first line has nothing to run in from
    and opens on its own first word; a last line closes at the end of the song,
    which is ``None`` here: how long the song is belongs to the caller, and a
    stretch that reaches the end is one the model may finish itself.
    """
    lines = sung_lines(lyrics)
    numbers = [number for number, _words in lines]
    inside = [index for index, number in enumerate(numbers) if first <= number < stop]
    if not inside:
        raise ValueError("Nothing is sung in the lines chosen, so there are no words to change.")
    at, last = inside[0], inside[-1]
    spans = placed(lyrics, times)
    if at > 0:
        away = sum(len(words) for _number, words in lines[:at]) - 1
        opening = float(times[away][1])
    else:
        opening = spans[at][1]
    closing = None if last + 1 >= len(lines) else spans[last + 1][1]
    start = max(0.0, opening - EARLY)
    if closing is None:
        return start, None
    return start, max(start, closing - EARLY)


@dataclass(frozen=True)
class Substitution:
    """One line's old words, their offset in the song and the changed range within them."""

    words: list
    offset: int
    left: int
    end: int
    new: str
    total: int


def substitution(lyrics: str, first: int, stop: int, text: str):
    """Distinguish a substitution with missing times from an intentional whole-line edit."""
    if stop != first + 1 or len(text.strip().splitlines()) != 1:
        return None
    rows = sung_lines(lyrics)
    offset = 0
    for number, old in rows:
        if number == first:
            break
        offset += len(old)
    else:
        return None
    new = words_of(text)
    before, after = [normal(w) for w in old], [normal(w) for w in new]
    left = 0
    while left < min(len(old), len(new)) and before[left] == after[left]:
        left += 1
    end, other = len(old), len(new)
    while min(end, other) > left and before[end - 1] == after[other - 1]:
        end -= 1
        other -= 1
    if left == end or left == other or (left == 0 and end == len(old)):
        return None
    return Substitution(old, offset, left, end, " ".join(new[left:other]),
                        sum(len(words) for _, words in rows))


def replacement(lyrics: str, times, first: int, stop: int, text: str):
    """The timed substitution, or None when the words or their timing need another decision."""
    part = substitution(lyrics, first, stop, text)
    return timed_part(part, times) if part is not None else None


def timed_part(part, times, local=False):
    """Keep 200 ms of lead and at most 480 ms of release, clear of the next word.

    A long held vowel can be real. Verify it locally before trusting a single
    word over four seconds, a gap over 1.5 s or a phrase over 15 s. Never
    turn a repaired or collapsed timestamp into a confident word boundary.
    """
    if len(times) != (len(part.words) if local else part.total):
        return None
    offset = 0 if local else part.offset
    start, limit = offset + part.left, offset + part.end
    if any(getattr(times, "lost", ())[start:limit + 1]):
        return None
    changed = times[start:limit]
    previous = None
    for word, (heard, on, off) in zip(part.words[part.left:part.end], changed):
        if (normal(heard) != normal(word) or not math.isfinite(on) or not math.isfinite(off)
                or not 0 <= on < off or off - on > 4
                or (previous is not None and not 0 <= on - previous <= 1.5)):
            return None
        previous = off
    opening = max(0.0, changed[0][1] - 0.20)
    closing = changed[-1][2] + 0.48
    if start:
        prior = times[start - 1][2]
        if not math.isfinite(prior) or not 0 <= prior <= changed[0][1]:
            return None
    if limit < len(times):
        word, following, until = times[limit]
        if (not math.isfinite(following) or not math.isfinite(until)
                or not changed[-1][2] <= following < until
                or (part.end < len(part.words) and normal(word) != normal(part.words[part.end]))):
            return None
        closing = min(closing, following - EARLY)
    if not 0.40 <= closing - opening <= 15:
        return None
    return opening, closing, part.new


def carried(spans, first: int, stop: int, lyrics: str, count: int) -> list:
    """The spans of a song's lines before a change of words, numbered as the lines after it.

    ``spans`` is ``placed`` on the words as they were, and lines ``first`` to
    ``stop`` of those words became the ``count`` lines of new words that
    stand at ``first`` in ``lyrics``. A line before the change keeps its
    number and a line after it moves by however many lines the change added
    or took away. A new line was never sung in the song as it was, so it is
    given the place of the line it replaced: one for one when there are as
    many sung lines on each side, and the whole stretch the old ones ran
    otherwise.
    """
    shift = int(count) - (int(stop) - int(first))
    fresh = [number for number, _words in sung_lines(lyrics)
             if first <= number < first + int(count)]
    old = [span for span in spans if first <= span[0] < stop]
    found = []
    for number, start, end in spans:
        if number < first:
            found.append((number, start, end))
        elif number >= stop:
            found.append((number + shift, start, end))
    if old and len(old) == len(fresh):
        found.extend((number, span[1], span[2]) for number, span in zip(fresh, old))
    elif old:
        whole = (min(span[1] for span in old), max(span[2] for span in old))
        found.extend((number, whole[0], whole[1]) for number in fresh)
    return sorted(found)


def added_after(before: str, after: str):
    """The lines ``after`` sings past the end of ``before``, or None when it does not begin with them.

    Both are texts as ``heard_text`` writes them. A song that goes on sings
    its old lines and then its new ones, and only the new ones are timed on
    the new part of its sound; "" when it went on with no new words.
    """
    if after == before:
        return ""
    if not before:
        return after
    if after.startswith(before + chr(10)):
        return after[len(before) + 1:]
    return None


def went_on(times, added, since: float) -> list:
    """The word times of a song that went on: the old ones, then ``added`` timed from ``since`` on.

    ``added`` is the aligner's answer for the new lines alone, heard on the
    sound from ``since`` seconds, so each of its times moves by that much.
    """
    return align.joined([align.shifted(times), align.shifted(added, since)])


def carried_along(times, before: str, pieces, text: str):
    """The word times of a song whose old seconds ``pieces`` were laid one after another, or None.

    ``times`` are the old song's, one for each word of ``before`` -- its
    words as ``heard_text`` writes them -- and ``pieces`` are ``(start,
    stop)`` seconds of it in their new order. A line goes whole with the
    piece its middle word starts in, its words kept inside that piece: the
    aligner can put a line's first word seconds early, on the playing before
    it, and a last word held past a cut is still that line's. The lines are
    then read in the order they now start, and their words must be
    ``text``'s, word for word: otherwise the words did not move with their
    sound -- lyrics that could not be paired with the score stay where they
    were -- and None says so.
    """
    rows = [line.split() for line in str(before or "").splitlines() if line.split()]
    if sum(len(row) for row in rows) != len(times):
        return None
    placed = []
    at = 0
    for row in rows:
        chunk = [(word, float(begin), float(end)) for word, begin, end in times[at:at + len(row)]]
        at += len(row)
        middle = sorted(begin for _word, begin, _end in chunk)[len(chunk) // 2]
        opening = 0.0
        for low, high in pieces:
            if low <= middle < high:
                moved = [(word, opening + min(max(begin, low), high) - low,
                          opening + min(max(end, low), high) - low) for word, begin, end in chunk]
                moved = align.Times(moved)
                moved.lost = getattr(times, "lost", ())[at - len(row):at]
                placed.append((opening + middle - low, moved))
                break
            opening += high - low
        else:
            return None
    placed.sort(key=lambda line: line[0])
    found = align.joined(moved for _middle, moved in placed)
    wanted = [normal(word) for line in str(text or "").splitlines() for word in line.split()]
    if [normal(word) for word, _start, _stop in found] != wanted:
        return None
    return found


def stretched(times, sung):
    """Word times moved over the ``(start, stop, length)`` seconds of a song that were sung again, in order.

    A move sings the last bar before each of its seams again, and that bar
    comes out a few frames longer or shorter: a word after it moves by the
    difference, and one inside it is spread through the new bar in
    proportion, as ``grid.after_retake`` spreads the bar lines -- the same
    words, sung in the same place, give or take a frame.
    """
    def moved(second):
        for start, stop, length in sung:
            if second >= stop:
                second += length - (stop - start)
            elif second > start and stop > start:
                second = start + (second - start) * length / (stop - start)
        return second

    if not sung:
        return times
    found = align.Times((word, moved(float(begin)), moved(float(end))) for word, begin, end in times)
    found.lost = getattr(times, "lost", ())
    return found


def within(times, start: float, stop: float) -> str:
    """The words sung between ``start`` and ``stop`` seconds, by the aligner's ``times``: what a retake there sings again.

    A word belongs to the stretch its middle lies in. A retake opens at a
    pickup and closes at the next, so a word cut across either end is the
    rare one, and the middle gives it to the side that sings most of it.
    """
    return " ".join(str(word) for word, begun, ended in times
                    if start <= (float(begun) + float(ended)) / 2.0 < stop)


def _plain(text: str) -> list:
    return [word for word in (normal(word) for word in words_of(text)) if word]


def heard(expected: str, said: str) -> tuple:
    """``(found, wanted)``: how many of the ``wanted`` words of ``expected`` are in ``said``, in order.

    ``said`` is what a recogniser heard sung and ``expected`` what the singing
    was asked for. A word counts when it is heard where the order of the
    words allows it -- the longest run of them in order, with anything
    between -- which is how the stand scored takes of new words on
    2026-09-19: a word heard besides them, like the last word of the line
    before that a change of words sings again, costs nothing, and a word
    heard out of its place is not one sung. Words are compared as
    ``asr.align.normal`` leaves them, so case, "yo" and punctuation do not
    count.
    """
    wanted = _plain(expected)
    got = _plain(said)
    row = [0] * (len(got) + 1)
    for word in wanted:
        before = 0
        for index, other in enumerate(got, 1):
            kept = row[index]
            row[index] = before + 1 if word == other else max(row[index], row[index - 1])
            before = kept
    return row[-1], len(wanted)


SCRIPTS = (
    ("Russian", ((0x0400, 0x052F),)),
    ("Greek", ((0x0370, 0x03FF),)),
    ("Korean", ((0x1100, 0x11FF), (0x3130, 0x318F), (0xAC00, 0xD7AF))),
    ("Japanese", ((0x3040, 0x30FF),)),
    ("Chinese", ((0x4E00, 0x9FFF),)),
    ("Thai", ((0x0E00, 0x0E7F),)),
    ("Hindi", ((0x0900, 0x097F),)),
)
"""The letters that name one language among those Qwen3-ASR hears, by where they sit in Unicode.

Latin letters are left out, since a dozen of its languages share them, and so
is the Arabic script, which Persian writes too. Cyrillic names Russian, the
Cyrillic language it hears best; Han characters with kana among them are
Japanese, and without, Chinese."""


def language_of(text: str) -> str:
    """The language to tell Qwen3-ASR it hears when the singing is meant to be ``text``; "" to let it name one.

    Measured on 2026-09-23 on the Russian ballad of the inpainting stand: on
    a few seconds of singing, the model left to name the language named
    English on seven clips of seven, then wrote four of them as an English
    translation -- "Snow falls on an empty perron" for "Sneg lozhitsya na
    pustoy perron" -- which heard none of the words asked for, while told
    Russian it wrote all seven in Russian. The words asked for are known,
    so the letters they are written in say the language; the most letters
    of one script decide, and Latin letters decide nothing.
    """
    counts = {}
    latin = 0
    for char in str(text or ""):
        if not char.isalpha():
            continue
        point = ord(char)
        if point < 0x0250:
            latin += 1
            continue
        for name, ranges in SCRIPTS:
            if any(low <= point <= high for low, high in ranges):
                counts[name] = counts.get(name, 0) + 1
                break
    if counts.get("Japanese"):
        counts["Japanese"] += counts.pop("Chinese", 0)
    if not counts:
        return ""
    name, most = max(counts.items(), key=lambda item: item[1])
    return name if most > latin else ""
