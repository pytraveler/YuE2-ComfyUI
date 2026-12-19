"""Changing the words of a song: the rewrite, the line the aligner places, and the edit that sings it.

Nothing here needs a model. The forced aligner's answer is a list of times,
so the arithmetic on it is checked with times written by hand, and the parts
of the aligner that are not the model -- the config it is built from and the
rule that sorts its answer -- are checked on their own.
"""

import json

import pytest

from yue2_comfy.inpaint import lines, ops, track

LF = chr(10)

SONG = LF.join([
    "[verse]",
    "the road is long",
    "the night is cold",
    "",
    "[chorus]",
    "we rise up tonight",
    "we rise up again",
])


def test_a_line_is_rewritten_and_everything_else_is_the_text_it_was():
    """Only the lines chosen change, to the character: a song is mostly what it already says."""
    made = ops.change_words(SONG, 2, 3, "the night is gold")
    assert made.text == SONG.replace("the night is cold", "the night is gold")
    assert made.before == ("the night is cold",)
    assert made.after == ("the night is gold",)
    assert made.tag == "verse"
    assert made.syllables == (4, 4)


def test_two_lines_can_become_one_and_one_can_become_two():
    """The number of lines is the person's business; the tune under them does not move."""
    together = ops.change_words(SONG, 5, 7, "we rise up tonight and again")
    assert together.text.splitlines()[5:] == ["we rise up tonight and again"]
    apart = ops.change_words(SONG, 1, 2, "the road is long" + LF + "and so is the night")
    assert apart.text.splitlines()[1:3] == ["the road is long", "and so is the night"]
    assert apart.after == ("the road is long", "and so is the night")


def test_the_lines_that_stay_keep_the_line_endings_they_had():
    """A song written by a browser has CRLF in it, and a rewrite is not a reason to convert a file."""
    windows = SONG.replace(LF, chr(13) + LF)
    made = ops.change_words(windows, 2, 3, "the night is gold")
    assert made.text.count(chr(13) + LF) == windows.count(chr(13) + LF)
    assert "the night is gold" + chr(13) + LF in made.text


def test_a_rewrite_that_reaches_the_last_line_adds_no_line_ending_of_its_own():
    made = ops.change_words(SONG, 6, 7, "we rise up once more")
    assert made.text.endswith("we rise up once more")


@pytest.mark.parametrize("first,stop,said,why", [
    (0, 1, "anything", "section tag"),
    (3, 4, "anything", "Nothing is sung"),
    (2, 3, "", "say nothing"),
    (2, 3, "   ", "say nothing"),
    (2, 3, "[chorus]", "name a section"),
    (2, 99, "anything", "not lines of these words"),
    (2, 2, "anything", "not lines of these words"),
])
def test_what_a_rewrite_will_not_do(first, stop, said, why):
    """Each refusal says which it is, because a person reads it in a window and has to act on it."""
    with pytest.raises(ValueError) as raised:
        ops.change_words(SONG, first, stop, said)
    assert why in str(raised.value)


def test_the_words_of_a_song_are_counted_the_way_the_aligner_counts_them():
    """The times come back one pair a word, so both sides have to agree on what a word is."""
    assert lines.sung_lines(SONG) == [
        (1, ["the", "road", "is", "long"]),
        (2, ["the", "night", "is", "cold"]),
        (5, ["we", "rise", "up", "tonight"]),
        (6, ["we", "rise", "up", "again"]),
    ]
    assert lines.heard_text(SONG).splitlines() == [
        "the road is long", "the night is cold", "we rise up tonight", "we rise up again"]
    assert lines.sung_lines("[verse]" + LF + "Don't, said he -- twice!") == [
        (1, ["Don't", "said", "he", "twice"])]


def made_times(text, step=0.5, length=0.4):
    """A time for every word of ``text``, half a second apart, as the aligner would answer."""
    at = 0.0
    found = []
    for _number, words in lines.sung_lines(text):
        for word in words:
            found.append((word, at, at + length))
            at += step
    return found


def test_a_line_is_sung_from_the_last_word_of_the_line_before_it():
    """The stand measured it: opening on the line's own first word left the model singing late."""
    times = made_times(SONG)
    start, stop = lines.region(SONG, times, 2, 3)
    assert start == pytest.approx(1.5 - lines.EARLY)
    assert stop == pytest.approx(4.0 - lines.EARLY)


def test_the_first_line_has_nothing_to_run_in_from_and_the_last_runs_to_the_end():
    times = made_times(SONG)
    assert lines.region(SONG, times, 1, 2)[0] == pytest.approx(0.0)
    assert lines.region(SONG, times, 6, 7)[1] is None


def test_times_measured_on_other_words_are_refused_rather_than_read_wrong():
    """One pair a word, in order: a list of another length is another song's list."""
    with pytest.raises(ValueError) as raised:
        lines.placed(SONG, made_times(SONG)[:-1])
    assert "not these" in str(raised.value)


def test_a_words_edit_is_read_written_and_named_by_what_it_sings():
    """The list holds the lines and the words; the name a take is kept under holds them too."""
    written = json.dumps([{"op": "words", "lines": [2, 3], "text": "the night is gold"}])
    edit = track.read(written, 2)[0]
    assert (edit.op, edit.lines, edit.text) == ("words", (2, 3), "the night is gold")
    assert edit.takes == 2 and edit.bars is None and edit.seconds is None
    assert track.needs_times(edit) is True
    assert json.loads(track.written((edit,)))[0]["text"] == "the night is gold"
    other = track.read(json.dumps([{"op": "words", "lines": [2, 3], "text": "the night is old"}]),
                       2)[0]
    assert track.name("song", [], edit) != track.name("song", [], other), (
        "two rewrites of one line would share their takes")


def test_a_words_edit_that_names_bars_needs_no_hearing():
    """Selecting the stretch is the cheap path: the bars say where, and nothing is measured."""
    edit = track.read(json.dumps([{"op": "words", "bars": [4, 8], "lines": [2, 3],
                                   "text": "the night is gold"}]), 1)[0]
    assert edit.bars == (4, 8)
    assert track.needs_times(edit) is False


def test_the_song_after_a_words_edit_says_the_new_words():
    state = track.State(lyrics=SONG, score="", sheet=None, clock=None, frames=500)
    edit = track.read(json.dumps([{"op": "words", "lines": [2, 3],
                                   "text": "the night is gold"}]), 1)[0]
    step = track.plan(state, edit, span=(120, 190))
    assert step.kind == "words"
    assert (step.start, step.stop) == (120, 190)
    assert "the night is gold" in step.lyrics and "the night is cold" not in step.lyrics
    after = track.after(state, step, 74)
    assert after.lyrics == step.lyrics
    assert after.frames == 500 - 70 + 74


def test_a_line_that_will_not_fit_its_tune_is_said_so_rather_than_refused():
    state = track.State(lyrics=SONG, score="", sheet=None, clock=None, frames=500)
    edit = track.read(json.dumps([{"op": "words", "lines": [2, 3],
                                   "text": "the night is cold and long and dark and very old"}]),
                      1)[0]
    notices = track.plan(state, edit, span=(120, 190)).notices
    assert notices and notices[0][0] == "notice" and "syllables" in notices[0][1]
    same = track.read(json.dumps([{"op": "words", "lines": [2, 3], "text": "the night is gold"}]),
                      1)[0]
    assert track.plan(state, same, span=(120, 190)).notices == ()


def test_an_edit_with_no_bars_and_no_span_says_what_is_missing():
    state = track.State(lyrics=SONG, score="", sheet=None, clock=None, frames=500)
    edit = track.read(json.dumps([{"op": "words", "lines": [2, 3], "text": "gold"}]), 1)[0]
    with pytest.raises(ValueError) as raised:
        track.plan(state, edit)
    assert track.NO_TIMES == str(raised.value)


def test_the_sound_the_edits_have_made_has_a_name_of_its_own():
    """Word times are measured on a sound, so they are kept under what the edits before made."""
    edit = track.read(json.dumps([{"op": "retake", "bars": [4, 8], "seed": 3}]), 1)[0]
    assert track.sound_name("song", []) == track.sound_name("song", [])
    assert track.sound_name("song", []) != track.sound_name("other", [])
    assert track.sound_name("song", []) != track.sound_name("song", [(edit, 3)])
    assert track.sound_name("song", [(edit, 3)]) != track.sound_name("song", [(edit, 4)])


def test_the_aligner_sorts_an_answer_that_came_back_out_of_order():
    """Qwen's own rule: keep the longest rising run, fill a short gap from the nearer side."""
    pytest.importorskip("torch")
    from yue2_comfy.asr import aligner

    assert aligner.repair([]) == []
    assert aligner.repair([80, 160, 240]) == [80, 160, 240]
    assert aligner.repair([80, 4000, 160, 240]) == [80, 80, 160, 240]
    assert aligner.repair([80, 160, 0, 400]) == [80, 160, 160, 400]
    assert aligner.repair([80, 160, 240, 320, 0, 0, 0, 800, 880, 960, 1040]) == [
        80, 160, 240, 320, 440, 560, 680, 800, 880, 960, 1040]
    assert aligner.repair([500, 80, 160]) == [80, 80, 160]


def test_the_aligner_is_built_from_the_sizes_its_own_config_gives(tmp_path):
    """The network is the speech model's; a release of another shape is refused rather than loaded."""
    pytest.importorskip("torch")
    from yue2_comfy.asr import aligner, network

    config = {"timestamp_token_id": 151705, "timestamp_segment_time": 80,
              "thinker_config": {"model_type": "qwen3_forced_aligner", "classify_num": 5000,
                                 "text_config": {"hidden_size": 1024, "intermediate_size": 3072,
                                                 "vocab_size": 152064, "num_hidden_layers": 28,
                                                 "num_attention_heads": network.HEADS,
                                                 "num_key_value_heads": network.KV_HEADS,
                                                 "head_dim": network.HEAD}}}
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    sizes = aligner.sizes_of(str(tmp_path))
    assert sizes["WIDTH"] == 1024 and sizes["LAYERS"] == 28 and sizes["classify"] == 5000
    assert sizes["stamp"] == 151705 and sizes["step_ms"] == 80

    was = (network.WIDTH, network.FFN, network.VOCAB, network.LAYERS)
    with aligner._shaped(sizes):
        assert (network.WIDTH, network.FFN) == (1024, 3072)
    assert (network.WIDTH, network.FFN, network.VOCAB, network.LAYERS) == was

    config["thinker_config"]["text_config"]["num_attention_heads"] = 3
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError) as raised:
        aligner.sizes_of(str(tmp_path))
    assert "attention shape" in str(raised.value)


def test_the_widths_go_back_even_when_the_network_will_not_build():
    """Nothing else may be built while they are swapped, so they may not be left swapped."""
    pytest.importorskip("torch")
    from yue2_comfy.asr import aligner, network

    was = network.WIDTH
    with pytest.raises(RuntimeError):
        with aligner._shaped({"WIDTH": 1, "FFN": 2, "VOCAB": 3, "LAYERS": 4}):
            raise RuntimeError("the weights did not fit")
    assert network.WIDTH == was


def test_a_whole_audio_value_is_heard_as_its_first_recording():
    """The node hands the aligner what a workflow gave it, which is a batch of recordings.

    A song off the disk is ``[channels, samples]`` and a song off a wire is
    ``[recordings, channels, samples]``; the ears take either, because a node
    that times the words of a sung line should not care which it was handed.
    """
    pytest.importorskip("torch")
    import torch

    from yue2_comfy.asr import model

    loud = torch.zeros(1, 2, 16000)
    loud[0, 0, :] = 1.0
    heard = model.mono_16k(loud, 16000)
    assert heard.shape == (16000,)
    assert float(heard[0]) == 0.5
    assert model.mono_16k(loud[0], 16000).shape == (16000,)
    assert model.mono_16k(loud[0, 0], 16000).shape == (16000,)


def test_a_planned_change_of_words_carries_the_lines_it_swapped():
    """The picker shows an edit by the stretch it took, and one stretch looks like another.

    What tells a change of words from a retake of the same seconds is the
    words themselves, so the step hands them on and the song remembers them.
    """
    state = track.State(lyrics=SONG, score="", sheet=None, clock=None, frames=500)
    edit = track.read(json.dumps([{"op": "words", "lines": [2, 3],
                                   "text": "the night is gold"}]), 1)[0]
    step = track.plan(state, edit, span=(120, 190))
    assert step.was == ("the night is cold",)
    assert step.now == ("the night is gold",)
    plain = track.plan(state, track.read('[{"op": "retake", "seconds": [1, 3]}]', 1)[0],
                       span=(120, 190))
    assert (plain.was, plain.now) == ((), ()), "a retake swapped nothing"


@pytest.mark.parametrize("said,found", [
    ("I can smell the ocean drifting slow", 7),
    ("Open door. I can smell the ocean drifting slow.", 7),
    ("I can hear the city waking slow", 4),
    ("slow drifting ocean the smell can I", 1),
    ("", 0),
])
def test_a_take_is_scored_by_the_words_asked_for_that_are_heard_in_order(said, found):
    """The stand's own measure: the line before, sung again as the run-up, costs nothing; words
    out of their order are not words sung; and the old line shares words with the new one."""
    assert lines.heard("I can smell the ocean drifting slow", said) == (found, 7)


def test_what_is_heard_is_compared_without_case_punctuation_or_yo():
    assert lines.heard("\u0401\u043b\u043a\u0430, \u043d\u0430\u0448\u0430!",
                       "\u0435\u043b\u043a\u0430 \u041d\u0430\u0448\u0430") == (2, 2)
    assert lines.heard("don't stop", "Don't stop.") == (2, 2)
    assert lines.heard("", "anything at all") == (0, 0)


def test_a_retake_is_heard_against_the_words_whose_middle_it_holds():
    """A word cut across an end of the stretch belongs to the side that sings most of it."""
    times = [("we", 0.0, 0.4), ("rise", 0.5, 1.5), ("up", 1.6, 2.0), ("again", 2.2, 3.4)]
    assert lines.within(times, 0.9, 2.9) == "rise up again"
    assert lines.within(times, 1.1, 2.7) == "up", "rise is sung mostly before, again after"
    assert lines.within(times, 5.0, 9.0) == "", "nothing is sung there"
    assert lines.within([], 0.0, 9.0) == ""


def test_the_lines_before_a_change_of_words_keep_their_places_under_the_new_numbers():
    """The song as it was is drawn beside the takes, while the words panel shows the words after.

    A line the change did not touch is the same line under a new number; one
    it rewrote is given the stretch of the line it replaced.
    """
    spans = [(1, 0.0, 1.0), (2, 1.2, 2.0), (5, 3.0, 4.0), (6, 4.5, 5.5)]
    same = ops.change_words(SONG, 2, 3, "the night is gold").text
    assert lines.carried(spans, 2, 3, same, 1) == spans
    longer = ops.change_words(SONG, 2, 3, "the night" + LF + "is gold").text
    assert lines.carried(spans, 2, 3, longer, 2) == [
        (1, 0.0, 1.0), (2, 1.2, 2.0), (3, 1.2, 2.0), (6, 3.0, 4.0), (7, 4.5, 5.5)]
    shorter = ops.change_words(SONG, 5, 7, "we rise").text
    assert lines.carried(spans, 5, 7, shorter, 1) == [(1, 0.0, 1.0), (2, 1.2, 2.0), (5, 3.0, 5.5)]
    two = ops.change_words(SONG, 1, 3, "the road" + LF + "the night").text
    assert lines.carried(spans, 1, 3, two, 2) == spans, "as many lines on each side: one for one"


def test_a_take_heard_singing_its_words_is_kept_over_one_that_joins_better():
    """The join is the model's opinion of how the old song goes on; the words are the edit."""
    core = pytest.importorskip("yue2_comfy.inpaint.core")

    def take(join, heard=None):
        return core.Take(seed=0, waveform=None, song=None, count=1, join=join, joins={},
                         ended=False, timing={}, heard=heard)

    assert core.best([take(-3.0, (8, 10)), take(-4.0, (10, 10))]) == 1
    assert core.best([take(-4.0, (9, 10)), take(-3.0, (9, 10))]) == 1, "a tie goes to the join"
    assert core.best([take(-4.0), take(-3.0)]) == 1, "nothing heard: the join, as before"
    assert core.best([take(-3.0), take(-4.0, (1, 10))]) == 1, "a take heard beats one not heard"
    assert core.best([None, take(None, (5, 10)), take(None, (6, 10))]) == 2
    assert core.best([take(None), take(None)]) == 0


def test_short_clips_are_heard_in_the_language_of_the_first(monkeypatch):
    """The song as it was is heard first, and its language is the one every take is heard in."""
    import sys
    import types

    from yue2_comfy.asr import runtime as asr_runtime

    asked, gone = [], []

    def recognise(net, tokenizer, audio, language="", cancelled=None, progress=None):
        asked.append((audio, language))
        return {"language": language or "Russian", "text": "heard " + audio}

    fake_model = types.SimpleNamespace(recognise=recognise)
    monkeypatch.setitem(sys.modules, "yue2_comfy.asr.model", fake_model)
    monkeypatch.setattr(sys.modules["yue2_comfy.asr"], "model", fake_model, raising=False)
    net = types.SimpleNamespace(forget_steps=lambda: gone.append(1))
    monkeypatch.setattr(asr_runtime, "acquire", lambda folder, device, progress=None, low_vram=False: (net, "tok"))
    monkeypatch.setattr(asr_runtime, "stamp", lambda folder: ("weights",))
    monkeypatch.setattr(asr_runtime, "_HEARD", asr_runtime.collections.OrderedDict())
    answers = asr_runtime.hear("f", "d", [("was", "a"), ("take 1", "b"), ("take 2", "c")])
    assert asked == [("a", ""), ("b", "Russian"), ("c", "Russian")]
    assert [answer["text"] for answer in answers] == ["heard a", "heard b", "heard c"]
    assert gone == [1], "the captured step is let go once the clips are heard"
    asked.clear()
    again = asr_runtime.hear("f", "d", [("was", "a"), ("take 3", "d")])
    assert asked == [("d", "Russian")], "a clip heard before is not heard again"
    assert again[0]["text"] == "heard a"


def test_hearing_stops_when_the_run_is_cancelled(monkeypatch):
    from yue2_comfy.asr import runtime as asr_runtime

    monkeypatch.setattr(asr_runtime, "stamp", lambda folder: ("weights",))
    with pytest.raises(InterruptedError):
        asr_runtime.hear("f", "d", [("was", "a")], cancelled=lambda: True)


SNOW = "\u0421\u043d\u0435\u0433 \u043b\u043e\u0436\u0438\u0442\u0441\u044f"
""""Sneg lozhitsya", the Russian ballad's first words, which Qwen3-ASR once wrote in English."""


@pytest.mark.parametrize("text,language", [
    (SNOW, "Russian"),
    ("Hold on, hold on, the summer's coming home", ""),
    ("", ""),
    ("\u591c\u7a7a\u306e\u661f", "Japanese"),
    ("\u591c\u7a7a\u661f\u661f", "Chinese"),
    ("\uc0ac\ub791\ud574", "Korean"),
    (SNOW + " and the city lights are burning", ""),
    ("ok \u043e\u043a", ""),
])
def test_the_letters_of_the_words_asked_name_the_language_they_are_heard_in(text, language):
    """Latin letters name nothing: a dozen of the recogniser's languages write with them."""
    assert lines.language_of(text) == language


def laid_out(*sections):
    """The sections of a score as ``grid.layout`` hands them over: name, first sung second or None, vocal notes."""
    found, at = [], 0.0
    for name, sung, notes in sections:
        found.append({"name": name, "start": at, "sung": sung, "notes": notes})
        at = (sung if sung is not None else at) + 10.0
    return found


def test_a_song_is_heard_a_section_at_a_time_from_just_before_each_is_sung():
    """Heard whole, the aligner loses its place in a long song; a section is short enough to hold.

    A stretch opens ``SECTION_EARLY`` before the section's first sung note
    and closes ``SECTION_CLEAR`` before the next sung section's, so the
    playing between two of them goes with the one before; the last runs to
    the end of the song.
    """
    laid = laid_out(("intro", None, 0), ("verse", 10.0, 9), ("chorus", 30.0, 8), ("outro", None, 0))
    found = lines.sections(SONG, laid, 60.0)
    assert found == [
        (pytest.approx(10.0 - lines.SECTION_EARLY), pytest.approx(30.0 - lines.SECTION_CLEAR),
         "the road is long" + LF + "the night is cold"),
        (pytest.approx(30.0 - lines.SECTION_EARLY), 60.0, "we rise up tonight" + LF + "we rise up again")]
    assert LF.join(text for _start, _stop, text in found) == lines.heard_text(SONG), (
        "the sections' lines are the song's, word for word, so their times join into the song's")


def test_lines_before_the_first_tag_are_a_verse_and_a_tag_with_nothing_sung_is_no_section():
    words = LF.join(["the road is long", "", "[bridge]", "", "[chorus]", "we rise up tonight"])
    laid = laid_out(("verse", 5.0, 4), ("bridge", None, 0), ("chorus", 25.0, 4))
    found = lines.sections(words, laid, 40.0)
    assert [text for _start, _stop, text in found] == ["the road is long", "we rise up tonight"]
    assert found[0][1] == pytest.approx(25.0 - lines.SECTION_CLEAR), (
        "the bridge is played, so it is heard with the verse before it")


def test_sections_whose_names_do_not_line_up_are_paired_by_size():
    """The model names its sections in another order in one song of ten; the words drawn under the notes pair them so too."""
    laid = laid_out(("intro", 1.0, 2), ("verse", 10.0, 8), ("bridge", 30.0, 8), ("verse", 50.0, 2))
    found = lines.sections(SONG, laid, 70.0)
    assert [round(start, 2) for start, _stop, _text in found] == [
        round(10.0 - lines.SECTION_EARLY, 2), round(30.0 - lines.SECTION_EARLY, 2)], (
        "the chorus has eight syllables and goes on the eight notes after the verse, not on the two at the end")


def test_a_song_whose_sections_cannot_be_told_is_heard_whole():
    """None is the answer that sends the song to one pass over all of it, as before."""
    assert lines.sections(SONG, laid_out(("verse", 10.0, 9)), 60.0) is None, (
        "two sections of words and one of singing")
    assert lines.sections("[verse]" + LF + "..." + LF, laid_out(("verse", 10.0, 9)), 60.0) is None, (
        "nothing sung")
    laid = laid_out(("verse", 10.0, 9), ("chorus", 30.0, 8))
    assert lines.sections(SONG, laid, 30.2) is None, (
        "the song stops short of its score: the chorus would be heard in less than a second of sound")
    assert lines.sections(SONG, laid, 40.0) is not None


def test_times_say_how_many_of_their_stamps_came_back_out_of_order():
    """A plain list is what a file or another reader hands over: it says nothing, which reads as sure."""
    pytest.importorskip("torch")
    from yue2_comfy.asr import aligner

    times = aligner.Times([("a", 0.0, 0.4), ("b", 0.5, 0.9)])
    assert list(times) == [("a", 0.0, 0.4), ("b", 0.5, 0.9)] and times.lost == ()
    times.lost = (2, 1)
    assert times[1:] == [("b", 0.5, 0.9)]


def test_smart_replace_keeps_the_lead_in_and_scores_only_the_replacement(monkeypatch):
    from yue2_comfy.edit_track import YuE2EditTrack

    song = "[Verse]\nDo not look back\nI will not turn around again\nNow you know"
    times = made_times(song)
    times[7:11] = [("turn", 57.48, 57.96), ("around", 57.96, 58.44),
                   ("again", 58.44, 59.0), ("Now", 59.56, 59.88)]
    start, stop, asked = lines.replacement(song, times, 2, 3, "I will not turn BACK!")
    assert (start, stop) == pytest.approx((57.76, 59.48))
    assert asked == "BACK"

    node = YuE2EditTrack()
    monkeypatch.setattr(node, "_times_of", lambda *args: times)
    state = track.State(song, "", None, None, 2000)
    item = {"op": "words", "lines": [2, 3], "text": "I will not turn BACK!"}
    old, smart = track.read(json.dumps([item, dict(item, smart=True)]))
    args = (None, 48000, {}, 0, "source", "", None)
    assert node._span(state, smart, *args) == ((1444, 1487), "BACK")
    assert node._span(state, old, *args) == ((36, 1487), "")
    times[8] = ("around", 57.96, 57.96)
    from yue2_comfy.edit_track import _Refused

    with pytest.raises(_Refused, match="Select the sung phrase"):
        node._span(state, smart, *args)
    assert node._span(state, old, *args) == ((36, 1487), "")


@pytest.mark.parametrize("text, start, stop, asked", [
    ("A night is cold", 1.8, 2.42, "A"),
    ("The day is cold.", 2.3, 2.92, "day"),
    ("The day was cold.", 2.3, 3.42, "day was"),
    ("the night is gold", 3.3, 3.92, "gold"),
])
def test_smart_replace_times_the_part_between_unchanged_words(text, start, stop, asked):
    a, b, words = lines.replacement(SONG, made_times(SONG), 2, 3, text)
    assert (a, b) == pytest.approx((start, stop))
    assert words == asked


@pytest.mark.parametrize("text", ["the night is cold!", "the night is", "the dark night is cold",
                                  "a winter morning", "the night\nis gold"])
def test_smart_replace_falls_back_when_there_is_no_single_line_substitution(text):
    assert lines.replacement(SONG, made_times(SONG), 2, 3, text) is None
    assert lines.replacement(SONG, made_times(SONG), 1, 3, text) is None


@pytest.mark.parametrize("bad", [("night", 2.5, 2.5), ("night", 2.5, 3.5), ("day", 2.5, 2.9),
                                 ("night", float("nan"), 2.9), ("night", 2.1, 2.3)])
def test_smart_replace_does_not_guess_at_bad_times(bad):
    times = made_times(SONG)
    times[5] = bad
    assert lines.replacement(SONG, times, 2, 3, "the day is cold") is None


def test_smart_replace_is_saved_per_edit_and_never_reuses_a_whole_line_take():
    item = {"op": "words", "lines": [2, 3], "text": "the night is gold"}
    old, smart = track.read(json.dumps([item, dict(item, smart=True)]))
    assert not old.smart and smart.smart
    assert "smart" not in json.loads(track.written((old,)))[0]
    assert track.read(track.written((smart,))) == (smart,)
    assert track.name("song", [], old) != track.name("song", [], smart)
    assert track.sound_name("song", [(old, 0)]) != track.sound_name("song", [(smart, 0)])
    for field in ("bars", "seconds"):
        explicit = track.read(json.dumps([dict(item, smart=True, **{field: [1, 3]})]))[0]
        assert not explicit.smart and not track.needs_times(explicit)
    with pytest.raises(ValueError, match="smart"):
        track.read(json.dumps([dict(item, smart="false")]))


def test_collapsed_verse_never_sings_the_interlude(monkeypatch):
    from yue2_comfy import edit_track

    lyrics = "let go\n[Verse]\nkeep me here\nlast line"
    times = [("let", 126, 127), ("go", 127.44, 128.32)] + [
        (w, 164.32, 164.32) for w in "keep me here last line".split()]
    editor = edit_track.YuE2EditTrack()
    monkeypatch.setattr(editor, "_times_of", lambda *args: times)
    state = track.State(lyrics, "", None, None, 5000)
    args = (None, 48000, {}, 0, "source", "", None)
    for text in ("keep us here", "keep me right here", "a different line"):
        item = dict(op="words", lines=[2, 3], text=text)
        old, auto = track.read(json.dumps([item, dict(item, smart=True)]))
        assert editor._span(state, old, *args) == ((3184, 4106), "")
        with pytest.raises(edit_track._Refused, match="Smart Replace"):
            editor._span(state, auto, *args)


def test_overlong_words_gaps_and_repaired_neighbours_need_verification():
    from yue2_comfy.asr import align

    lyric = "keep me right here"
    part = lines.substitution(lyric, 0, 1, "keep us here")
    times = align.Times(made_times(lyric))
    assert lines.timed_part(part, times)
    for lost in [(0, 1, 0, 0), (0, 0, 0, 1)]:
        times.lost = lost
        assert lines.timed_part(part, times) is None
    times.lost = ()
    times[2:] = [("right", 18, 19), ("here", 19, 20)]
    assert lines.timed_part(part, times) is None
    times[1] = ("me", .5, 18)
    assert lines.timed_part(part, times) is None
    times[1:] = [("me", .5, .9), ("right", 1, 1.4), ("here", 1.5, 1.5)]
    assert lines.timed_part(part, times) is None


def test_local_word_timing_needs_agreement_on_both_edges():
    from yue2_comfy.inpaint import smart

    assert smart.consensus([(1, 2)]) is None
    assert smart.consensus([(1, 2), (1.1, 3), (2, 3)]) is None
    assert smart.consensus([(1, 2), (4, 5), (4.1, 5.2)]) == pytest.approx((4.05, 5.1))


def test_score_guides_the_search_on_the_edited_clock():
    from yue2_comfy import notation
    from yue2_comfy.inpaint import grid, smart

    sheet = notation.read('X:1\nT:\nM:4/4\nL:1/16\nQ:1/4=100\n'
                          'V: Vocal clef=treble name="Vocal Melody" snm="Vocal"\n'
                          'V: Ins clef=treble name="Ins Melody" snm="Inst."\nK:C\n'
                          '% verse\nV: Vocal\nc4B4A4z4|\nV: Ins\nZ|\n')
    clock = grid.Grid(1, 1, .15, (0, 16), True, (30, 34))
    lyric = "[Verse]\nkeep me here"
    part = lines.substitution(lyric, 1, 2, "keep us here")
    score = smart.guide(track.State(lyric, "", sheet, clock, 1000), 1, part)
    assert score == smart.Guide(30, 33, 31, 32)
    assert smart.window([(w, 30, 30) for w in part.words], part, score, 40) == (30, 33)
    assert smart.window([(w, 3, 3) for w in part.words], part, score, 40) is None
    assert not smart.agrees([("me", 6, 6.8)], 0, 1, score)
    assert not smart.agrees([("me", 31.4, 32)], 0, 1, score)
    assert smart.agrees([("me", 31.2, 32)], 0, 1, score)


def test_word_retry_checks_vocals_only_after_uncertain_mix(monkeypatch):
    torch = pytest.importorskip("torch")
    from yue2_comfy import edit_track, download, devices
    from yue2_comfy.asr import align, runtime

    part = lines.substitution("keep me here", 0, 1, "keep us here")
    editor = edit_track.YuE2EditTrack()
    settings = dict(device="cpu", download="off")
    source = torch.ones(1, 2, 20000)
    args = (part, None, (10, 13), 20, source, 1000, "", settings, None, set())
    monkeypatch.setattr(download, "ensure_aligner", lambda *_: "folder")
    monkeypatch.setattr(download, "aligner_tokenizer", lambda *_: "reader")
    monkeypatch.setattr(devices, "resolve", lambda *_: "cpu")
    calls = []

    def hear(folder, reader, device, clip, rate, text, key, **kw):
        assert text == "keep me here"
        pad = (clip.shape[-1] / rate - 3) / 2
        times = align.Times([("keep", pad, pad + .7), ("me", pad + 1, pad + 1.8),
                             ("here", pad + 2, pad + 3)])
        times.lost = (0, int(clip.flatten()[0] > 0), 0)
        return times

    def voice(name, samples, rate, spans, settings, progress):
        calls.append(spans)
        return [(-samples[0, 9600:13400], rate)]

    monkeypatch.setattr(runtime, "word_times", hear)
    monkeypatch.setattr(edit_track, "_voices_of", voice)
    assert editor._locate(*args) == pytest.approx((10.8, 11.92))
    assert calls == [[(9600, 13400)]]
    source.neg_()
    assert editor._locate(*args) == pytest.approx((10.8, 11.92))
    assert len(calls) == 1
    monkeypatch.setattr(runtime, "word_times", lambda *a, **k: [])
    assert editor._locate(*args) is None


def test_local_word_retry_stops_before_the_next_line():
    from yue2_comfy.inpaint import smart

    times = [("keep", 0, 1), ("me", 1, 1), ("here", 2, 2.4)]
    part = lines.substitution("keep me\nhere", 0, 1, "keep us")
    assert smart.before_next_line((.8, 2.2), part, times) == pytest.approx((.8, 1.92))
    times[-1] = ("here", 2, 2)
    assert smart.before_next_line((.8, 2.2), part, times) is None
