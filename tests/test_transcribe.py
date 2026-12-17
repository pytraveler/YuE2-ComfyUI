"""YuE2 Transcribe without torch or weights: the transcription is replaced by master's tokens."""

from __future__ import annotations

import json
import pathlib
import sys
import types

import pytest

from yue2_comfy import download, devices, edits, transcribe
from yue2_comfy.sheetsage import abc_rebuild, events, runtime, sections, vocab

DATA = json.loads((pathlib.Path(__file__).parent / "data" / "sheetsage_pack.json").read_text())
SONG = DATA["songs"][0]


def master_result(song=SONG):
    duration = song["seconds"]
    stitched = []
    for index, (window, tokens) in enumerate(zip(events.window_plan(duration), song["windows"])):
        decoded, _warning = vocab.decode_window(tokens + [vocab.EOS])
        stitched.extend(events.stitch(decoded, events.time_map(decoded), window, duration, index))
    return {"events": events.sort_song(stitched), "seconds": duration, "windows": song["windows"], "warnings": [],
            "cut_short": []}


@pytest.fixture
def node(monkeypatch):
    """The node with the recording, the device, the weights and the model replaced; returns its calls."""
    calls = {"runs": 0, "said": []}

    def fake_track(audio):
        return {"samples": "samples", "rate": 44100, "count": audio.get("count", 1),
                "mark": edits.audio_mark(audio["data"], 44100), "seconds": SONG["seconds"]}

    def fake_transcribe(path, device, waveform, rate, key, progress=None, cancelled=None,
                        length=None, carry=True):
        calls["runs"] += 1
        calls["key"] = key
        calls["length"] = length
        calls["carry"] = carry
        return master_result()

    monkeypatch.setattr(transcribe, "track_of", fake_track)
    monkeypatch.setattr(devices, "validate", lambda spec: spec)
    monkeypatch.setattr(devices, "resolve", lambda spec: "device")
    monkeypatch.setattr(download, "ensure_sheetsage", lambda settings, progress=None: "weights.safetensors")
    monkeypatch.setattr(runtime, "stamp", lambda path: ("weights", 1, 2))
    monkeypatch.setattr(runtime, "transcribe", fake_transcribe)
    monkeypatch.setattr(runtime, "unload", lambda: None)
    monkeypatch.setattr(transcribe, "announce", lambda node, findings, kind="notice": calls["said"].append(findings))
    return calls


def run(mode="full", data=b"recording", score_abc="", lyrics="", recognition=False, count=1, seed=1,
        listen=transcribe.LISTEN_CHOICES[0], language="auto", second=False):
    return transcribe.YuE2Transcribe().transcribe(
        {"data": data, "count": count}, mode, recognition, "auto", seed, score_abc=score_abc, lyrics=lyrics,
        listen=listen, language=language, second_hearing=second, unique_id="7")


def faithful_answer(messages):
    """What a well-behaved model answers: the same blocks, a line after each full stop."""
    body = messages[1]["content"].split("\n\n", 1)[1]
    return body.replace(". ", ".\n")


@pytest.fixture
def heard(node, monkeypatch):
    """Recognition and the language model replaced as well; returns what they were asked.

    The model list is replaced too, with one model on it. The real list is
    whatever this machine holds, and on a machine with none the node adds the
    download notice, which the tests here do not expect.
    """
    from yue2_comfy import llm
    from yue2_comfy.asr import runtime as asr_runtime

    calls = node
    calls.update(asr=0, llm=[], answer=faithful_answer)

    def fake_recognise(folder, device, waveform, rate, timed, key, progress=None, cancelled=None,
                       low_vram=False, language=""):
        calls["low_vram"] = low_vram
        calls["asr"] += 1
        calls["timed"] = timed
        calls["asr_key"] = key
        calls["told"] = language
        parts = ["" if section["notes"] == 0 else "Words of the {}. Sung once more.".format(section["tag"].lower())
                 for section in timed]
        return {"language": language or "English", "text": " ".join(part for part in parts if part), "parts": parts,
                "guides": list(parts)}

    def fake_run(path, messages, seed, n_ctx, device, keep_loaded=False, progress=None, settings=None, **sampling):
        calls["llm"].append((path, seed, sampling.get("greedy")))
        return calls["answer"](messages)

    monkeypatch.setattr(download, "ensure_asr", lambda settings, progress=None: "asr-folder")
    monkeypatch.setattr(asr_runtime, "stamp", lambda folder: ("asr", 1, 2))
    monkeypatch.setattr(asr_runtime, "recognise", fake_recognise)
    monkeypatch.setattr(asr_runtime, "unload", lambda: None)
    monkeypatch.setattr(asr_runtime, "_LAYOUTS", asr_runtime.collections.OrderedDict())
    monkeypatch.setattr(llm, "catalogue", lambda: [("writer.gguf (2.7 GB)", "writer.gguf")])
    monkeypatch.setattr(llm, "resolve", lambda choice, settings, progress=None: "writer.gguf")
    monkeypatch.setattr(llm, "run", fake_run)
    monkeypatch.setattr(llm, "unload", lambda: None)
    return calls


def test_the_widgets_sit_in_their_final_order():
    """ComfyUI restores saved widget values by position, so this order is a promise."""
    spec = transcribe.YuE2Transcribe.INPUT_TYPES()
    assert list(spec["required"]) == ["audio", "mode", "lyrics_auto_recognition", "model", "seed"]
    assert list(spec["optional"]) == ["options", "score_abc", "lyrics", "listen", "language", "second_hearing",
                                     "transcription_model"]
    assert spec["optional"]["language"][1]["default"] == "auto"
    assert spec["optional"]["second_hearing"][1]["default"] is False
    assert transcribe.YuE2Transcribe.RETURN_NAMES == ("score_abc", "lyrics")
    assert spec["required"]["lyrics_auto_recognition"][1]["default"] is False
    assert spec["required"]["seed"][1]["control_after_generate"] == "fixed"


@pytest.mark.parametrize("mode", ["melody", "full"])
def test_the_score_is_masters_and_the_ui_carries_it_with_its_mark(node, mode):
    out = run(mode)
    assert out["result"][0] == SONG["abc"][mode]
    recording = edits.audio_mark(b"recording", 44100)
    assert out["ui"][edits.SCORE_UI] == [SONG["abc"][mode]]
    assert out["ui"][edits.WORDS_UI] == [edits.track_mark(recording, mode)]
    assert out["ui"][edits.TRACK_UI] == [recording]
    assert out["ui"][edits.MARKS_UI] == [{chosen: edits.track_mark(recording, chosen) for chosen in ("melody", "full")}]
    assert node["key"] == (recording, ("weights", 1, 2))


def test_the_lyrics_are_the_section_tags_of_the_score(node):
    out = run()
    found = sections.sections(SONG["abc"]["full"])
    assert out["result"][1] == sections.skeleton(found)
    assert out["result"][1].startswith("[")
    assert all(line.startswith("[") or line == "" for line in out["result"][1].splitlines())


def test_an_edit_for_this_recording_and_mode_is_output_without_listening(node):
    edited = SONG["abc"]["full"].replace("Q:1/4=", "Q:1/4=1", 1)
    mark = edits.track_mark(edits.audio_mark(b"recording", 44100), "full")
    out = run(score_abc=edits.attach(edited, mark))
    assert node["runs"] == 0
    assert out["result"][0] == edited.strip()
    assert edits.SCORE_UI not in out["ui"]


def test_an_edit_for_the_other_mode_is_left_out_and_the_node_says_so(node):
    mark = edits.track_mark(edits.audio_mark(b"recording", 44100), "melody")
    out = run(mode="full", score_abc=edits.attach(SONG["abc"]["melody"], mark))
    assert node["runs"] == 1
    assert out["result"][0] == SONG["abc"]["full"]
    assert node["said"] == [[("warn", transcribe.OTHER_TRACK_SCORE)]]


def test_lyrics_written_for_this_recording_are_kept(node):
    recording = edits.audio_mark(b"recording", 44100)
    out = run(lyrics=edits.attach("[Verse]\nla la", recording))
    assert out["result"][1] == "[Verse]\nla la"
    out = run(data=b"another", lyrics=edits.attach("[Verse]\nla la", recording))
    assert out["result"][1].startswith("[") and "la la" not in out["result"][1]
    assert ("warn", transcribe.OTHER_TRACK_LYRICS) in node["said"][-1]


def test_an_edit_without_a_mark_is_output_as_it_is(node):
    """Pasted or written before the first run, it has no recording to belong to, as on the song node."""
    out = run(score_abc="X:1\nK:C\nV:Vocal\nC D E F|\n", lyrics="[Verse]\nmy own words")
    assert node["runs"] == 0
    assert out["result"] == ("X:1\nK:C\nV:Vocal\nC D E F|", "[Verse]\nmy own words")
    assert node["said"] == [[]]


def test_recognised_words_are_laid_out_under_the_section_tags(heard):
    out = run(recognition=True)
    lyrics = out["result"][1]
    sung = [section for section in heard["timed"] if section["notes"] > 0]
    assert lyrics == "\n\n".join("[{0}]\nWords of the {1}\nSung once more".format(section["tag"], section["tag"].lower())
                                 for section in sung)
    assert out["ui"][edits.LYRICS_UI] == [lyrics]
    assert heard["asr_key"] == (edits.audio_mark(b"recording", 44100), ("asr", 1, 2))
    assert heard["llm"] == [("writer.gguf", 1, False)]
    assert heard["said"] == [[]]


def test_the_sections_heard_are_the_transcriptions_in_seconds(heard):
    run(recognition=True)
    rows = events.score_rows(master_result()["events"], SONG["seconds"])
    assert heard["timed"] == sections.timed(rows, SONG["seconds"])
    assert heard["timed"][0]["start"] == 0.0 and heard["timed"][-1]["end"] == SONG["seconds"]


def test_a_new_seed_lays_the_words_out_again_and_the_same_seed_does_not(heard):
    run(recognition=True, seed=1)
    run(recognition=True, seed=1)
    run(recognition=True, seed=2)
    assert [seed for _path, seed, _greedy in heard["llm"]] == [1, 2]


def test_a_small_card_hears_the_words_with_the_model_packed_for_it(heard):
    """'low_vram' on the options reaches recognition, which loads the packed speech model."""
    run(recognition=True)
    assert heard["low_vram"] is False
    transcribe.YuE2Transcribe().transcribe({"data": b"recording", "count": 1}, "full", True, "auto", 1,
                                           options={"low_vram": True}, unique_id="7")
    assert heard["low_vram"] is True


def test_a_section_whose_words_the_model_changed_keeps_the_words_as_heard(heard):
    heard["answer"] = lambda messages: faithful_answer(messages).replace("Sung once more.", "Sung twice more.", 1)
    lyrics = run(recognition=True)["result"][1]
    assert "Sung twice more" not in lyrics and lyrics.count("Sung once more") == len(
        [section for section in heard["timed"] if section["notes"] > 0])
    total = len([section for section in heard["timed"] if section["notes"] > 0])
    assert heard["said"] == [[("notice", transcribe.LAYOUT_CHANGED.format(changed=1, total=total))]]


def test_without_a_language_model_the_words_break_at_their_punctuation(heard, monkeypatch):
    from yue2_comfy import llm

    def missing(choice, settings, progress=None):
        raise FileNotFoundError("no model here")

    monkeypatch.setattr(llm, "resolve", missing)
    lyrics = run(recognition=True)["result"][1]
    assert "Words of the" in lyrics and "\nSung once more" in lyrics
    assert heard["said"] == [[("notice", transcribe.LAYOUT_FAILED.format(reason="no model here"))]]


def test_recording_without_words_gives_the_tags_and_says_so(heard, monkeypatch):
    from yue2_comfy.asr import runtime as asr_runtime

    monkeypatch.setattr(asr_runtime, "recognise", lambda *args, **kwargs: {
        "language": "", "text": "", "parts": [""] * len(kwargs.get("timed", args[4]))})
    out = run(recognition=True)
    assert out["result"][1] == sections.skeleton(sections.sections(SONG["abc"]["full"]))
    assert heard["llm"] == []
    assert heard["said"] == [[("notice", transcribe.NO_WORDS)]]


def test_kept_lyrics_still_win_and_the_editor_gets_the_recognised_words(heard):
    recording = edits.audio_mark(b"recording", 44100)
    out = run(recognition=True, lyrics=edits.attach("[Verse]\nmy words", recording))
    assert out["result"][1] == "[Verse]\nmy words"
    assert "Words of the" in out["ui"][edits.LYRICS_UI][0]


def test_a_kept_score_is_still_transcribed_for_the_sections_of_the_words(heard):
    mark = edits.track_mark(edits.audio_mark(b"recording", 44100), "full")
    out = run(recognition=True, score_abc=edits.attach(SONG["abc"]["full"], mark))
    assert heard["runs"] == 1 and heard["asr"] == 1
    assert edits.SCORE_UI not in out["ui"]


def test_recognition_with_downloading_off_is_refused_with_the_links(heard, monkeypatch):
    def refused(settings, progress=None):
        raise FileNotFoundError("Qwen3-ASR-1.7B ... is not on this machine yet")

    monkeypatch.setattr(download, "ensure_asr", refused)
    with pytest.raises(ValueError, match="not on this machine"):
        run(recognition=True)


def test_the_asr_runtime_reuses_words_for_the_same_recording_and_sections(monkeypatch):
    from yue2_comfy.asr import runtime as asr_runtime

    heard = []
    fake_model = types.SimpleNamespace(
        mono_16k=lambda waveform, rate: types.SimpleNamespace(numel=lambda: 16000 * 30),
        token_limit=lambda seconds: 400,
        recognise=lambda net, tokenizer, audio, language="", cancelled=None, progress=None:
            heard.append(language) or {"language": "English", "text": "la la"})
    monkeypatch.setitem(sys.modules, "yue2_comfy.asr.model", fake_model)
    monkeypatch.setattr(sys.modules["yue2_comfy.asr"], "model", fake_model, raising=False)
    monkeypatch.setattr(asr_runtime, "acquire",
                        lambda folder, device, progress=None, low_vram=False: ("net", "tokenizer"))
    monkeypatch.setattr(asr_runtime, "_RESULTS", asr_runtime.collections.OrderedDict())
    timed = [{"start": 0.0, "end": 30.0, "notes": 12}]
    first = asr_runtime.recognise("f", "d", "samples", 44100, timed, key=("a", 1))
    second = asr_runtime.recognise("f", "d", "samples", 44100, timed, key=("a", 1))
    asr_runtime.recognise("f", "d", "samples", 44100, [{"start": 0.0, "end": 29.0, "notes": 12}], key=("a", 1))
    assert first is second and first["parts"] == ["la la"] and heard == ["", ""]


def test_the_asr_runtime_keeps_a_layout_per_key(monkeypatch):
    from yue2_comfy.asr import runtime as asr_runtime

    monkeypatch.setattr(asr_runtime, "_LAYOUTS", asr_runtime.collections.OrderedDict())
    made = []
    assert asr_runtime.laid_out(("w", 1), lambda: made.append(1) or "A") == "A"
    assert asr_runtime.laid_out(("w", 1), lambda: made.append(2) or "B") == "A"
    for key in range(10):
        asr_runtime.laid_out(key, lambda: "x")
    assert len(asr_runtime._LAYOUTS) == asr_runtime.KEEP_RESULTS and made == [1]


def test_unload_models_also_releases_the_speech_model():
    from yue2_comfy import memory

    assert ("Qwen3-ASR", ".asr.runtime") in memory.keepers()


def test_a_batch_is_transcribed_from_its_first_recording_with_a_notice(node):
    run(count=3)
    assert node["said"] == [[("notice", transcribe.BATCH_NOTE.format(count=3))]]


def test_a_recording_with_no_beat_is_refused_with_the_reason(node, monkeypatch):
    monkeypatch.setattr(runtime, "transcribe", lambda *args, **kwargs: {"events": [], "seconds": 5.0,
                                                                         "windows": [], "warnings": []})
    with pytest.raises(ValueError, match="could not write a score"):
        run()


def test_a_recording_the_model_cannot_take_is_refused_with_the_reason(node, monkeypatch):
    def too_short(*args, **kwargs):
        raise ValueError("the recording needs at least 1025 finite samples at 24 kHz")

    monkeypatch.setattr(runtime, "transcribe", too_short)
    with pytest.raises(ValueError, match="could not transcribe this recording: the recording needs"):
        run()


def test_a_part_the_decoder_could_not_finish_is_said_on_the_node(node, monkeypatch):
    """Said without torch, as CI runs the suite: the notice must not load the network for its token count.

    Torch is hidden even where it is installed, and a network module an earlier
    test loaded is dropped, so a local run fails the way CI would.
    """
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.delitem(sys.modules, "yue2_comfy.sheetsage.network", raising=False)
    monkeypatch.delattr(sys.modules["yue2_comfy.sheetsage"], "network", raising=False)
    result = master_result()
    result["cut_short"] = [1]
    monkeypatch.setattr(runtime, "transcribe", lambda *args, **kwargs: result)
    run()
    assert node["said"] == [[("notice", transcribe.CUT_SHORT.format(parts=1, total=len(result["windows"]),
                                                                    tokens=5120))]]


def test_a_machine_without_a_language_model_is_told_about_the_download(heard, monkeypatch):
    from yue2_comfy import llm

    monkeypatch.setattr(llm, "catalogue", lambda: [])
    run(recognition=True)
    assert heard["said"][0][0][0] == "notice" and "downloaded" in heard["said"][0][0][1]
    monkeypatch.setattr(llm, "catalogue", lambda: [("writer.gguf (2.7 GB)", "writer.gguf")])
    heard["said"].clear()
    run(recognition=True, seed=3)
    assert heard["said"] == [[]]


def test_the_runtime_reuses_a_transcription_for_the_same_recording(monkeypatch):
    heard = []
    fake_model = types.SimpleNamespace(
        transcribe=lambda net, waveform, rate, cancelled=None, progress=None, length=None, carry=True:
        heard.append((rate, length, carry)) or {"events": [], "seconds": 1.0})
    monkeypatch.setitem(sys.modules, "yue2_comfy.sheetsage.model", fake_model)
    monkeypatch.setattr(sys.modules["yue2_comfy.sheetsage"], "model", fake_model, raising=False)
    monkeypatch.setattr(runtime, "acquire", lambda path, device, progress=None: "net")
    monkeypatch.setattr(runtime, "_RESULTS", runtime.collections.OrderedDict())
    first = runtime.transcribe("w", "d", "samples", 44100, key=("a", 1))
    second = runtime.transcribe("w", "d", "samples", 44100, key=("a", 1))
    runtime.transcribe("w", "d", "samples", 48000, key=("b", 1))
    assert heard == [(44100, 300.0, True), (48000, 300.0, True)] and first is second
    runtime.transcribe("w", "d", "samples", 44100, key=("a", 1), length=events.MINUTE, carry=False)
    assert heard[-1] == (44100, events.MINUTE, False), "the same recording heard another way is heard again"
    assert runtime.transcribe("w", "d", "samples", 44100, key=("a", 1)) is first


def test_the_runtime_keeps_only_the_last_eight_transcriptions(monkeypatch):
    monkeypatch.setattr(runtime, "_RESULTS", runtime.collections.OrderedDict())
    for key in range(10):
        runtime.remember(key, {"n": key})
    assert list(runtime._RESULTS) == list(range(2, 10))
    assert runtime.remembered(0) is None and runtime.remembered(9) == {"n": 9}


def test_sections_count_every_vocal_note_once():
    from yue2_comfy.vendor.yue2_music import abc_tools

    for song in DATA["songs"]:
        text = song["abc"]["melody"]
        found = sections.sections(text)
        assert found and found[0]["start"] == 0.0
        assert sum(s["notes"] for s in found) == len(abc_tools.parse(text).voices["Vocal"].notes)
        assert all(s["tag"] in {"Intro", "Verse", "Pre-Chorus", "Chorus", "Bridge", "Outro", "Interlude",
                                "Instrumental"} for s in found)


def test_the_marks_of_a_recording_and_its_mode_differ():
    recording = edits.audio_mark(b"samples", 44100)
    assert recording != edits.audio_mark(b"samples", 48000)
    assert recording != edits.audio_mark(b"sample5", 44100)
    assert edits.track_mark(recording, "melody") != edits.track_mark(recording, "full")
    assert len(recording) == 16 and edits.MARK_LINE.fullmatch("%yue2-words " + recording)


def clicks(bpm: float, seconds: float, rate: int = 22050):
    """A click track: the plainest thing with a beat, for the plainest check of one."""
    torch = pytest.importorskip("torch")
    wave = torch.zeros(int(seconds * rate))
    hit = torch.hann_window(200) * torch.sin(torch.arange(200) * 0.4)
    step = 60.0 / bpm * rate
    at = 0.0
    while at < wave.numel() - hit.numel():
        wave[int(at):int(at) + hit.numel()] += hit
        at += step
    return wave, rate


@pytest.mark.parametrize("bpm", [90.0, 128.5, 147.0])
def test_the_beat_of_a_click_track_is_heard_within_a_per_cent(bpm):
    from yue2_comfy.sheetsage import beat

    wave, rate = clicks(bpm, 40.0)
    found = beat.heard(wave, rate)
    assert found is not None
    assert abs(found["bpm"] - bpm) / bpm < 0.01
    assert found["strength"] > beat.SURE_ENOUGH


def test_nothing_is_heard_in_silence_or_in_a_snippet():
    torch = pytest.importorskip("torch")
    from yue2_comfy.sheetsage import beat

    assert beat.heard(torch.zeros(22050 * 30), 22050) is None
    assert beat.heard(*clicks(120.0, 5.0)) is None


def test_a_pulse_too_weak_to_trust_says_nothing_about_a_score():
    torch = pytest.importorskip("torch")
    from yue2_comfy.sheetsage import beat

    noise = torch.randn(22050 * 30) * 0.1
    found = beat.heard(noise, 22050)
    assert found is None or found["strength"] < beat.SURE_ENOUGH
    assert beat.disagreement(noise, 22050, 120) is None


@pytest.mark.parametrize("measured,written,same", [
    (130.0, 130.0, True), (130.0, 65.0, True), (65.0, 130.0, True), (130.0, 32.5, True),
    (130.0, 147.0, False), (130.0, 120.0, False), (0.0, 120.0, True),
    (130.0, 128.0, True), (130.1, 126.0, False), (179.4, 183.0, True), (140.0, 147.0, False),
])
def test_a_beat_heard_an_octave_out_is_not_a_disagreement(measured, written, same):
    """Every tempo estimate ever written confuses a beat with its half; a warning must not."""
    from yue2_comfy.sheetsage import beat

    assert beat.agrees(measured, written) is same


def test_the_node_says_when_the_recording_does_not_have_the_beat_the_score_claims():
    pytest.importorskip("torch")
    wave, rate = clicks(130.0, 40.0)
    track = {"samples": wave, "rate": rate}
    score = "X:1\nT:\nM:4/4\nL:1/32\nQ:1/4=147\nV: a\nV: b\nK:C\n"
    found = transcribe._beat_findings(track, score)
    assert len(found) == 1 and found[0][0] == "warn"
    assert "147 BPM" in found[0][1]
    import re

    heard = float(re.search(r"measures about ([\d.]+) BPM", found[0][1]).group(1))
    assert abs(heard - 130.0) < 2.0, "the warning has to name the tempo it heard"
    assert transcribe._beat_findings(track, score.replace("=147", "=130")) == []
    assert transcribe._beat_findings(track, "X:1\nK:C\nCDEF|\n") == []


def test_the_node_transcribes_chords_unless_it_is_asked_not_to(node):
    """The pair that keeps a recording's harmony is the default; the other one says what it costs."""
    spec = transcribe.YuE2Transcribe.INPUT_TYPES()
    assert spec["required"]["mode"][1]["default"] == "full"
    assert transcribe.MODE_CHOICES[0] == "full"
    assert edits.chorded(run()["result"][0])
    assert node["said"] == [[]]

    node["said"].clear()
    out = run(mode="melody")
    assert not edits.chorded(out["result"][0]) and edits.chordless(out["result"][0])
    assert node["said"] == [[("notice", transcribe.MELODY_ONLY)]]


def test_a_cover_is_told_when_its_score_and_cot_disagree_about_chords(node):
    """Both halves of the pairing, since the score reaches the model whatever cot says."""
    chorded, melody = run()["result"][0], run(mode="melody")["result"][0]
    assert edits.chorded(chorded) and edits.chordless(melody)
    assert "'cot' to 'full'" in edits.CHORDED and "'mode' to 'full'" not in edits.CHORDED
    assert "'mode' set to 'full'" in edits.CHORDLESS


def test_a_recording_can_be_heard_a_minute_at_a_time(node):
    """The switch reaches the transcriber as a window length; a window continues the one before it either way."""
    spec = transcribe.YuE2Transcribe.INPUT_TYPES()
    assert spec["optional"]["listen"][0] == ["the whole song", "a minute at a time"]
    assert spec["optional"]["listen"][1]["default"] == transcribe.LISTEN_CHOICES[0]
    run()
    assert (node["length"], node["carry"]) == (vocab.WINDOW_SECONDS, True)
    run(listen="a minute at a time")
    assert (node["length"], node["carry"]) == (events.MINUTE, True)


def test_the_two_ways_of_listening_are_two_transcriptions(node):
    """Same recording, same mode, another window: another score, so another mark and another cache key."""
    recording = edits.audio_mark(b"recording", 44100)
    whole = run()
    assert whole["ui"][edits.WORDS_UI] == [edits.track_mark(recording, "full")], \
        "a score edited before there was a choice has to go on matching"
    minute = run(listen="a minute at a time")
    assert minute["ui"][edits.WORDS_UI] != whole["ui"][edits.WORDS_UI]
    assert minute["ui"][edits.MARKS_UI] != whole["ui"][edits.MARKS_UI]
    edited = edits.attach(SONG["abc"]["full"].replace("Q:1/4=", "Q:1/4=1", 1),
                          edits.track_mark(recording, "full"))
    node["runs"] = 0
    out = run(score_abc=edited, listen="a minute at a time")
    assert node["runs"] == 1 and out["result"][0] == SONG["abc"]["full"]
    assert node["said"][-1] == [("warn", transcribe.OTHER_TRACK_SCORE)]
    assert "'listen'" in transcribe.OTHER_TRACK_SCORE


def test_the_beat_warning_names_the_switch_that_answers_it():
    """A warning that advises something the node cannot do is worse than none."""
    pytest.importorskip("torch")
    wave, rate = clicks(130.0, 40.0)
    track = {"samples": wave, "rate": rate}
    score = "X:1\nT:\nM:4/4\nL:1/32\nQ:1/4=147\nV: a\nV: b\nK:C\n"
    whole = transcribe._beat_findings(track, score)
    assert "'a minute at a time'" in whole[0][1] and "'listen'" in whole[0][1]
    minute = transcribe._beat_findings(track, score, "a minute at a time")
    assert len(minute) == 1 and minute[0][0] == "warn"
    assert "'a minute at a time'" not in minute[0][1] and "already" in minute[0][1]


@pytest.mark.parametrize("named, told", [
    ((), ""),
    (("Russian",), "Russian"),
    (("English",), "English"),
    (("Ukrainian",), ""),
    (("Russian", "English"), "Russian"),
    (("English", "Russian"), "Russian"),
    (("English", "Spanish", "Russian"), "Spanish"),
    (("Ukrainian", "English"), ""),
    (("Ukrainian", "Russian", "English"), "Russian"),
])
def test_the_speech_model_is_never_told_english_over_another_language(named, told):
    """Told English, it writes every other language as an English translation; see ``told_language``."""
    assert transcribe.told_language(named) == told


def test_a_named_language_is_told_to_recognition(heard):
    run(recognition=True, language="ru")
    assert heard["told"] == "Russian"
    run(recognition=True, language="English, Russian")
    assert heard["told"] == "Russian"
    run(recognition=True)
    assert heard["told"] == ""
    assert heard["said"] == [[], [], []]


def test_a_language_the_speech_model_does_not_know_is_its_own_guess_and_the_node_says_so(heard):
    run(recognition=True, language="Ukrainian")
    assert heard["told"] == ""
    assert heard["said"] == [[("notice", transcribe.LANGUAGE_UNKNOWN.format(name="Ukrainian", label="English"))]]


def test_a_misspelt_language_is_refused_only_when_the_words_are_recognised(heard):
    with pytest.raises(ValueError, match="'Rusian'"):
        run(recognition=True, language="Rusian")
    assert heard["asr"] == 0
    run(recognition=False, language="Rusian")
    validate = transcribe.YuE2Transcribe.VALIDATE_INPUTS
    assert validate(lyrics_auto_recognition=False, language="Rusian") is True
    assert "'Rusian'" in validate(lyrics_auto_recognition=True, language="Rusian")
    assert validate(lyrics_auto_recognition=True, language="Russian, en") is True


def test_a_guess_whose_letters_are_another_languages_points_at_the_field(heard, monkeypatch):
    from yue2_comfy.asr import runtime as asr_runtime

    russian = "\u0413\u043e\u0440\u043e\u0434 \u0441\u043f\u0438\u0442 \u043f\u043e\u0434 \u0442\u0451\u043f\u043b\u044b\u043c \u0441\u043d\u0435\u0433\u043e\u043c."

    def labelled_english(*args, **kwargs):
        timed = kwargs.get("timed", args[4])
        parts = [russian if section["notes"] else "" for section in timed]
        return {"language": "English", "text": " ".join(part for part in parts if part), "parts": parts}

    monkeypatch.setattr(asr_runtime, "recognise", labelled_english)
    run(recognition=True)
    doubt = ("notice", transcribe.LANGUAGE_DOUBT.format(label="English", script="Cyrillic"))
    assert doubt in heard["said"][-1]
    run(recognition=True, language="Russian")
    assert doubt not in heard["said"][-1]


def test_the_caption_ends_with_the_language_the_words_were_heard_in(heard, monkeypatch):
    said = []

    class Caption:
        def __init__(self, node, title=None):
            pass

        def finish(self, message=None):
            said.append(message)

        def __getattr__(self, name):
            return lambda *args, **kwargs: None

    monkeypatch.setattr(transcribe, "NodeProgress", Caption)
    run(recognition=True, language="ru")
    run()
    assert said[0].endswith(", words heard in Russian") and "words heard" not in said[1]


def test_recognition_tells_the_named_language_to_the_whole_song_and_every_section(monkeypatch):
    from yue2_comfy.asr import runtime as asr_runtime

    class Audio:
        def numel(self):
            return 16000 * 30

        def __getitem__(self, cut):
            return self

    heard = []
    fake_model = types.SimpleNamespace(
        mono_16k=lambda waveform, rate: Audio(),
        token_limit=lambda seconds: 400,
        recognise=lambda net, tokenizer, audio, language="", cancelled=None, progress=None:
            heard.append(language) or {"language": language or "English", "text": "la la. la la."})
    monkeypatch.setitem(sys.modules, "yue2_comfy.asr.model", fake_model)
    monkeypatch.setattr(sys.modules["yue2_comfy.asr"], "model", fake_model, raising=False)
    monkeypatch.setattr(asr_runtime, "acquire",
                        lambda folder, device, progress=None, low_vram=False: ("net", "tokenizer"))
    monkeypatch.setattr(asr_runtime, "_RESULTS", asr_runtime.collections.OrderedDict())
    timed = [{"start": 0.0, "end": 15.0, "notes": 12}, {"start": 15.0, "end": 30.0, "notes": 9}]
    told = asr_runtime.recognise("f", "d", "samples", 44100, timed, key=("a", 1), language="Russian")
    assert heard == ["Russian", "Russian", "Russian"] and told["language"] == "Russian"
    asr_runtime.recognise("f", "d", "samples", 44100, timed, key=("a", 1), language="Russian")
    assert len(heard) == 3, "the same recording and language is answered from what was kept"
    left = asr_runtime.recognise("f", "d", "samples", 44100, timed, key=("a", 1))
    assert heard[3:] == ["", "English", "English"] and left["language"] == "English"


@pytest.fixture
def mended(heard, monkeypatch):
    """Whisper and the choice replaced too: Whisper hears "twice" where Qwen3 heard "once", and the model takes it.

    A choice is told from a layout by its system turn; ``heard["choice"]``
    answers it. Returns what Whisper and the choice were asked.
    """
    from yue2_comfy import llm
    from yue2_comfy.asr import mend, runtime as asr_runtime
    from yue2_comfy.whisper import runtime as whisper_runtime

    calls = heard
    calls.update(identified=[], whispered=[], chosen=[], windows=[{"en": -0.1, "ru": -3.0}],
                 whisper=lambda text: text.replace("once", "twice"),
                 choice=lambda messages: "<lyrics>" + messages[1]["content"].split("Recogniser B:\n", 1)[1]
                 + "</lyrics>")
    layout_run = llm.run

    def fake_run(path, messages, seed, n_ctx, device, keep_loaded=False, progress=None, settings=None, **sampling):
        if messages[0]["content"].startswith(mend.RULES):
            calls["chosen"].append((messages[1]["content"], seed, sampling))
            return calls["choice"](messages)
        return layout_run(path, messages, seed, n_ctx, device, keep_loaded, progress, settings, **sampling)

    def fake_identify(folder, device, waveform, rate, key, progress=None, cancelled=None, low_vram=False):
        calls["identified"].append(key)
        return calls["windows"]

    def fake_hear(folder, device, waveform, rate, key, code, progress=None, cancelled=None, low_vram=False):
        calls["whispered"].append(code)
        return {"text": calls["whisper"](calls["qwen_text"])}

    real_recognise = asr_runtime.recognise

    def remembered(*args, **kwargs):
        words = real_recognise(*args, **kwargs)
        calls["qwen_text"] = words["text"]
        return words

    monkeypatch.setattr(asr_runtime, "recognise", remembered)
    monkeypatch.setattr(asr_runtime, "_CHOSEN", asr_runtime.collections.OrderedDict())
    monkeypatch.setattr(llm, "run", fake_run)
    monkeypatch.setattr(download, "ensure_whisper", lambda settings, progress=None: "whisper-folder")
    monkeypatch.setattr(whisper_runtime, "identify", fake_identify)
    monkeypatch.setattr(whisper_runtime, "hear", fake_hear)
    monkeypatch.setattr(whisper_runtime, "unload", lambda: None)
    return calls


def sung(heard):
    return [section for section in heard["timed"] if section["notes"] > 0]


def test_without_the_second_hearing_whisper_is_never_asked(mended):
    lyrics = run(recognition=True, language="en")["result"][1]
    assert mended["identified"] == mended["whispered"] == mended["chosen"] == []
    assert "Sung once more" in lyrics and "twice" not in lyrics


def test_the_second_hearing_is_ignored_without_recognition(mended):
    run(recognition=False, second=True)
    assert mended["asr"] == 0 and mended["whispered"] == []


def test_a_named_language_is_told_to_whisper_and_the_choice_mends_the_words(mended):
    lyrics = run(recognition=True, language="en", second=True)["result"][1]
    assert mended["identified"] == [] and mended["whispered"] == ["en"]
    asked, seed, sampling = mended["chosen"][0]
    assert asked.startswith("The words are in English.\n\nRecogniser A:\n" + mended["qwen_text"])
    assert asked.endswith("Recogniser B:\n" + mended["qwen_text"].replace("once", "twice"))
    assert (seed, sampling["temperature"], sampling["top_k"], sampling["repetition_penalty"]) == (1, 0.3, 20, 1.0)
    assert lyrics.count("Sung twice more") == len(sung(mended)) and "once" not in lyrics
    assert mended["said"] == [[]]


def test_the_caption_counts_the_words_taken_from_whisper(mended, monkeypatch):
    said = []

    class Caption:
        def __init__(self, node, title=None):
            pass

        def finish(self, message=None):
            said.append(message)

        def __getattr__(self, name):
            return lambda *args, **kwargs: None

    monkeypatch.setattr(transcribe, "NodeProgress", Caption)
    run(recognition=True, language="en", second=True)
    run(recognition=True, language="en")
    count = len(sung(mended))
    assert said[0].endswith(", words heard in English, {} word{} from Whisper".format(count, "" if count == 1 else "s"))
    assert said[1].endswith(", words heard in English")


def test_several_languages_are_told_to_whisper_window_by_window(mended):
    run(recognition=True, language="Russian, English", second=True)
    assert mended["whispered"] == [["ru", "en"]] and mended["told"] == "Russian"
    assert mended["chosen"][0][0].startswith("The words are in Russian and English.\n\n")


def test_left_at_auto_whispers_language_stands_when_qwen_agrees(mended):
    run(recognition=True, second=True)
    assert mended["identified"] == [edits.audio_mark(b"recording", 44100)]
    assert mended["whispered"] == ["en"] and mended["told"] == "" and mended["asr"] == 1
    assert mended["said"] == [[]]


def test_left_at_auto_qwen_hears_again_in_the_language_whisper_hears(mended):
    mended["windows"] = [{"en": -3.0, "ru": -0.1}]
    run(recognition=True, second=True)
    assert mended["told"] == "Russian" and mended["asr"] == 2 and mended["whispered"] == ["ru"]
    assert ("notice", transcribe.LANGUAGE_REHEARD.format(language="Russian")) in mended["said"][0]
    assert mended["chosen"][0][0].startswith("The words are in Russian.\n\n")


def test_an_answer_longer_than_both_hearings_is_refused_and_the_words_stay(mended):
    mended["choice"] = lambda messages: "<lyrics>" + " ".join(["la"] * 400) + "</lyrics>"
    lyrics = run(recognition=True, language="en", second=True)["result"][1]
    assert "Sung once more" in lyrics and " la " not in lyrics
    assert mended["said"] == [[("notice", transcribe.MEND_REFUSED.format(why=transcribe.MEND_WHY["longer"]))]]


def test_a_choice_that_fails_leaves_the_words_as_heard_and_says_so(mended):
    def broken(messages):
        raise RuntimeError("out of memory")

    mended["choice"] = broken
    lyrics = run(recognition=True, language="en", second=True)["result"][1]
    assert "Sung once more" in lyrics
    reason = "the language model gave no answer: out of memory"
    assert mended["said"] == [[("notice", transcribe.MEND_LEFT_OUT.format(reason=reason))]]


def test_whisper_hearing_nothing_leaves_the_words_as_heard(mended):
    mended["whisper"] = lambda text: ""
    lyrics = run(recognition=True, language="en", second=True)["result"][1]
    assert "Sung once more" in lyrics and mended["chosen"] == []
    assert mended["said"] == [[("notice", transcribe.MEND_LEFT_OUT.format(reason="Whisper heard no words"))]]


def test_a_new_seed_asks_the_choice_again_and_the_same_seed_does_not(mended):
    run(recognition=True, language="en", second=True, seed=1)
    run(recognition=True, language="en", second=True, seed=1)
    run(recognition=True, language="en", second=True, seed=2)
    assert [seed for _asked, seed, _sampling in mended["chosen"]] == [1, 2]


def test_whisper_with_downloading_off_is_refused_with_the_links(mended, monkeypatch):
    def refused(settings, progress=None):
        raise FileNotFoundError("Whisper large-v3 turbo ... is not on this machine yet.")

    monkeypatch.setattr(download, "ensure_whisper", refused)
    with pytest.raises(ValueError, match="Whisper large-v3 turbo"):
        run(recognition=True, language="en", second=True)


def test_the_layout_after_a_choice_asks_for_the_same_context_so_the_model_is_loaded_once(mended, monkeypatch):
    from yue2_comfy import llm

    asked = []
    choosing = llm.run

    def counted(path, messages, seed, n_ctx, device, *args, **kwargs):
        asked.append(n_ctx)
        return choosing(path, messages, seed, n_ctx, device, *args, **kwargs)

    monkeypatch.setattr(llm, "run", counted)
    run(recognition=True, language="en", second=True)
    assert len(asked) == 2 and asked[0] == asked[1]
    chosen = asked[0]
    asked.clear()
    run(recognition=True, language="en", seed=5)
    assert len(asked) == 1 and asked[0] < chosen


def test_transcription_models_keep_edits_separate(node, monkeypatch):
    from yue2_comfy.sheetsage import refined

    monkeypatch.setattr(refined, "transcribe", lambda *args: master_result())
    marks = set()
    for selection in refined.MODELS:
        result = transcribe.YuE2Transcribe().transcribe(
            {"data": b"recording"}, "full", False, "auto", 1, transcription_model=selection)
        marks.add(result["ui"][edits.WORDS_UI][0])
    assert len(marks) == 3
    assert run()["ui"][edits.WORDS_UI][0] in marks


def test_refined_tracks_bars_without_moving_notes():
    from yue2_comfy.sheetsage import refined

    song = [{"time": 0.2, "values": {"rhythm": {}, "chord": "A:min7(9)/b3", "melody": []}}]
    refined.apply_grid(song, {"beats": [0, .3, .6], "bars": [{"start": 0, "beats": 3, "unit": 8}]})
    assert refined.adapt(song) == 1
    assert song[1] == {"time": 0.2, "values": {"chord": "A:min7/b3", "melody": []}}
    assert events.beats(song) == [[0, 1, 3, 8], [.3, 2, 3, 8], [.6, 3, 3, 8]]


def test_refined_sixteenth_beat_positions():
    from yue2_comfy.sheetsage import refined

    song = []
    refined.apply_grid(song, {"beats": [0, .1, .2], "bars": [{"start": 0, "beats": 3, "unit": 16}]})
    assert events.beats(song) == [[0, 1, 3, 16], [.1, 2, 3, 16], [.2, 3, 3, 16]]


def test_refined_repairs_a_misnumbered_opening_bar():
    from yue2_comfy.sheetsage import refined

    song = [{"time": i * .25, "values": {"rhythm": {"eighth_position": number}}}
            for i, number in enumerate([1, 2, 9, 0])]
    song[0]["values"]["rhythm"]["meter"] = [3, 8]
    song[-1]["values"]["rhythm"]["meter"] = [4, 4]
    refined.adapt(song)
    assert [row[1] for row in events.beats(song)] == [1, 2, 3, 1]
