"""YuE2 Transcribe: a recording in, a score YuE2 can sing and its lyrics out.

This is how a song is covered. SheetSage2 listens to the recording and writes
what it hears -- the vocal line, the instrumental line, beats, key, sections
and, with 'mode' at 'full', chords -- in the same two-voice score YuE2 sings
from. Wired into 'YuE2 Generate Song' with 'cot' matching the mode, the tune is
kept and the voice and instruments are whatever the style line says.

'full' and 'cot' at 'full' is the pair to cover a song with. The two modes
share one transcription, so the chords cost no listening, and a score that has
them stays closer to the recording than one that does not -- measured on one
song, half again as close. 'melody' leaves them out, which is what a tune
sung over a new harmony wants; the accompaniment then follows the style line.

'listen' decides how much of the recording is heard at a time. The transcriber
settles a window's beat once and places every note against it, so a long
window heard at the wrong tempo is wrong to its end; 'a minute at a time'
gives each minute its own hearing of the beat, at the price of a seam every
twenty seconds (see ``sheetsage.events.MINUTE``).

The lyrics output is the section tags of the transcription. With
'lyrics_auto_recognition' on, the words sung under them are recognised too:
Qwen3-ASR hears the whole recording, its words are cut into the sections (see
``asr.runtime``), and a language model breaks them into lines under a guard
that keeps the words as heard (see ``asr.layout``). Transcription and
recognition are kept per recording, so a new seed only lays the words out
again.

'language' names the language the song is sung in. Left at 'auto', the
speech model tells it, and a wrong guess can come out as a whole song
translated; named, the language is told to every pass over the song (see
``told_language`` for several, and ``languages`` for what may be written).
The node's caption ends with the language the words were heard in.

'second_hearing' hears the words a second time, with Whisper large-v3 turbo
told the same language, and the language model in 'model' writes the lyrics
from both hearings, word by word; its answer is checked before it replaces
Qwen3-ASR's words, and those words are cut into the sections the way Qwen3's
own were (see ``asr.mend``). Left at 'auto', the language is the one Whisper
hears over the whole song, and Qwen3-ASR hears the song again when its own
words say otherwise. Whisper's words, its language and the model's choice are
kept, so a new seed asks the model again and hears nothing again. The caption
then says how many words were taken from Whisper.

The score and lyrics editors sit on this node as they do on the song node, and
an edit is kept for the recording it was made on; an edit with no mark,
written before the node ever ran, is output as it is, the way the song node
sings one.

Nothing heavy is imported at module scope.
"""

from __future__ import annotations

import hashlib
import logging

from . import edits, languages
from .constants import CATEGORY, OPTIONS_TYPE, WRITER_AUTO
from .progress import Band, NodeProgress, announce, interrupted, refuse, translate_interrupt
from .sheetsage.refined import MODELS as TRANSCRIPTION_MODELS
from .staged import resolve

log = logging.getLogger(__name__)

MODE_CHOICES = ("full", "melody")
LISTEN_CHOICES = ("the whole song", "a minute at a time")
LAYOUT_TOKENS = 2048
LAYOUT_TEMPERATURE = 0.3
LAYOUT_TOP_P = 0.9

AUDIO_TOOLTIP = (
    "The recording to transcribe: a song with a singer works best. 'Load Audio' gives one.\n\n"
    "Only the first recording of a batch is used."
)
MODE_TOOLTIP = (
    "'full' writes the vocal and instrumental lines and the chords heard under them -- what "
    "a cover wants, sung with 'cot' set to 'full' so the chords are read as harmony. Measured "
    "on one song, a score with them stayed half again as close to the recording.\n\n"
    "'melody' leaves the chords out, for 'cot' set to 'melody': the tune is kept and the "
    "accompaniment follows the new style instead. Switching between the two reuses the "
    "transcription; nothing is heard again."
)
LISTEN_TOOLTIP = (
    "How much of the recording the transcriber hears at a time.\n\n"
    "'the whole song' hands it 300 seconds at once, which is what the model was built for.\n\n"
    "'a minute at a time' hands it a minute. The model decides a window's beat once and writes "
    "everything else against it, so a long window heard at the wrong tempo stays wrong, while a "
    "short one cannot carry its mistake far. Measured on eight recordings: all three with a "
    "singer came out closer to the pulse the recording really has, and the share of their sung "
    "notes landing on it went from about a quarter to about two fifths. The five instrumentals "
    "were mixed. The cost is the seams -- one every twenty seconds instead of one every hundred "
    "-- and a bar of an odd length can appear at each of them. The time is about the same.\n\n"
    "Reach for it when a cover does not sit in the beat, and compare the two scores."
)
RECOGNITION_TOOLTIP = (
    "Also recognise the words that are sung, and lay them out under the section tags, a line to a phrase.\n\n"
    "The first time, this downloads Qwen3-ASR-1.7B, a 3.8 GB speech model (Apache-2.0), into models/YuE2. "
    "The lines are laid out by the language model in 'model'; with none on this machine, the writer's "
    "own (2.55 GB) is downloaded too, as YuE2 Write Song does. "
    "Recognised words are close but not exact: read them through in 'Edit lyrics...' before singing them."
)
MODEL_TOOLTIP = (
    "The language model that breaks recognised words into lines, and with 'second_hearing' on first chooses "
    "between the two hearings. Used only with 'lyrics_auto_recognition' on; the same list as on YuE2 Write "
    "Song, and 'auto' downloads the writer's own model (2.55 GB) when the machine has none. A section whose "
    "words it changes is broken into lines at its punctuation instead."
)
SEED_TOOLTIP = (
    "Changes only how the recognised words are broken into lines. The transcription and the words "
    "are the same whatever the seed, and a new seed does not listen to the recording again."
)
SCORE_EDIT_TOOLTIP = (
    "The edited score kept on this node. Empty at first, which means every run writes the "
    "transcription.\n\n'Edit score...' fills it after a run. The edit belongs to the recording "
    "and the mode it was made for: with another recording the node transcribes anew and says so. "
    "A score pasted before any run carries no recording and is output as it is."
)
LANGUAGE_TOOLTIP = (
    "The language the song is sung in, in English or as a code: 'Russian' or 'ru'. Several are separated by "
    "commas. Used only with 'lyrics_auto_recognition' on.\n\n"
    "'auto' lets the speech model tell, and it can be wrong: a song it takes for another language may come "
    "out translated. Name the language when the recognised words are not in it."
)
SECOND_HEARING_TOOLTIP = (
    "Hear the words a second time, with Whisper, and let the language model in 'model' take each word from "
    "whichever hearing makes sense. Used only with 'lyrics_auto_recognition' on.\n\n"
    "The first time, this downloads Whisper large-v3 turbo, a 1.6 GB speech model (MIT), into models/YuE2. "
    "The larger the model in 'model', the more words it mends; 'Model list...' shows what there is to choose."
)
LYRICS_EDIT_TOOLTIP = (
    "The edited lyrics kept on this node. Empty at first, which means the lyrics output is the "
    "section tags of the transcription, with the recognised words under them when "
    "'lyrics_auto_recognition' is on.\n\n'Edit lyrics...' fills it. An edit belongs to the "
    "recording it was written for; lyrics written before any run are output as they are."
)

OTHER_TRACK_SCORE = (
    "The edited score on this node was made for another recording, 'mode', 'transcription_model' "
    "or 'listen'. This recording was transcribed anew. Open "
    "'Edit score...' to edit the new score, or press 'Reset score'."
)
OTHER_TRACK_LYRICS = (
    "The edited lyrics on this node were written for another recording, so this recording's "
    "own lyrics are given instead."
)
NO_SCORE = (
    "SheetSage2 listened to the recording but could not write a score from it: {reason}. "
    "That usually means it found no steady beat or no key -- a spoken or unpitched track, "
    "or one much shorter than a bar."
)
NO_WORDS = "No sung words were heard in this recording, so the lyrics are the section tags alone."
LAYOUT_FAILED = (
    "The language model could not lay the words out ({reason}), so they were broken into lines "
    "at their punctuation."
)
LAYOUT_CHANGED = (
    "The language model changed words in {changed} of {total} sections; those were broken into "
    "lines at their punctuation instead, with the words as heard."
)
BATCH_NOTE = "The audio input holds {count} recordings; only the first is transcribed."
MELODY_ONLY = (
    "'mode' is 'melody', so the chords heard in this recording are left out of the score. "
    "A cover sung from it keeps the tune and takes its harmony from the style line, which "
    "is what that mode is for. To keep the recording's own chords instead, set 'mode' to "
    "'full' and 'cot' to 'full' in YuE2 Options: it costs no listening, because both modes "
    "are written from the same transcription, and on one song measured that way the score "
    "stayed half again as close to the recording."
)
CUT_SHORT = (
    "SheetSage2 ran out of room in {parts} of the recording's {total} parts: it writes at most {tokens} "
    "tokens for a part, and those filled before the part's end, so the last seconds of them may be "
    "missing from the score."
)
TEMPO_HEARD = (
    "The score is written at {written} BPM, and the beat of this recording measures about "
    "{heard} BPM. Notes are placed on the beat the transcriber decided, so a gap that wide "
    "means their rhythm is not the recording's, and a song sung from this score will not sit "
    "in the beat. Its melody, chords and sections are still worth having. Set 'listen' to "
    "'a minute at a time': the beat is then heard afresh every minute, and on the recording "
    "this was measured on that wrote the tempo the recording actually has."
)
TEMPO_HEARD_MINUTE = (
    "The score is written at {written} BPM, and the beat of this recording measures about "
    "{heard} BPM. Notes are placed on the beat the transcriber decided, so a gap that wide "
    "means their rhythm is not the recording's, and a song sung from this score will not sit "
    "in the beat. Its melody, chords and sections are still worth having. This recording was "
    "already heard a minute at a time, which is the shortest window there is here, so its "
    "beat is beyond the transcriber."
)
LANGUAGE_DOUBT = (
    "The speech model took the song for {label}, yet wrote its words in {script} letters. If the song is not "
    "sung in {label}, write its language in 'language' and run the node again."
)
LANGUAGE_UNKNOWN = (
    "Qwen3-ASR does not know {name}, so it told the language itself and heard the song as {label}."
)
LANGUAGE_REHEARD = (
    "Whisper hears {language} in this song, and the words Qwen3-ASR wrote did not look like it, so Qwen3-ASR "
    "heard them again in {language}. If the song is sung in another language, write it in 'language'."
)
MEND_REFUSED = (
    "The language model's choice between the two hearings {why}, so the words are Qwen3-ASR's."
)
MEND_WHY = {
    "empty": "came back empty",
    "longer": "came out longer than either hearing",
    "shorter": "left out words both hearings have",
    "novel": "held too many words neither hearing has",
}
MEND_LEFT_OUT = "The second hearing was left out ({reason}), so the words are Qwen3-ASR's."
CANNOT_HEAR = "SheetSage2 could not transcribe this recording: {reason}."
CANNOT_RECOGNISE = "Qwen3-ASR could not hear this recording: {reason}."
WRITER_FETCHED = (
    "No language model was on this machine to lay the words out in lines, so the writer's own, "
    "{name} ({size}), is downloaded into the ComfyUI models folder, as YuE2 Write Song does on first use."
)


def track_of(audio) -> dict:
    """The first recording of a ComfyUI AUDIO value: samples, rate, how many there were, and its mark.

    The mark is taken from the samples as float32 and dropped with them: an
    hour of stereo is a gigabyte, not something to hold for the run.
    """
    if not isinstance(audio, dict) or "waveform" not in audio or "sample_rate" not in audio:
        raise ValueError("the audio input is not audio: connect 'Load Audio' or another audio output")
    batch = audio["waveform"]
    samples = batch[0] if batch.dim() == 3 else batch
    rate = int(audio["sample_rate"])
    mark = edits.audio_mark(samples.detach().float().cpu().contiguous().numpy(), rate)
    return {"samples": samples, "rate": rate, "count": int(batch.shape[0]) if batch.dim() == 3 else 1,
            "mark": mark, "seconds": samples.shape[-1] / float(rate)}


def _sections(score: str) -> list:
    from .sheetsage import sections

    try:
        return sections.sections(score)
    except ValueError:
        return []


def _written_tempo(score: str):
    """The BPM of a freshly written score, from the header line the dialect fixes."""
    import re

    from . import notation

    lines = (score or "").strip().splitlines()
    if len(lines) <= notation.TEMPO_LINE:
        return None
    found = re.fullmatch(r"Q:1/4=([1-9][0-9]*)", lines[notation.TEMPO_LINE])
    return int(found.group(1)) if found else None


def _listening(choice: str) -> tuple:
    """How many seconds the transcriber hears at a time, and whether a window continues the one before it.

    A window still continues the one before it in both. Measured against
    letting every minute start from nothing: continuing came as close to the
    recording's beat, usually wrote fewer bars of an odd length, and cost half
    the time, because a window handed its overlap has that much less to decode.
    """
    from .sheetsage import events, vocab

    if choice == LISTEN_CHOICES[1]:
        return events.MINUTE, True
    return vocab.WINDOW_SECONDS, True


def _listen_mark(choice: str):
    """What the way of listening adds to a score's mark: nothing at all when it is the usual one.

    A score edited before there was a choice carries a mark made of the
    recording and the mode alone, and it has to go on matching.
    """
    return None if choice == LISTEN_CHOICES[0] else choice


def told_language(named) -> str:
    """The one language Qwen3-ASR is told for the languages the field names, or "" to let it tell.

    One language is told as it is, when the model knows it. Of several, the
    first one it knows that is not English is told, and English only when it
    is the only one: told English, the model writes every other language as an
    English translation, while told another language it still writes the
    English it hears in English. Measured on 2026-10-01 on three songs the pack
    sang in Russian and English (WER, auto -> told Russian): Russian verses
    with an English chorus 0.557 -> 0.076, Russian and English lines taking
    turns 0.611 -> 0.028. English verses with a Russian chorus stayed
    translated either way (0.633 -> 0.608), and hearing each section on its own
    in its language mended that song but broke the lines taking turns (0.458),
    so it is not done.
    """
    known = [languages.qwen_name(name) for name in named if languages.qwen_name(name)]
    if len(named) == 1:
        return known[0] if known else ""
    others = [name for name in known if name != "English"]
    return others[0] if others else ""


def _language_findings(named, told: str, words: dict) -> list:
    """What the node says about the language the words were heard in.

    Named but unknown to the speech model, the language was its own guess,
    and the node says so. Left to it, a guess whose letters are not the ones
    the words came out in -- "English" over Cyrillic words -- is a sign the
    song is in another language, and the node points at the field.
    """
    label = words.get("language") or ""
    if named and not told:
        unknown = ", ".join(name for name in named if not languages.qwen_name(name))
        return [("notice", LANGUAGE_UNKNOWN.format(name=unknown, label=label or "no language"))]
    if named:
        return []
    expected = languages.script_of_language(languages.known(label)) if label else ""
    written = languages.script_of(words.get("text", ""))
    if expected and written and expected != written:
        return [("notice", LANGUAGE_DOUBT.format(label=label, script=written))]
    return []


def _beat_findings(track, score: str, listen: str = LISTEN_CHOICES[0]) -> list:
    """A warning when the pulse of the recording is not the one the score was written on.

    The transcriber decides the beat and everything else it writes hangs off
    that decision, so this is the one number worth checking against the audio
    itself. See ``sheetsage.beat`` for what was measured.
    """
    from .sheetsage import beat

    written = _written_tempo(score)
    if not written:
        return []
    found = beat.disagreement(track["samples"], track["rate"], written)
    if found is None:
        return []
    log.info("[yue2_comfy.transcribe] the score says %s BPM, the recording measures %s",
             written, found[0])
    said = TEMPO_HEARD_MINUTE if listen == LISTEN_CHOICES[1] else TEMPO_HEARD
    return [("warn", said.format(written=written, heard=found[0]))]


class YuE2Transcribe:
    """A recording in, a cover-ready score and its lyrics out."""

    DESCRIPTION = (
        "Listens to a recording and writes it down as a score YuE2 can sing -- the vocal and "
        "instrumental lines, and with 'full' the chords under them -- so the song can be covered "
        "in another style. Wire 'score_abc' into YuE2 Generate Song and set 'cot' to the same "
        "word as 'mode', and write the words under the section tags on 'lyrics', or turn on "
        "'lyrics_auto_recognition' to have them recognised.\n\n"
        "First use downloads SheetSage2 (1.29 GiB) or Refined (2.76 GiB), both under "
        "CC BY-NC 4.0. Recognising the words downloads Qwen3-ASR-1.7B "
        "(3.8 GB, Apache-2.0) the first time it is turned on, and hearing them a second time Whisper "
        "large-v3 turbo (1.6 GB, MIT)."
    )
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        from . import llm

        return {
            "required": {
                "audio": ("AUDIO", {"tooltip": AUDIO_TOOLTIP}),
                "mode": (list(MODE_CHOICES), {"default": MODE_CHOICES[0], "tooltip": MODE_TOOLTIP}),
                "lyrics_auto_recognition": ("BOOLEAN", {"default": False, "tooltip": RECOGNITION_TOOLTIP}),
                "model": (llm.choices(), {"tooltip": MODEL_TOOLTIP}),
                "seed": ("INT", {"default": 831001, "min": 0, "max": (1 << 63) - 1,
                                 "control_after_generate": "fixed", "tooltip": SEED_TOOLTIP}),
            },
            "optional": {
                "options": (OPTIONS_TYPE,),
                "score_abc": ("STRING", {"multiline": True, "default": "", "tooltip": SCORE_EDIT_TOOLTIP}),
                "lyrics": ("STRING", {"multiline": True, "default": "", "tooltip": LYRICS_EDIT_TOOLTIP}),
                "listen": (list(LISTEN_CHOICES), {"default": LISTEN_CHOICES[0], "tooltip": LISTEN_TOOLTIP}),
                "language": ("STRING", {"default": languages.AUTO, "tooltip": LANGUAGE_TOOLTIP}),
                "second_hearing": ("BOOLEAN", {"default": False, "tooltip": SECOND_HEARING_TOOLTIP}),
                "transcription_model": (list(TRANSCRIPTION_MODELS), {
                    "default": TRANSCRIPTION_MODELS[0],
                    "tooltip": "SheetSage2 (1.29 GiB) or Refined (2.76 GiB). HeadBeats places the notes "
                               "on a separate beat grid for changing meters. This selects the music reader, "
                               "independently of the language model used for lyrics.",
                }),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("score_abc", "lyrics")
    FUNCTION = "transcribe"
    CATEGORY = CATEGORY

    @classmethod
    def VALIDATE_INPUTS(cls, model=WRITER_AUTO, lyrics_auto_recognition=False, language=languages.AUTO):
        """The model and the language are checked only when the words are recognised, the only time they are used.

        ComfyUI checks a list widget against its list unless this names the
        input; see ``YuE2WriteSong.VALIDATE_INPUTS`` for why a choice the list
        no longer shows can still run. With recognition off neither is used,
        so a stale choice or a misspelt language does not stop the
        transcription.
        """
        from . import llm

        if lyrics_auto_recognition is not True:
            return True
        try:
            languages.parse(language)
        except ValueError as error:
            return str(error)
        return llm.known(model) or True

    def transcribe(self, audio, mode, lyrics_auto_recognition, model, seed, options=None,
                   score_abc="", lyrics="", listen=LISTEN_CHOICES[0], language=languages.AUTO, second_hearing=False,
                   unique_id=None, transcription_model=TRANSCRIPTION_MODELS[0]):
        progress = NodeProgress(unique_id, title="YuE2 Transcribe")
        if transcription_model not in TRANSCRIPTION_MODELS:
            refuse(unique_id, "Unknown transcription_model.")
        settings = resolve(options)
        if mode not in MODE_CHOICES:
            refuse(unique_id, "'mode' must be one of {}.".format(", ".join(MODE_CHOICES)))
        if listen not in LISTEN_CHOICES:
            refuse(unique_id, "'listen' must be one of {}.".format(", ".join(LISTEN_CHOICES)))
        named = ()
        if lyrics_auto_recognition:
            try:
                named = languages.parse(language)
            except ValueError as error:
                refuse(unique_id, str(error))
        try:
            track = track_of(audio)
        except (ValueError, AttributeError, TypeError) as error:
            refuse(unique_id, str(error))
        findings = []
        if mode == "melody":
            findings.append(("notice", MELODY_ONLY))
        if track["count"] > 1:
            findings.append(("notice", BATCH_NOTE.format(count=track["count"])))
        recording = track["mark"]
        method = _listen_mark(listen)
        if transcription_model != TRANSCRIPTION_MODELS[0]:
            method = transcription_model + "/" + listen
        score_mark = edits.track_mark(recording, mode, method)

        kept = edits.read(score_abc)
        keep_score = bool(kept.score) and kept.words in (None, score_mark)
        heard = None
        if not keep_score or lyrics_auto_recognition:
            band = Band(progress, 0.0, 0.35 if second_hearing else 0.4) if lyrics_auto_recognition else progress
            heard = self._heard(track, recording, settings, band, unique_id, listen, transcription_model)
            if heard.get("simplified") and mode == "full" and not keep_score:
                findings.append(("notice", "Simplified {} chord labels for the YuE2 score format."
                                 .format(heard["simplified"])))
            if heard.get("cut_short"):
                from .sheetsage import vocab

                findings.append(("notice", CUT_SHORT.format(parts=len(heard["cut_short"]), total=len(heard["windows"]),
                                                            tokens=vocab.MAX_TOKENS)))
        written = None
        if keep_score:
            score = kept.score
        else:
            if kept.score:
                findings.append(("warn", OTHER_TRACK_SCORE))
            written = self._written(heard, mode, unique_id)
            score = written
            findings.extend(_beat_findings(track, written, listen))

        from .sheetsage import sections

        found = _sections(score)
        own = sections.skeleton(found)
        heard_in = ""
        taken = None
        if lyrics_auto_recognition:
            recognised, heard_in, taken = self._recognised(track, recording, heard, settings, model, seed, progress,
                                                           unique_id, findings, named, bool(second_hearing))
            own = recognised or own
        kept_lyrics = edits.read(lyrics)
        if kept_lyrics.score and kept_lyrics.words in (None, recording):
            words_out = kept_lyrics.score
        else:
            if kept_lyrics.score:
                findings.append(("warn", OTHER_TRACK_LYRICS))
            words_out = own
        announce(unique_id, findings)
        ui = {edits.WORDS_UI: [score_mark], edits.TRACK_UI: [recording], edits.LYRICS_UI: [own],
              edits.MARKS_UI: [{chosen: edits.track_mark(recording, chosen, method)
                                for chosen in MODE_CHOICES}]}
        if written is not None:
            ui[edits.SCORE_UI] = [written]
        summary = "{} sections, {:.0f} seconds".format(len(found), track["seconds"])
        if heard_in:
            summary += ", words heard in {}".format(heard_in)
        if taken is not None:
            summary += ", {} {} from Whisper".format(taken, "word" if taken == 1 else "words")
        progress.finish(summary)
        return {"ui": ui, "result": (score, words_out)}

    def _heard(self, track, recording, settings, progress, unique_id, listen, transcription_model) -> dict:
        """SheetSage2's transcription of the recording, from the cache when it has been heard before."""
        from . import devices, download
        from .sheetsage import runtime

        try:
            settings["device"] = devices.validate(settings["device"])
        except (ValueError, RuntimeError) as error:
            refuse(unique_id, str(error))
        length, carry = _listening(listen)
        try:
            if transcription_model != TRANSCRIPTION_MODELS[0]:
                from .sheetsage import refined

                return refined.transcribe(track, recording, settings, devices.resolve(settings["device"]),
                                          transcription_model, length, progress, interrupted)
            path = download.ensure_sheetsage(settings, progress)
            return runtime.transcribe(path, devices.resolve(settings["device"]), track["samples"],
                                      track["rate"], key=(recording, runtime.stamp(path)),
                                      length=length, carry=carry,
                                      progress=progress, cancelled=interrupted)
        except (FileNotFoundError, download.DownloadError) as error:
            refuse(unique_id, str(error))
        except InterruptedError:
            translate_interrupt()
            raise
        except ValueError as error:
            refuse(unique_id, CANNOT_HEAR.format(reason=str(error).rstrip(".")))
        finally:
            if not settings["keep_model_loaded"]:
                runtime.unload()

    def _written(self, heard, mode, unique_id) -> str:
        from .sheetsage import abc_rebuild, events

        try:
            return abc_rebuild.build(events.score_rows(heard["events"], heard["seconds"]),
                                     melody_only=(mode == "melody"))
        except ValueError as error:
            refuse(unique_id, NO_SCORE.format(reason=str(error).rstrip(".")))

    def _recognised(self, track, recording, heard, settings, model, seed, progress, unique_id, findings,
                    named=(), second=False) -> tuple:
        """The recognised words laid out under the section tags ("" when none were heard), their language, and the words taken from Whisper.

        ``named`` is what the 'language' field names (``languages.parse``);
        the speech model is told the one ``told_language`` picks from it.
        With ``second`` the words are heard a second time and mended
        (``_second_hearing``); the last value is then how many words the
        mending took from Whisper, and None when it did not run or its answer
        was refused.
        """
        from . import download
        from .sheetsage import events, sections

        try:
            timed = sections.timed(events.score_rows(heard["events"], heard["seconds"]), heard["seconds"])
        except ValueError:
            timed = [{"label": "", "tag": "Verse", "start": 0.0, "end": float(heard["seconds"]), "notes": 1}]
        if second:
            hearing, naming, listening, choosing, laying = (
                Band(progress, 0.35, 0.6), Band(progress, 0.6, 0.62), Band(progress, 0.62, 0.7),
                Band(progress, 0.7, 0.85), Band(progress, 0.85, 1.0))
        else:
            hearing, laying = Band(progress, 0.4, 0.8), Band(progress, 0.8, 1.0)
        try:
            folder = download.ensure_asr(settings, hearing)
        except (FileNotFoundError, download.DownloadError) as error:
            refuse(unique_id, str(error))
        told = told_language(named)
        words = self._words(folder, track, recording, timed, settings, hearing, unique_id, told)
        if not any(part.strip() for part in words["parts"]):
            findings.append(("notice", NO_WORDS))
            return "", words.get("language") or "", None
        parts, taken, context = words["parts"], None, 0
        if second:
            words, parts, taken, context = self._second_hearing(track, recording, timed, folder, words, named, model, seed,
                                                       settings, (hearing, naming, listening, choosing), unique_id,
                                                       findings)
        language = words.get("language") or ""
        pieces = [{"tag": section["tag"], "text": part} for section, part in zip(timed, parts)]
        wanted = sum(1 for piece in pieces if piece["text"].strip())
        findings.extend(_language_findings(named, told, words))
        answer = self._layout(pieces, language, model, seed, settings, laying, findings, context)
        from .asr import layout

        lyrics, kept = layout.lay_out(pieces, answer)
        if answer and kept < wanted:
            findings.append(("notice", LAYOUT_CHANGED.format(changed=wanted - kept, total=wanted)))
        return lyrics, language, taken

    def _words(self, folder, track, recording, timed, settings, progress, unique_id, told) -> dict:
        """Qwen3-ASR's words for the recording, told ``told`` ("" lets it tell), from the cache when heard before."""
        from . import devices
        from .asr import runtime as asr_runtime

        try:
            return asr_runtime.recognise(folder, devices.resolve(settings["device"]), track["samples"],
                                         track["rate"], timed, key=(recording, asr_runtime.stamp(folder)),
                                         progress=progress, cancelled=interrupted,
                                         low_vram=bool(settings.get("low_vram")), language=told)
        except InterruptedError:
            translate_interrupt()
            raise
        except ValueError as error:
            refuse(unique_id, CANNOT_RECOGNISE.format(reason=str(error).rstrip(".")))
        finally:
            if not settings["keep_model_loaded"]:
                asr_runtime.unload()

    def _second_hearing(self, track, recording, timed, folder, words, named, model, seed, settings, bands,
                        unique_id, findings) -> tuple:
        """``(words, parts, taken, context)``: Qwen3-ASR's words and their sections, mended with Whisper's where the model takes them.

        The language is the field's; left at 'auto', it is Whisper's over the
        whole song (``asr.mend.language_plan``), and Qwen3-ASR hears the song
        again in it when its words say otherwise -- those words are returned
        then, mended or not. Several languages are told to Whisper window by
        window, the likelier of them in each: on three songs the pack sang in
        Russian and English, that heard two of them best of the ways tried.
        ``taken`` is None when the mending did not run or its answer was
        refused; the node says why. ``context`` is the context the language
        model was loaded with to choose, 0 when it was not asked: the layout
        asks for at least as much, so the model is not loaded twice. Whisper
        leaves the card at the end unless 'keep_model_loaded' keeps it.
        """
        from . import download
        from .whisper import runtime as whisper_runtime

        try:
            whisper_folder = download.ensure_whisper(settings, bands[2])
        except (FileNotFoundError, download.DownloadError) as error:
            refuse(unique_id, str(error))
        try:
            return self._mended(track, recording, timed, folder, whisper_folder, words, named, model, seed, settings,
                                bands, unique_id, findings)
        finally:
            if not settings["keep_model_loaded"]:
                whisper_runtime.unload()

    def _mended(self, track, recording, timed, folder, whisper_folder, words, named, model, seed, settings, bands,
                unique_id, findings) -> tuple:
        """The second hearing between fetching Whisper and letting it go: see ``_second_hearing``."""
        from . import devices
        from .asr import mend, runtime as asr_runtime
        from .whisper import runtime as whisper_runtime

        hearing, naming, listening, choosing = bands
        device = devices.resolve(settings["device"])
        low_vram = bool(settings.get("low_vram"))
        unchanged = (words, words["parts"], None, 0)
        if named:
            codes = [languages.whisper_code(name) for name in named]
            language = mend.spoken(named)
        else:
            windows = self._whispered(lambda: whisper_runtime.identify(
                whisper_folder, device, track["samples"], track["rate"], recording, progress=naming,
                cancelled=interrupted, low_vram=low_vram), findings)
            if windows is None:
                return unchanged
            language, again = mend.language_plan(words, windows)
            if not language:
                findings.append(("notice", MEND_LEFT_OUT.format(reason="no language to hear the song in")))
                return unchanged
            if again:
                findings.append(("notice", LANGUAGE_REHEARD.format(language=language)))
                words = self._words(folder, track, recording, timed, settings, hearing, unique_id, language)
                unchanged = (words, words["parts"], None, 0)
            codes = [languages.whisper_code(language)]
        second = self._whispered(lambda: whisper_runtime.hear(
            whisper_folder, device, track["samples"], track["rate"], recording, codes[0] if len(codes) == 1 else codes,
            progress=listening, cancelled=interrupted, low_vram=low_vram), findings)
        if second is None:
            return unchanged
        if not second.get("text", "").strip():
            findings.append(("notice", MEND_LEFT_OUT.format(reason="Whisper heard no words")))
            return unchanged
        answer, context = self._choice(language, words["text"], second["text"], model, seed, settings, choosing,
                                       findings)
        if answer is None:
            return unchanged
        verdict = mend.judged(words["text"], second["text"], answer)
        if verdict["refused"]:
            findings.append(("notice", MEND_REFUSED.format(why=MEND_WHY[verdict["refused"]])))
            return words, words["parts"], None, context
        return words, asr_runtime.split(words, verdict["text"], timed), verdict["taken"], context

    def _whispered(self, hear, findings):
        """``hear()``'s answer; None, with a notice, when Whisper could not hear the recording."""
        try:
            return hear()
        except InterruptedError:
            translate_interrupt()
            raise
        except ValueError as error:
            findings.append(("notice", MEND_LEFT_OUT.format(reason="Whisper could not hear the recording: "
                                                            + str(error).rstrip("."))))
            return None

    def _choice(self, language, first, second, model, seed, settings, progress, findings):
        """``(lyrics, context)``: what the language model writes from both hearings, and the context it was loaded with.

        The answer is kept per hearings, model and seed; it is None, with a
        notice, when the model fails. The model stays loaded for the layout
        that follows.
        """
        from . import llm, writer
        from .asr import mend, runtime as asr_runtime

        chat = mend.messages(language, first, second)
        context = writer.context_needed(chat, mend.ANSWER_TOKENS)
        _writer_notice(model, settings, findings)
        try:
            path = llm.resolve(model, settings, progress)
            digest = hashlib.sha256(repr(chat).encode("utf-8")).hexdigest()
            progress.ratio(0.0, "Choosing between the two hearings")
            return mend.answer_of(asr_runtime.chosen(
                (digest, path, int(seed)),
                lambda: llm.run(path, chat, int(seed), context, settings["device"], keep_loaded=True,
                                progress=progress, settings=settings, greedy=False,
                                max_new_tokens=mend.ANSWER_TOKENS, temperature=mend.TEMPERATURE, top_p=mend.TOP_P,
                                top_k=mend.TOP_K, repetition_penalty=mend.REPEAT_PENALTY))), context
        except Exception as error:
            log.warning("[yue2_comfy] choosing between the two hearings failed", exc_info=True)
            findings.append(("notice", MEND_LEFT_OUT.format(reason="the language model gave no answer: "
                                                            + _reason(error))))
            return None, 0

    def _layout(self, pieces, language, model, seed, settings, progress, findings, context=0) -> str:
        """The language model's answer for these words, kept per words, model, seed and context; "" when there is none.

        ``context`` is a context the model was just loaded with, to choose
        between two hearings: a smaller one than that is not asked for, so
        the loaded model serves the layout too. The context joins the key,
        since the same words in another context may come back laid out a
        little differently.
        """
        from . import llm, writer
        from .asr import layout, runtime as asr_runtime

        chat = layout.messages(pieces, language)
        size = max(writer.context_needed(chat, LAYOUT_TOKENS), int(context or 0))
        _writer_notice(model, settings, findings)
        try:
            path = llm.resolve(model, settings, progress)
            digest = hashlib.sha256(repr(chat).encode("utf-8")).hexdigest()
            progress.ratio(0.0, "Laying the words out in lines")
            return asr_runtime.laid_out(
                (digest, path, int(seed), size),
                lambda: llm.run(path, chat, int(seed), size,
                                settings["device"], keep_loaded=True, progress=progress, settings=settings,
                                greedy=False, max_new_tokens=LAYOUT_TOKENS, temperature=LAYOUT_TEMPERATURE,
                                top_p=LAYOUT_TOP_P))
        except Exception as error:
            log.warning("[yue2_comfy] laying the recognised words out failed", exc_info=True)
            findings.append(("notice", LAYOUT_FAILED.format(reason=_reason(error))))
            return ""
        finally:
            if not settings["keep_model_loaded"]:
                llm.unload()


def _reason(error) -> str:
    """An error's first line, short enough for a notice, or its type when it says nothing."""
    text = str(error).strip()
    return text.splitlines()[0][:200] if text else type(error).__name__


def _writer_notice(model, settings, findings) -> None:
    """The notice that the writer's own model is being downloaded, once, when 'auto' finds no model on the machine."""
    from . import download, llm
    from .constants import WRITER_BYTES, WRITER_NAME

    if (model or llm.WRITER_AUTO).strip() != llm.WRITER_AUTO or llm.catalogue() \
            or settings.get("download", "auto") == "off":
        return
    notice = ("notice", WRITER_FETCHED.format(name=WRITER_NAME, size=download.human_size(WRITER_BYTES)))
    if notice not in findings:
        findings.append(notice)


TRANSCRIBE_CLASSES = {"YuE2Transcribe": YuE2Transcribe}
TRANSCRIBE_NAMES = {"YuE2Transcribe": "YuE2 Transcribe"}
