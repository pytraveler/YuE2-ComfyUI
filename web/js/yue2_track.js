import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { buttonRow, confirmed, element, frame, installStyle, panelWidget, setWidgetValue,
    showWidget, sourceOf, widgetNamed } from "./yue2_controls.js";
import * as list from "./yue2_editlist.js";
import { openSongs } from "./yue2_songs.js";
import { openScoreFor } from "./yue2_score.js";
import * as roll from "./yue2_roll.js";
import { parseLyrics } from "./yue2_sheet.js";
import { loraEditor } from "./yue2_lora.js";

const NODE = "YuE2EditTrack";
const EDITS = "edits";
const TAKES = "takes";
const SONG = "song_key";
const AUDIO_IN = "audio";
const USE_AUDIO = "use_audio";
const TRACK_UI = "yue2_edit_track";
const AUDIO_UI = "audio";
const SUMMARY = "yue2_track_summary";
const BUTTONS = "yue2_track_buttons";
const TRACK_EVENT = "yue2-track-drawn";
const STYLE_ID = "yue2-track-style";

const EDIT_LABEL = "Edit track\u2026";
const EDIT_TOOLTIP =
    "Open the track: the song's wave, its bars and its sections. Select a stretch and sing it "
    + "again or take it out. The node runs when you press Render inside.";
const SONGS_LABEL = "Saved songs\u2026";
const SONGS_TOOLTIP =
    "Open a song this install has already sung, without singing it again. Everything an edit "
    + "needs was remembered when it was sung, so it comes back in a second or two -- which is "
    + "what a workflow opened after a restart is for. The song opened is drawn straight away: "
    + "this node is run alone, and the track is waiting inside. While a song is joined to "
    + "'audio', opening one here switches 'audio' off.";

const RESET_LABEL = "Reset track";
const RESET_TOOLTIP =
    "Throw away every edit on this node. The next run hands the song on as it came in; the takes "
    + "already sung stay in memory, so putting an edit back costs nothing.";

const SWITCH_BOX = 14;
const SWITCH_GAP = 12;
const SWITCH_REACH = 3;
const SWITCH_INSET = 22;
const SWITCH_ON = "#4A9D5B";
const SWITCH_OFF = "#2B2B2B";
const SWITCH_EDGE = "#6A6A6A";
const SWITCH_TICK = "#FFFFFF";
const SWITCH_DIM = 0.35;

const AUDIO_OFF = "'audio' off";

const SUMMARY_H = 50;
const STRIP_H = 20;
const RULER_H = 16;
const WAVE_LEAST = 90;
const WORDS_KEY = "yue2.track.words";
const WORDS_W = 230;
const WORDS_LEAST = 120;
const LEFT_LEAST = 360;
const MIN_BAR_PX = 6;
const MIN_BEAT_PX = 8;
const BAR_NUMBER_PX = 30;
const DRAG_PX = 3;
const GRAB_PX = 5;
const RUN_UP_SECONDS = 3.0;
const STUCK_MS = 3500;
const SOUND_ROUTE = "/yue2/sound";
const SOUND_SUBFOLDER = "yue2_edit";
const PLAYERS_KEPT = 5;
const ZOOM_STEP = 1.25;
const SHORTEST_VIEW = 2.0;
const TIME_STEPS = [1, 2, 5, 10, 15, 30, 60, 120, 300];
const LABEL_PX = 56;

const SECTION_COLORS = [
    ["pre", "#9B7FD1"], ["intro", "#8C96A3"], ["verse", "#4E98C4"], ["chorus", "#D19A3F"],
    ["hook", "#D9774B"], ["bridge", "#4FA37A"], ["outro", "#7C8FA6"], ["solo", "#C98B5B"],
    ["inter", "#5FA3A3"], ["inst", "#5FA3A3"],
];

const SKIN = {
    back: "#243035",
    wave: "#5C8FA8",
    body: "#9FD2EE",
    bar: "#35464E",
    beat: "#2C3A41",
    seam: "#5E7885",
    strip: "#1C2529",
    ruler: "#1C2529",
    rulerText: "#AFC3CC",
    rulerTick: "#3B4A51",
    pick: "rgba(59, 125, 216, 0.30)",
    pickEdge: "#7FB2F0",
    made: "rgba(240, 176, 88, 0.16)",
    madeEdge: "#F0B058",
    stale: "rgba(190, 190, 190, 0.10)",
    staleEdge: "#8B949B",
    swapped: "rgba(176, 140, 230, 0.28)",
    swappedEdge: "#A88CDC",
    playhead: "#F5A623",
    sung: "rgba(255, 255, 255, 0.35)",
    said: "rgba(126, 211, 148, 0.20)",
    saidEdge: "#7ED394",
    lifted: "rgba(10, 14, 16, 0.55)",
    drop: "#FFD24A",
};

const WAITING = "Press Render to hear it.";

const BY_ITSELF = "The blue button under the track does it.";

const BEFORE = -1;

const WAS_NAME = "As it was";

const WAS_WHY =
    "The song as it stood before this edit. Choosing it draws and plays the song without the "
    + "edit, in place, so a take can be heard against what it replaced. Nothing is sung for it.";

const WAS_SAID =
    "Nothing is sung: the edit comes off the list, and the song this node hands on is the one "
    + "on the track now. The takes already sung stay sung, so putting the edit back is free.";

const NEXT_DROP = "Drop this edit";

const DROP_WHY =
    "Takes the last edit off the list and runs this node alone, so the song it hands on is the "
    + "one on the track.";

const NEXT_RETAKE = "Sing it";
const WORDS_SHORT = 26;

const WORDS_TALL = 190;

const NEXT_WORDS = "Sing these words";
const NEXT_NOTES = "Sing these notes";
const NEXT_CUT = "Cut it";
const NEXT_CHOOSE = "Keep this take";
const NEXT_CATCHUP = "Catch up";
const NEXT_OPEN = "Open the song";

const RUN_WHY =
    "Runs this node alone, without the rest of the graph. The bar above follows it and Cancel "
    + "stops it between stages. It is the same as Render.";

const OPEN_SAID =
    "Nothing is drawn yet. Opening the song brings its sound back from what was remembered of "
    + "it, which is a second or two, and draws its bars and its words.";

const CATCHUP_SAID =
    "The track was drawn from a list this node no longer has. Running it again draws what the "
    + "list says now; nothing already sung is sung twice.";

const KEPT_ELSEWHERE =
    "The track above plays this take, but the song this node hands on still carries the one it "
    + "kept. Keeping it costs no singing -- the take is already sung.";

const SUNG_ONCE = "Takes already sung in this session come back without being sung again.";

const WORDS_HOW =
    "Click a line to write other words for it; shift-click another to take them both. The tune "
    + "does not change -- the model sings it with these words instead.";

const WORDS_HEARD =
    "Where that line is sung is found by hearing the song once, and the model runs into it from "
    + "the last word of the line before, as a singer would.";

const WORDS_SMART =
    "Smart Replace checks where the changed words are sung. If the timing is unclear, "
    + "select the phrase on the waveform. Inserting or deleting words uses the whole line.";

const WORDS_PICKED =
    "The stretch selected on the track is what is sung again, and these are the words it sings.";

function keptWordsWidth() {
    try {
        const kept = Number(window.localStorage.getItem(WORDS_KEY));
        return kept > 0 ? kept : WORDS_W;
    } catch (error) {
        void error;
        return WORDS_W;
    }
}

function keepWordsWidth(width) {
    try {
        window.localStorage.setItem(WORDS_KEY, String(Math.round(width)));
    } catch (error) {
        void error;
    }
}

function typing(target) {
    const tag = target && target.tagName;
    return tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT"
        || Boolean(target && target.isContentEditable);
}

function singsAgain(op) {
    return op === "retake" || op === "words" || op === "notes" || op === "extend" || op === "break"
        || op === "restyle";
}

function changedEdits(drawn, wanted, compareTakes = false) {
    const spelling = (edit) => list.writeEdits([compareTakes ? edit : { ...edit, take: null }]);
    let shared = 0;
    while (shared < drawn.length && shared < wanted.length
        && spelling(drawn[shared]) === spelling(wanted[shared])) shared += 1;
    return drawn.slice(shared).concat(wanted.slice(shared));
}

function tenths(seconds) {
    const shown = Math.max(0, Math.round(seconds * 10)) / 10;
    return roll.clock(shown) + "." + String(Math.round(shown * 10) % 10);
}

function beatsText(beats) {
    if (Math.abs(beats) < 0.05) return "on the downbeat";
    const count = Math.abs(beats);
    const shown = Number.isInteger(count) ? String(count) : count.toFixed(1);
    return shown + (count === 1 ? " beat " : " beats ") + (beats < 0 ? "before the downbeat"
        : "after the downbeat");
}

const WORDS_WHERE =
    "The stretch in green is where the song's own bars put this line. It is the same guess that "
    + "lights a line up while the song plays, not a measurement, and what is sung is found by "
    + "hearing the song.";

const WORDS_WHERE_HEARD =
    "The stretch in green is where the song sings this line, from its first word to its last: "
    + "the song was heard once and every word of it found.";

const WORDS_TIMED =
    "Each line lights up while the song sings it, and pointing at a line shows where it is on "
    + "the track. The times are the song's own, found by hearing it once.";

const LINE_HOLD = 1.0;
const LINE_GAP = 2.5;

const HEARD_WHY =
    "How many of the new words the speech model hears this take sing, in their order. A word "
    + "the old line shares with the new one is heard either way, so a take that sang the old "
    + "line still scores a few.";

const HEARD_AGAIN =
    "How many of the words the song sings there the speech model hears this take sing, in "
    + "their order. It misses a word now and then even when it is sung right, so compare with "
    + "'As it was', heard the same way.";

const HEARD_BEFORE =
    "How many of the words the song sings there the speech model hears in the song as it was: "
    + "what the takes are up against, since it misses the odd word however well it is sung.";

const PICK_JOIN =
    "The take whose join the model scored best; it is the one the node keeps unless the list "
    + "says otherwise.";

const PICK_WORDS =
    "The take heard singing the most of the new words, the join deciding a tie; it is the one "
    + "the node keeps unless the list says otherwise.";

const PICK_HEARD =
    "The take heard singing the most of the words there, the join deciding a tie; it is the one "
    + "the node keeps unless the list says otherwise.";

const WORDS_KNOBS =
    "Seed, Variety and Guide under the track are this edit's own, so set them before singing.";

const WORDS_APART =
    "Those lines are in different sections. One box rewrites the lines of one section, because "
    + "a section tag is not something a change of words moves.";

const WORDS_EMPTY =
    "There are no words in the box. A stretch of a song is taken out with Cut, not with silence.";

const CUT_MOVES =
    "The node moves both ends to the same place in the singing, so what goes can differ from "
    + "this by a beat, and it takes the words of any section it empties out of the lyrics.";

const MOVE_HOW =
    "The sections keep their sound, their words and their bars. The last bar before each seam "
    + "where they now meet other sections is sung again, so the song runs on across it; the "
    + "sections themselves are not sung again.";

const MOVE_SEAMS =
    "Every seam is cut at the same place before its bar line, where the voice rests at every one "
    + "of them if it can, and the bar sung again before it comes out as long as puts the beat "
    + "back where the section after it has it.";

const NEXT_MOVE = "Move it";

const MOVE_NOWHERE =
    "There is nowhere else to put it: every bar line is inside what is being moved.";

const RENDER_FIRST_MOVE =
    "Press Render first: a move not yet rendered puts sections somewhere else, so the track "
    + "drawn here is no longer where this edit would land.";

const NEXT_BREAK = "Play a break";

const BREAK_WHY =
    "Put bars of playing between two sections. The model writes their tune itself after the "
    + "section before and plays them with no voice, and the section after comes in later by the "
    + "break's length, as it was sung.";

const NO_BREAK_HERE =
    "This song was sung with 'cot' set to 'off', so it has no score and no sections to put a "
    + "break between.";

const BREAK_HOW =
    "Choose the two sections the break goes between and how many bars it plays. The model "
    + "writes the break's tune after the first of them, the way it writes a song; nothing is "
    + "sung in it, and every bar after comes in later by its length.";

const BREAK_SUNG =
    "Each take writes and plays its own break. The node listens to every take for a voice left "
    + "in the break and keeps one with none, the join choosing among those. The model sings in "
    + "some breaks anyway, and a rap keeps its ad-libs even in its own bars without notes.";

const BREAK_BARS_WHY = "How many bars the break plays, " + list.BREAK_BARS[0] + " to "
    + list.BREAK_BARS[1] + ".";

const BREAK_BEFORE_WHY =
    "Where the break goes: after one section and before the next. A section selected on the "
    + "strip before pressing Break\u2026 gets the break after it.";

const BREAK_EARLIER =
    "Put the break in a beat earlier: where the section's first line is sung ahead of its bar, "
    + "move the green mark to the pause before that line, so the line comes after the break.";

const BREAK_LATER = "Put the break in a beat later.";

const BREAK_ARROWS =
    "The arrows move it a beat at a time, up to two bars ahead of the section and one into it.";

const PICK_BREAK =
    "A take with no voice left in its break, the join choosing among those; it is the one the "
    + "node keeps unless the list says otherwise.";

const VOICE_LEFT_WHY =
    "The voice separated out of this take's break, against the singing around it. Above -20 dB "
    + "it is heard: ad-libs, a shout, the next section begun early.";

const RENDER_FIRST_BREAK =
    "Press Render first: a break not yet rendered moves every bar after it, so the track drawn "
    + "here is no longer where this edit would land.";

const NEXT_STYLE = "Sing in this style";

const NEXT_RESTYLE = "Sing it in this style";

const STYLE_WHY =
    "Sing the selected bars in another style -- other instruments, another voice or manner -- "
    + "with the same words. The song is sung again in that style as far as these bars, and they "
    + "are laid into it with the bar before each seam sung again.";

const NO_STYLE_HERE =
    "This song was sung with 'cot' set to 'off', so it has no score and no bars for another style "
    + "to sing.";

const STYLE_SELECT =
    "Select the bars to sing in another style first: click a section on the strip, or drag over "
    + "bars.";

const STYLE_HOW =
    "Write the style these bars are to be sung in, as in Style on the song node. The words stay; "
    + "every take sings the song again in this style as far as the selection, which takes about "
    + "as long as singing that much of it, and lays its bars in.";

const STYLE_MELODY_WHY =
    "Same notes keeps the song's tune in these bars. New melody has the model write a tune for "
    + "the new style -- a rapper's recitative, say -- and goes by whole sections.";

const STYLE_VOICE_WHY =
    "A voice sits where the notes are, whatever the style says. For a man in a woman's song move "
    + "it an octave down; an octave up the other way round.";

const STYLE_ALSO_WHY =
    "Sing the other sections of this name in the same style too, from the same take, so one "
    + "voice sings them all.";

const STYLE_SUNG =
    "Each take sings the song again in the style from a seed of its own -- its own singer, as "
    + "likely as not -- and lays the bars in, the bar before each seam sung again.";

const NEW_WHOLE =
    "A new melody is written for whole sections. Click a section on the strip, or keep the "
    + "melody.";

const RENDER_FIRST_RESTYLE =
    "Press Render first: bars sung in another style not yet rendered may come out longer or "
    + "shorter, so the track drawn here is no longer where this edit would land.";

const HINT =
    "Drag across the wave to select, and drag either end of a selection to stretch it; hold Alt "
    + "to work in beats. Turn off Snap to grid for exact times. Click a section to select it, or drag it along "
    + "the strip to move it. Click the wave to "
    + "put the play mark there, the wheel zooms, Shift with the wheel slides, Space plays. "
    + "Escape stops the sound, then puts a message away, then forgets the selection, then "
    + "closes the window.";

const SOUND_BAD = "The song could not be played: ";

const STUCK_SAID =
    "The browser has the song open but no sound is coming out of it. Press Play again, or "
    + "Render to write the file afresh.";

const SOUND_FAULTS = {
    1: "the browser gave up on the file",
    2: "the file did not come through",
    3: "the sound could not be decoded",
    4: "the browser will not play a file of this kind",
};

const NOT_SUNG = "not in this session -- Sing it, then Render";

const GONE_WITH_SESSION =
    "Takes live in the session that sang them, so this one holds the take the list kept and "
    + "nothing else. The rest are still their seeds: singing one again gives back that same take.";

const OTHER_LIST =
    "These takes are of the edit that was drawn. Press Render to catch up with the list as it is "
    + "now -- a take already sung is never sung again.";

const WORDS_GUESSED =
    "The section under the play mark is lit exactly. The line inside it is a guess: the node "
    + "times sections, not lines, so a section's lines are spread evenly across it.";

const WORDS_BY_ORDER =
    " The score names its sections itself, and here those names do not line up with the tags in "
    + "the words, so the two are laid on each other in order.";

const WORDS_BY_SOME =
    " Only the sections the score names as the words' own tags do are lit; what the score calls "
    + "the rest does not line up with the words at all.";

const WORDS_NO_SCORE =
    "This song has no score, so it has no sections to lay the words on: nothing here lights up.";

const RENDER_FIRST_CUT =
    "Press Render first: a cut not yet rendered moves every bar after it, so the track drawn "
    + "here is no longer where this edit would land.";

const RENDER_FIRST_NOTES =
    "Press Render first: the notes open on the song the track shows, and the list holds a cut, "
    + "a move, a change of notes or a song going on that the track has not sung yet.";

const RENDER_FIRST_GO_ON =
    "Press Render first: the list holds a song going on that the track has not sung yet, and "
    + "every bar after where its singing ends will be new.";

const RENDER_FIRST_GOING =
    "Press Render first: the song goes on from where the track shows its singing ends, and the "
    + "list holds a cut, a move, a change of notes or a song going on that the track has not "
    + "sung yet.";

const NOTES_WHY =
    "Change the song's notes in the piano roll. Only the bars whose notes change are sung again, "
    + "under the new score; bars changed far apart become an edit each. The roll opens at the "
    + "selection, and changes that stay inside it sing the whole selection again.";

const NOTES_SUNG =
    "Sings the new notes there. The model follows most changed notes, not every one, so listen "
    + "to the takes.";

const NOTES_APART =
    "Each place is sung by itself, one after the other, and keeps its best take; the track then "
    + "offers the takes of the last one to compare.";

const NO_NOTES_HERE =
    "This song was sung with 'cot' set to 'off', so it has no score and no notes to change.";

const NEXT_GO_ON = "Sing on";

const GO_ON_WHY =
    "Make the song longer. Write the lines it goes on with, or none for a new ending alone: the "
    + "model writes the tune of the new part itself, from where the singing ends, sings it and "
    + "ends the song its own way. The old ending goes.";

const NO_GO_ON_HERE =
    "This song was sung with 'cot' set to 'off', so it has no score for the model to go on "
    + "writing.";

const GO_ON_HOW =
    "The lines the song goes on with, under a section tag such as [Chorus] or [Bridge]; lines "
    + "under no tag are sung as a verse. Leave the box empty for a new ending alone.";

const GO_ON_SUNG =
    "The model writes the tune of the new part, each take its own, and ends the song its own "
    + "way. The old ending after the last words goes.";

const GO_ON_AGAIN = "The last section again";

const GO_ON_AGAIN_WHY =
    "Put the words of the song's last sung section in the box, tag and all. The model writes "
    + "that section once more, most often to the tune it had.";

const PICK_GO_ON =
    "A take that ended the song by itself, heard singing the most of the new words; it is the "
    + "one the node keeps unless the list says otherwise.";

const RENDER_FIRST_SECONDS =
    "Press Render first: an edit not yet rendered moves the seconds after it, and this "
    + "selection is in seconds.";

const WORDS_UNPAIRED =
    "The words could not be laid on the score's sections: the score names them differently and "
    + "there are not as many of them as there are tagged blocks of words.";

const WORDS_SAID = {
    "name": WORDS_GUESSED,
    "order": WORDS_GUESSED + WORDS_BY_ORDER,
    "some": WORDS_GUESSED + WORDS_BY_SOME,
};

const FADE_IN = 0.2;
const FADE_OUT = 1.5;

const SEED_WHY =
    "The seed the takes of the next retake are counted from. The same seed sings the same take, "
    + "so a take worth keeping can always be had again. It stays as it is until it is changed, "
    + "and a retake of the same stretch with the same seed comes straight back out of this "
    + "session's memory.";

const DICE_WHY = "Another seed, so the next retake sings takes nobody has heard yet.";

const VARY_WHY =
    "How far the next retake may wander: the temperature it samples at. It starts at the song's "
    + "own, and an edit sung the way the song was sung is the one that sits in the same voice "
    + "as the song around it. Raise it for takes that differ more from each other and from what "
    + "was there, at the risk of a stretch that does not belong.";

const GUIDE_WHY =
    "How hard the next retake is held to the style and the words: the CFG scale of that edit "
    + "alone, 1 being none. Above 1 the model sings every token twice, once without the prompt, "
    + "so the edit takes about twice as long.";

const FADE_WHY =
    "How long the song takes to come in, or to go out, where this cut leaves it bare. A cut "
    + "inside the song is joined with a crossfade at each end; one that takes the first bars, "
    + "or the last, has no other side to fade into. Moving this sings nothing again.";

const AS_SUNG = " as sung";

const SONGS_HERE =
    "Open another song this install has sung, without leaving this window. The edits on the "
    + "node are of the song it is on now, so another song starts with none. The one opened is "
    + "drawn straight away, as if Render had been pressed on it.";

const NOT_DRAWN =
    "This node has not run yet, so there is no track to draw. Render runs this node alone: it "
    + "finds the song in the pack's memory, lays the song's score over its sound and draws it "
    + "here. The first time on a song also separates its voice, which takes a minute of card.";

const NO_SCORE_HERE =
    "This song was sung with 'cot' set to 'off', so it has no score and no bars: select seconds "
    + "instead. A cut here takes exactly the seconds selected, and leaves the words as they are, "
    + "there being no score to say which section it emptied.";

function isTrack(node) {
    return node?.type === NODE || node?.comfyClass === NODE;
}

function nodeSong(node) {
    const value = widgetNamed(node, SONG)?.value;
    return typeof value === "string" ? value.trim() : "";
}

function audioOn(node) {
    return widgetNamed(node, USE_AUDIO)?.value !== false;
}

function audioJoined(node) {
    return audioOn(node) && Boolean(sourceOf(node, AUDIO_IN));
}

function vueNodes() {
    try {
        return Boolean(app.extensionManager?.setting?.get?.("Comfy.VueNodes.Enabled"));
    } catch (error) {
        return false;
    }
}

function switchAt(node, ctx) {
    const index = (node.inputs || []).findIndex((input) => input.name === AUDIO_IN);
    if (index < 0 || typeof node.getConnectionPos !== "function") return null;
    const spot = new Float32Array(2);
    node.getConnectionPos(true, index, spot);
    if (ctx) {
        const input = node.inputs[index];
        ctx.save();
        ctx.font = (window.LiteGraph?.NODE_TEXT_SIZE ?? 14) + "px Arial";
        node.__yue2SwitchLabel = ctx.measureText(
            String(input.label || input.localized_name || input.name || "")).width;
        ctx.restore();
    }
    const wide = node.__yue2SwitchLabel ?? 40;
    return {
        x: Math.min(spot[0] - node.pos[0] + 10 + wide + SWITCH_GAP + SWITCH_BOX / 2,
                    node.size[0] - SWITCH_INSET),
        y: spot[1] - node.pos[1],
        joined: node.inputs[index].link !== null && node.inputs[index].link !== undefined,
    };
}

function drawSwitch(node, ctx) {
    const at = switchAt(node, ctx);
    if (!at) return;
    const on = audioOn(node);
    const x = at.x - SWITCH_BOX / 2;
    const y = at.y - SWITCH_BOX / 2;
    const r = 3;
    ctx.save();
    ctx.globalAlpha = at.joined ? 1.0 : SWITCH_DIM;
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.arcTo(x + SWITCH_BOX, y, x + SWITCH_BOX, y + SWITCH_BOX, r);
    ctx.arcTo(x + SWITCH_BOX, y + SWITCH_BOX, x, y + SWITCH_BOX, r);
    ctx.arcTo(x, y + SWITCH_BOX, x, y, r);
    ctx.arcTo(x, y, x + SWITCH_BOX, y, r);
    ctx.closePath();
    ctx.fillStyle = on ? SWITCH_ON : SWITCH_OFF;
    ctx.fill();
    ctx.lineWidth = 1;
    ctx.strokeStyle = SWITCH_EDGE;
    ctx.stroke();
    if (on) {
        ctx.strokeStyle = SWITCH_TICK;
        ctx.lineWidth = 2;
        ctx.lineJoin = "round";
        ctx.beginPath();
        ctx.moveTo(x + SWITCH_BOX * 0.24, y + SWITCH_BOX * 0.52);
        ctx.lineTo(x + SWITCH_BOX * 0.43, y + SWITCH_BOX * 0.72);
        ctx.lineTo(x + SWITCH_BOX * 0.78, y + SWITCH_BOX * 0.28);
        ctx.stroke();
    }
    ctx.restore();
}

function onSwitch(node, pos) {
    const at = switchAt(node, null);
    if (!at || !pos) return false;
    const reach = SWITCH_BOX / 2 + SWITCH_REACH;
    return Math.abs(pos[0] - at.x) <= reach && Math.abs(pos[1] - at.y) <= reach;
}

function toggleAudio(node) {
    setWidgetValue(node, USE_AUDIO, !audioOn(node));
    paintSummary(node);
    node.__yue2TrackWindow?.refresh();
}

function chooseSong(node) {
    openSongs(node, nodeSong(node), audioJoined(node), async (row) => {
        if (row.key === nodeSong(node)) {
            if (audioJoined(node)) toggleAudio(node);
            return;
        }
        const { edits } = nodeList(node);
        if (edits.length && !(await confirmed("This node has " + edits.length
            + (edits.length === 1 ? " edit" : " edits")
            + " of the song it is on now. Opening another song throws them away.",
            { title: "Open another song?", ok: "Open it", cancel: "Stay on this one",
              danger: true }))) return;
        if (audioJoined(node)) setWidgetValue(node, USE_AUDIO, false);
        setWidgetValue(node, SONG, row.key);
        node.__yue2SongChosen = true;
        node.__yue2SongSaid = (row.style || "no style given") + " \u00b7 "
            + roll.clock(row.seconds || 0);
        writeList(node, []);
        node.__yue2TrackDrawn = null;
        node.__yue2TrackSong = null;
        node.__yue2TrackStamp = 0;
        paintSummary(node);
        node.__yue2TrackWindow?.arrived();
        openPicked(node);
    }, (gone) => {
        if (!gone.includes(nodeSong(node))) return;
        setWidgetValue(node, SONG, "");
        node.__yue2SongSaid = "";
        writeList(node, []);
        node.__yue2TrackDrawn = null;
        node.__yue2TrackSong = null;
        node.__yue2TrackStamp = 0;
        paintSummary(node);
        node.__yue2TrackWindow?.arrived();
    });
}

function runAlone(node) {
    return app.queuePrompt(0, 1, { queueNodeIds: [String(node.id)] });
}

function drawAlone(node) {
    node.__yue2TrackDrawing = true;
    paintSummary(node);
    const done = () => {
        api.removeEventListener("execution_error", done);
        api.removeEventListener("execution_interrupted", done);
        api.removeEventListener("execution_success", done);
        node.__yue2TrackDrawing = false;
        paintSummary(node);
    };
    api.addEventListener("execution_error", done);
    api.addEventListener("execution_interrupted", done);
    api.addEventListener("execution_success", done);
    runAlone(node).catch((error) => {
        console.warn("[YuE2] this song could not be opened:", error);
        done();
    });
}

function openPicked(node) {
    if (!nodeSong(node) || audioJoined(node) || node.__yue2TrackDrawing) return;
    const shown = node.__yue2TrackWindow;
    if (shown) {
        shown.render();
        return;
    }
    drawAlone(node);
}

function nodeText(node) {
    const value = widgetNamed(node, EDITS)?.value;
    return typeof value === "string" ? value : "";
}

function nodeTakes(node) {
    const value = Number(widgetNamed(node, TAKES)?.value);
    return Number.isFinite(value) && value >= 1 ? Math.round(value) : 1;
}

function nodeList(node) {
    return list.readEdits(nodeText(node), nodeTakes(node));
}

function writeList(node, edits) {
    setWidgetValue(node, EDITS, edits.length ? list.writeEdits(edits, listSong(node)) : "");
}

function listSong(node) {
    const drawn = node.__yue2TrackDrawn?.was;
    return typeof drawn === "string" && drawn ? drawn : nodeList(node).song || "";
}

function sectionColor(name) {
    const lower = String(name || "").toLowerCase();
    const found = SECTION_COLORS.find(([word]) => lower.includes(word));
    return found ? found[1] : "#9A9A9A";
}

function trackSound(entry) {
    return Boolean(entry?.filename) && entry.subfolder === SOUND_SUBFOLDER
        && (entry.type || "temp") === "temp";
}

function soundUrl(entry, stamp, viaView) {
    if (!entry || !entry.filename) return "";
    let route;
    if (!viaView && trackSound(entry)) {
        route = SOUND_ROUTE + "?" + new URLSearchParams({
            name: entry.filename, rand: String(stamp || 0),
        }).toString();
    } else {
        route = "/view?" + new URLSearchParams({
            filename: entry.filename, subfolder: entry.subfolder || "",
            type: entry.type || "temp", rand: String(stamp || 0),
        }).toString();
    }
    return api.apiURL ? api.apiURL(route) : route;
}

function takeFacts(take, kind) {
    if (take.sung === false) return NOT_SUNG;
    const parts = [take.seconds.toFixed(1) + (kind === "break" ? " s played" : " s sung")];
    if (take.join !== null && take.join !== undefined) {
        parts.push("join " + take.join.toFixed(2)
            + (take.natural === null || take.natural === undefined
                ? "" : " of " + take.natural.toFixed(2)));
    }
    if (typeof take.total === "number") parts.push("song " + roll.clock(take.total));
    if (take.ended) parts.push("ends the song");
    return parts.join(" \u00b7 ");
}

function heardFacts(take) {
    if (!Array.isArray(take.heard)) return "";
    return "heard " + take.heard[0] + " of " + take.heard[1]
        + (take.heard[1] === 1 ? " word" : " words");
}

function voiceFacts(take) {
    if (typeof take.voice !== "number") return "";
    return take.voiced ? "voice left, " + take.voice.toFixed(0) + " dB" : "no voice";
}

function wasFacts(was, kind) {
    const parts = [kind === "break" ? "the song without the break" : "the "
        + (kind === "words" ? (was.seconds || 0).toFixed(2) + " s" : roll.clock(was.seconds || 0))
        + (kind === "words" ? " the new words replaced"
            : kind === "notes" ? " the new notes replaced"
                : kind === "extend" ? " of ending the new part replaced"
                    : kind === "restyle" ? " the new style replaced" : " the retake replaced")];
    if (typeof was.total === "number") parts.push("song " + roll.clock(was.total));
    parts.push("nothing sung for it");
    return parts.join(" \u00b7 ");
}

function growNode(node) {
    try {
        const wanted = node.computeSize?.()?.[1];
        if (wanted && node.size && node.size[1] < wanted) node.setSize?.([node.size[0], wanted]);
    } catch (error) {
        console.warn("[YuE2] the track summary could not resize its node:", error);
    }
}

function paintSummary(node) {
    const holder = node.__yue2TrackSummary;
    if (!holder) return;
    holder.replaceChildren();
    const drawn = node.__yue2TrackDrawn;
    const { edits, error } = nodeList(node);
    const line = (className, text) => holder.appendChild(element("div", className, text));
    if (error) {
        line("yue2-t-warn", error);
    } else if (!edits.length) {
        line("yue2-t-dim", "No edits: the song is handed on as it came in.");
    } else {
        const last = list.describeEdit(edits[edits.length - 1], edits.length - 1);
        line("", edits.length + (edits.length === 1 ? " edit, " : " edits, last: ")
            + last.slice(last.indexOf(". ") + 2));
    }
    const chosen = nodeSong(node);
    const off = !audioOn(node) && Boolean(sourceOf(node, AUDIO_IN)) ? ", " + AUDIO_OFF : "";
    if (drawn) {
        const bars = list.barCount(drawn.grid);
        line("yue2-t-dim", roll.clock(drawn.seconds) + " long"
            + (bars ? ", " + bars + " bars" : ", no score")
            + (drawn.song ? "" : ", not remembered") + off);
    } else if (chosen) {
        line("yue2-t-dim", "Saved song: " + (node.__yue2SongSaid || chosen.slice(0, 8))
            + (node.__yue2TrackDrawing ? ". Opening it now\u2026" : ". Press Render to open it.")
            + (off ? " (" + AUDIO_OFF + ")" : ""));
    } else if (off) {
        line("yue2-t-dim", AUDIO_OFF + ": press 'Saved songs...' and pick one to edit.");
    } else {
        line("yue2-t-dim", "Not drawn yet: open the track and press Render.");
    }
    node.setDirtyCanvas?.(true, true);
}

async function resetTrack(node) {
    const { edits } = nodeList(node);
    if (edits.length && !(await confirmed("Nothing already sung is lost: the takes stay in this "
        + "session, so putting an edit back costs nothing.",
        { title: "Throw away " + edits.length + (edits.length === 1 ? " edit" : " edits")
                 + " on this node?", ok: "Throw them away", danger: true }))) return;
    writeList(node, []);
    paintSummary(node);
    node.__yue2TrackWindow?.refresh();
}

function openTrack(node) {
    if (node.__yue2TrackWindow) return;
    node.__yue2TrackWindow = new TrackWindow(node);
}

class TrackWindow {
    constructor(node) {
        this.node = node;
        this.payload = node.__yue2TrackDrawn || null;
        this.songFile = node.__yue2TrackSong || null;
        this.stamp = node.__yue2TrackStamp || 0;
        this.selection = null;
        this.editing = null;
        this.wordArea = null;
        this.going = null;
        this.goArea = null;
        this.breaking = null;
        this.restyling = null;
        this.overSaid = null;
        this.playhead = 0;
        this.drag = null;
        this.lift = null;
        this.view = null;
        this.working = false;
        this.queueingWorkflow = false;
        this.isClosed = false;
        this.width = 0;
        this.height = 0;
        this.ratio = 1;
        this.sound = null;
        this.player = null;
        this.players = new Map();
        this.timer = null;
        this.asked = 0;
        this.stuck = false;
        this.viaView = false;
        this.until = null;
        this.loop = null;
        this.trailing = false;
        this.soundSaid = false;
        this.take = null;
        this.blocks = [];
        this.paired = [];
        this.pairedBy = "";
        this.marked = "";
        this.hover = null;
        this.look = { stale: false, swapped: false };
        this.promptId = null;
        this.others = new Set();
        this.progress = 0;
        this.said = "";
        this.knobs = { seed: list.newSeed(), vary: null, guide: null, fade: null };
        installStyle(STYLE_ID, STYLE);
        this.build();
        this.onDrawn = (event) => {
            if (String(event.detail?.id) === String(this.node.id)) this.arrived();
        };
        window.addEventListener(TRACK_EVENT, this.onDrawn);
        this.onRunEnd = (event) => this.finished(event);
        api.addEventListener("execution_error", this.onRunEnd);
        api.addEventListener("execution_interrupted", this.onRunEnd);
        api.addEventListener("execution_success", this.onRunEnd);
        this.onProgress = (event) => this.progressed(event);
        this.onProgressText = (event) => this.progressSaid(event);
        api.addEventListener("progress_state", this.onProgress);
        api.addEventListener("progress_text", this.onProgressText);
        this.box.title = this.payload && !this.hasScore() ? NO_SCORE_HERE : "";
        this.setStatus(this.saidAboutTheRun());
        this.refresh();
    }

    build() {
        const { panel, close, handle } = frame({ sticky: true, size: "track", onClose: () => this.closed() });
        panel.classList.add("yue2-track");
        this.panel = panel;
        this.close = close;
        panel.appendChild(element("h3", "", "Track \u2014 "
            + (this.node.title || "YuE2 Edit Track")));
        panel.appendChild(element("p", "yue2-t-sub",
            "Use Render to preview edits here. Choose a take, then Apply & Run to run the "
            + "whole workflow, including Save Audio. Close only closes this window."));

        const top = element("div", "yue2-t-bar");
        this.playButton = element("button", "", "Play");
        this.playButton.title = "Play the song from the start of the selection (Space).";
        this.playButton.addEventListener("click", () => this.togglePlay());
        top.appendChild(this.playButton);
        this.playPickButton = element("button", "", "Play selected");
        this.playPickButton.title = "Play the selected stretch and stop at the end of it.";
        this.playPickButton.addEventListener("click", () => this.playPick());
        top.appendChild(this.playPickButton);
        this.loopButton = element("button", "", "Loop selected");
        this.loopButton.title = "Repeat the selected stretch. Click again to stop.";
        this.loopButton.setAttribute("aria-pressed", "false");
        this.loopButton.addEventListener("click", () => this.loopPick());
        top.appendChild(this.loopButton);
        this.exportButton = element("button", "", "Export selected");
        this.exportButton.title = "Download the selected part of the track as a WAV.";
        this.exportButton.addEventListener("click", () => this.exportPick());
        top.appendChild(this.exportButton);
        this.timeLabel = element("span", "yue2-t-facts", "0:00 / 0:00");
        top.appendChild(this.timeLabel);
        this.fitButton = element("button", "", "Fit");
        this.fitButton.title = "Show the whole song again.";
        this.fitButton.addEventListener("click", () => {
            this.view = null;
            this.draw();
            this.paintButtons();
        });
        top.appendChild(this.fitButton);
        this.songsButton = element("button", "", SONGS_LABEL);
        this.songsButton.title = SONGS_HERE;
        this.songsButton.addEventListener("click", () => chooseSong(this.node));
        top.appendChild(this.songsButton);
        top.appendChild(element("span", "yue2-t-grow"));
        this.placeLabel = element("span", "yue2-t-facts", "");
        top.appendChild(this.placeLabel);
        this.renderButton = element("button", "yue2-t-go", "Render");
        this.renderButton.title = "Preview the edits in this node. Use Apply & Run to run the "
            + "whole workflow, including Save Audio.";
        this.renderButton.addEventListener("click", () => this.render());
        top.appendChild(this.renderButton);
        panel.appendChild(top);

        this.progressBox = element("div", "yue2-t-run");
        const trough = element("div", "yue2-t-progress");
        this.fill = element("div", "yue2-t-fill");
        trough.appendChild(this.fill);
        this.progressBox.appendChild(trough);
        this.progressLabel = element("span", "yue2-t-facts", "");
        this.progressBox.appendChild(this.progressLabel);
        this.cancelButton = element("button", "yue2-t-small", "Cancel");
        this.cancelButton.title = "Stop this run. Everything sung before it stops is kept, so "
            + "asking again goes on from there.";
        this.cancelButton.addEventListener("click", () => this.cancel());
        this.progressBox.appendChild(this.cancelButton);
        this.progressBox.hidden = true;
        panel.appendChild(this.progressBox);

        const body = element("div", "yue2-t-body");
        const left = element("div", "yue2-t-left");
        this.box = element("div", "yue2-t-canvas");
        this.canvas = document.createElement("canvas");
        this.box.appendChild(this.canvas);
        this.empty = element("div", "yue2-t-empty");
        this.box.appendChild(this.empty);
        left.appendChild(this.box);

        this.slider = element("input", "yue2-t-slide");
        this.slider.type = "range";
        this.slider.min = "0";
        this.slider.max = "1000";
        this.slider.value = "0";
        this.slider.title = "Slide along the song.";
        this.slider.addEventListener("input", () => this.slid());
        left.appendChild(this.slider);

        const chosen = element("div", "yue2-t-bar yue2-t-picks");
        this.pickLabel = element("span", "yue2-t-pick", "Nothing selected");
        chosen.appendChild(this.pickLabel);
        this.clearButton = element("button", "yue2-t-small", "Clear");
        this.clearButton.title = "Forget the selection (Escape).";
        this.clearButton.addEventListener("click", () => this.clearPick());
        chosen.appendChild(this.clearButton);
        const snapLabel = element("label", "yue2-t-knob");
        this.snap = element("input");
        this.snap.type = "checkbox";
        this.snap.checked = true;
        this.snap.addEventListener("change", () => this.paintButtons());
        snapLabel.append(this.snap, document.createTextNode("Snap to grid"));
        this.snapLabel = snapLabel;
        chosen.appendChild(snapLabel);
        chosen.appendChild(element("span", "yue2-t-grow"));
        this.retakeButton = element("button", "", "Retake");
        this.retakeButton.title = "Sing the selected stretch again, as many takes as the node's "
            + "'takes' widget asks for, and keep the one that joins the old song best.";
        this.retakeButton.addEventListener("click", () => this.addEdit("retake"));
        chosen.appendChild(this.retakeButton);
        this.cutButton = element("button", "", "Cut");
        this.cutButton.title = "Take the selected bars out and draw the two sides together. The "
            + "score and the words of a section the cut empties go with it.";
        this.cutButton.addEventListener("click", () => this.addEdit("cut"));
        chosen.appendChild(this.cutButton);
        this.audioButton = element("button", "", "Audio\u2026");
        this.audioButton.setAttribute("aria-expanded", "false");
        this.audioButton.addEventListener("click", () => this.showAudioTools(this.audioTools.hidden));
        chosen.appendChild(this.audioButton);
        this.notesButton = element("button", "", "Notes\u2026");
        this.notesButton.title = NOTES_WHY;
        this.notesButton.addEventListener("click", () => this.openNotes());
        chosen.appendChild(this.notesButton);
        this.goOnButton = element("button", "", "Go on\u2026");
        this.goOnButton.title = GO_ON_WHY;
        this.goOnButton.addEventListener("click", () => this.openGoOn());
        chosen.appendChild(this.goOnButton);
        this.breakButton = element("button", "", "Break\u2026");
        this.breakButton.title = BREAK_WHY;
        this.breakButton.addEventListener("click", () => this.openBreak());
        chosen.appendChild(this.breakButton);
        this.styleButton = element("button", "", "Style\u2026");
        this.styleButton.title = STYLE_WHY;
        this.styleButton.addEventListener("click", () => this.openStyle());
        chosen.appendChild(this.styleButton);
        this.undoButton = element("button", "", "Undo last edit");
        this.undoButton.title = "Take the last edit off the list. What it was made on is still in "
            + "memory, so this costs nothing.";
        this.undoButton.addEventListener("click", () => this.undo());
        chosen.appendChild(this.undoButton);
        left.appendChild(chosen);
        left.appendChild(this.buildAudioTools());

        const knobs = element("div", "yue2-t-bar yue2-t-knobs");
        this.knobsRow = knobs;
        this.seedKnob = element("span", "yue2-t-knob");
        this.seedKnob.title = SEED_WHY;
        this.seedKnob.appendChild(element("span", "yue2-t-knoblabel", "Seed"));
        this.seedBox = document.createElement("input");
        this.seedBox.type = "text";
        this.seedBox.className = "yue2-t-seed";
        this.seedBox.addEventListener("change", () => this.seedTyped());
        this.seedKnob.appendChild(this.seedBox);
        const dice = element("button", "yue2-t-small", "New seed");
        dice.title = DICE_WHY;
        dice.addEventListener("click", () => {
            this.knobs.seed = list.newSeed();
            this.paintKnobs();
        });
        this.seedKnob.appendChild(dice);
        knobs.appendChild(this.seedKnob);
        this.varyKnob = this.knob(knobs, "Variety", VARY_WHY, 0, 5, 0.05, "vary");
        this.guideKnob = this.knob(knobs, "Guide", GUIDE_WHY, 1, 10, 0.1, "guide");
        this.fadeKnob = this.knob(knobs, "Fade", FADE_WHY, 0, 6, 0.1, "fade");
        left.appendChild(knobs);

        this.takesRow = element("div", "yue2-t-takes");
        left.appendChild(this.takesRow);
        body.appendChild(left);
        this.split = element("div", "yue2-t-split");
        this.split.title = "Drag to give the words more room or less. A double click puts it back.";
        this.split.addEventListener("pointerdown", (event) => this.splitDown(event));
        this.split.addEventListener("dblclick", () => this.wordsWidth(WORDS_W, true));
        body.appendChild(this.split);
        this.words = element("div", "yue2-t-words");
        body.appendChild(this.words);
        panel.appendChild(body);
        this.wordsWidth(keptWordsWidth(), false);

        this.status = element("div", "yue2-t-status");
        panel.appendChild(this.status);
        this.listBox = element("div", "yue2-t-list");
        panel.appendChild(this.listBox);
        panel.appendChild(element("p", "yue2-t-hint", HINT));

        const foot = element("div", "yue2-t-foot");
        foot.appendChild(element("span", "yue2-t-grow"));
        this.applyButton = element("button", "yue2-t-go", "Apply & Run");
        this.applyButton.title = "Run the whole workflow once with the listed edits and chosen "
            + "take, including Save Audio and all other active outputs.";
        this.applyButton.addEventListener("click", () => this.applyAndRun());
        foot.appendChild(this.applyButton);
        const done = element("button", "", "Close");
        done.title = "Close the editor without running the workflow.";
        done.addEventListener("click", () => this.close());
        foot.appendChild(done);
        panel.appendChild(foot);

        this.canvas.addEventListener("pointerdown", (event) => this.pointerDown(event));
        this.canvas.addEventListener("pointermove", (event) => this.pointerMove(event));
        this.canvas.addEventListener("pointerup", (event) => this.pointerUp(event));
        this.canvas.addEventListener("pointercancel", () => {
            this.drag = null;
            if (this.lift) {
                this.lift = null;
                this.draw();
            }
        });
        this.canvas.addEventListener("pointerleave", () => {
            this.hover = null;
            this.placeLabel.textContent = "";
            this.markWords();
        });
        this.canvas.addEventListener("wheel", (event) => this.wheeled(event), { passive: false });
        panel.addEventListener("keydown", (event) => {
            if (event.key !== " " && event.code !== "Space") return;
            if (typing(event.target) || event.target === this.loopButton
                || event.target === this.exportButton || event.target.closest(".yue2-t-wordhead")) return;
            event.preventDefault();
            this.togglePlay();
        });
        handle.onEscape = () => {
            if (this.lift) {
                this.lift = null;
                this.canvas.style.cursor = "";
                this.setStatus("");
                this.draw();
                return;
            }
            if (this.stopEditing()) {
                return;
            }
            if (this.stopGoing()) {
                return;
            }
            if (this.stopBreaking()) {
                return;
            }
            if (this.stopStyling()) {
                return;
            }
            if (!this.audioTools.hidden) {
                this.showAudioTools(false);
                return;
            }
            if (this.sound) {
                this.stopSound();
                return;
            }
            if (this.soundSaid) {
                this.hushSound();
                return;
            }
            if (this.selection) {
                this.clearPick();
                return;
            }
            this.close();
        };
        panel.tabIndex = -1;
        this.observer = new ResizeObserver(() => this.resize());
        this.observer.observe(this.box);
        setTimeout(() => this.resize(), 0);
    }

    buildAudioTools() {
        this.audioTools = element("form", "yue2-t-bar");
        this.audioTools.hidden = true;
        const label = element("label", "yue2-t-knob", "Gain (dB)");
        this.gainInput = element("input", "yue2-t-level");
        this.gainInput.type = "number";
        [this.gainInput.min, this.gainInput.max] = list.GAIN_DB.map(String);
        this.gainInput.step = "0.1";
        this.gainInput.value = "-3";
        this.gainInput.required = true;
        label.appendChild(this.gainInput);
        const gain = element("button", "", "Add gain");
        gain.type = "submit";
        this.audioTools.addEventListener("submit", (event) => {
            event.preventDefault();
            this.addAudioEdit("gain", this.gainInput.valueAsNumber);
        });
        const mute = element("button", "", "Add mute");
        mute.type = "button";
        mute.addEventListener("click", () => this.addAudioEdit("gain", null));
        this.audioTools.append(label, gain, mute);
        for (const [op, name, title] of [
            ["fade_in", "Fade in", "Bring the selection up from silence."],
            ["fade_out", "Fade out", "Bring the selection down to silence."],
            ["normalize_peak", "Normalize peak",
                "Set the highest sample in the selection to " + list.NORMALIZE_PEAK_DB + " dBFS."],
        ]) {
            const button = element("button", "", name);
            button.type = "button";
            button.title = title;
            button.addEventListener("click", () => this.addAudioEdit(op));
            this.audioTools.appendChild(button);
        }
        return this.audioTools;
    }

    showAudioTools(open) {
        this.audioTools.hidden = !open;
        this.audioButton.setAttribute("aria-expanded", String(open));
        if (open) this.gainInput.focus();
    }

    wordsWidth(width, keep) {
        const room = this.words.parentElement?.getBoundingClientRect().width || 0;
        const most = room > 0 ? Math.max(WORDS_LEAST, room - LEFT_LEAST) : Infinity;
        const fitted = Math.round(Math.max(WORDS_LEAST, Math.min(most, width)));
        this.words.style.flexBasis = fitted + "px";
        if (keep) keepWordsWidth(fitted);
    }

    splitDown(event) {
        if (event.button !== 0) return;
        event.preventDefault();
        const grip = this.split;
        const start = event.clientX;
        const from = this.words.getBoundingClientRect().width;
        try {
            grip.setPointerCapture(event.pointerId);
        } catch (error) {
            void error;
        }
        grip.classList.add("yue2-t-splitting");
        const move = (moved) => this.wordsWidth(from - (moved.clientX - start), false);
        const end = () => {
            grip.removeEventListener("pointermove", move);
            grip.removeEventListener("pointerup", end);
            grip.removeEventListener("pointercancel", end);
            grip.removeEventListener("lostpointercapture", end);
            grip.classList.remove("yue2-t-splitting");
            this.wordsWidth(this.words.getBoundingClientRect().width, true);
        };
        grip.addEventListener("pointermove", move);
        grip.addEventListener("pointerup", end);
        grip.addEventListener("pointercancel", end);
        grip.addEventListener("lostpointercapture", end);
    }

    closed() {
        this.styleLoras?.dispose();
        this.isClosed = true;
        this.dropSound();
        this.observer?.disconnect();
        window.removeEventListener(TRACK_EVENT, this.onDrawn);
        api.removeEventListener("execution_error", this.onRunEnd);
        api.removeEventListener("execution_interrupted", this.onRunEnd);
        api.removeEventListener("execution_success", this.onRunEnd);
        api.removeEventListener("progress_state", this.onProgress);
        api.removeEventListener("progress_text", this.onProgressText);
        if (this.node.__yue2TrackWindow === this) this.node.__yue2TrackWindow = null;
    }

    setStatus(text, bad = false) {
        this.soundSaid = false;
        this.status.textContent = text || "";
        this.status.classList.toggle("yue2-t-bad", Boolean(bad));
    }

    saySound(text, bad = false) {
        this.setStatus(text, bad);
        this.soundSaid = Boolean(text);
    }

    hushSound() {
        if (!this.soundSaid) return;
        this.setStatus("");
    }

    grid() {
        const take = this.shownTake();
        if (take && take.grid) return take.grid;
        return this.payload?.grid || null;
    }

    shownTake() {
        const takes = this.payload?.takes || [];
        if (!takes.length || !singsAgain(this.payload.kind)) return null;
        if (this.take === BEFORE) return this.payload.before || null;
        const at = this.take === null || this.take === undefined
            ? (this.payload.chosen === null || this.payload.chosen === undefined
                ? 0 : this.payload.chosen)
            : this.take;
        const take = takes[Math.max(0, Math.min(takes.length - 1, at))] || null;
        return take && take.sung === false ? null : take;
    }

    wave() {
        const take = this.shownTake();
        if (take && take.peaks && take.peaks.length) return take;
        return this.payload || { peaks: [], rms: [] };
    }

    total() {
        const take = this.shownTake();
        if (take && typeof take.total === "number") return take.total;
        return Number(this.payload?.seconds) || 0;
    }

    songEntry() {
        const take = this.shownTake();
        return take && take.audio ? take.audio : this.songFile;
    }

    hasScore() {
        return list.barCount(this.grid()) > 0;
    }

    arrived() {
        const previous = this.payload;
        this.payload = this.node.__yue2TrackDrawn || null;
        this.songFile = this.node.__yue2TrackSong || null;
        this.stamp = this.node.__yue2TrackStamp || 0;
        this.dropSound();
        this.playhead = 0;
        const audioEdit = list.AUDIO_EDITS.includes(this.payload?.kind);
        if (!audioEdit || this.payload.was !== previous?.was) this.view = null;
        this.take = null;
        this.selection = audioEdit ? list.selectSeconds(...this.payload.at) : null;
        this.showAudioTools(false);
        this.lift = null;
        this.editing = null;
        this.wordArea = null;
        this.going = null;
        this.goArea = null;
        this.breaking = null;
        this.restyling = null;
        this.setWorking(false);
        this.adoptTakes();
        this.box.title = this.payload && !this.hasScore() ? NO_SCORE_HERE : "";
        this.setStatus(this.saidAboutTheRun());
        this.refresh();
    }

    saidAboutTheRun() {
        if (!this.payload) return "";
        const at = Array.isArray(this.payload.at) ? this.payload.at : null;
        const dropped = (this.payload.dropped || []).map(
            (tag) => tag || "the lines before the first tag");
        if (at && this.payload.kind === "cut") {
            return "The cut took " + list.spanText(at[0], at[1]) + " out of the song."
                + (dropped.length ? " Its words leave with it: " + dropped.join(", ") + "." : "");
        }
        if (at && list.AUDIO_EDITS.includes(this.payload.kind)) {
            return list.describeAudioEdit(this.payload.kind, at, this.payload.db) + " applied.";
        }
        if (at && this.payload.kind === "move") {
            const placed = Array.isArray(this.payload.placed) ? this.payload.placed : at;
            return "The move is in the song: what played at " + list.spanText(at[0], at[1])
                + " now plays at " + list.spanText(placed[0], placed[1])
                + ", and the last bar before each seam was sung again.";
        }
        if (at && this.payload.kind === "break") {
            const made = this.madeSpan();
            return "The break is in the song: " + roll.clock(Math.max(0, made[1] - made[0]))
                + " of playing from " + roll.clock(made[0]) + ", and what came after now starts at "
                + roll.clock(made[1]) + ". Listen to the takes, or keep another one.";
        }
        if (at) {
            const made = this.madeSpan();
            if (this.payload.kind === "extend") {
                return "The song goes on from " + roll.clock(at[0]) + " and now runs "
                    + roll.clock(this.total()) + ". Listen to the takes, or keep another one.";
            }
            if (this.payload.kind === "restyle") {
                return "The new style is in the song, from " + roll.clock(made[0]) + " to "
                    + roll.clock(made[1]) + ", the bar before each seam sung again. Listen to the "
                    + "takes, or keep another one.";
            }
            const blended = this.shownTake()?.blended;
            if (this.payload.kind === "words" && Array.isArray(blended)) {
                return "New words at " + list.spanText(...made, true)
                    + ". The lighter edges show the crossfade and surrounding audio, "
                    + list.spanText(...blended, true) + ".";
            }
            return (this.payload.kind === "words" ? "The new words are in the song, at "
                : this.payload.kind === "notes" ? "The new notes are in the song, at "
                : "The retake is in the song, at ") + list.spanText(made[0], made[1])
                + ". Listen to the takes, or keep another one.";
        }
        if (!this.hasScore()) return NO_SCORE_HERE;
        return "The track is drawn. Select a stretch to edit.";
    }

    adoptTakes() {
        const answered = list.readEdits(this.payload?.edits || "", nodeTakes(this.node));
        const mine = nodeList(this.node);
        if (answered.error || mine.error) return;
        if (!list.sameEdits(answered.edits, mine.edits)) return;
        if (list.writeEdits(answered.edits) === list.writeEdits(mine.edits)) return;
        writeList(this.node, answered.edits);
        paintSummary(this.node);
    }

    finished(event) {
        const id = event?.detail?.prompt_id;
        if (id && ((this.promptId && id !== this.promptId)
            || (!this.promptId && this.others.has(id)))) return;
        if (this.isClosed) {
            this.working = false;
            return;
        }
        this.setWorking(false);
    }

    setWorking(on) {
        this.working = Boolean(on);
        if (!this.working) {
            this.progress = 0;
            this.said = "";
        }
        this.renderButton.textContent = this.working ? "Rendering\u2026" : "Render";
        this.paintButtons();
        this.paintTakes();
        this.paintProgress();
    }

    progressed(event) {
        const id = event.detail?.prompt_id;
        const mine = (event.detail?.nodes || {})[String(this.node.id)];
        if (!mine) {
            if (id && this.working && !this.promptId) this.others.add(id);
            return;
        }
        if (id) this.promptId = id;
        if (mine.state === "running" && !this.working) this.setWorking(true);
        this.progress = Number(mine.max) ? Number(mine.value) / Number(mine.max) : 0;
        this.paintProgress();
    }

    progressSaid(event) {
        if (String(event.detail?.nodeId) !== String(this.node.id)) return;
        this.said = String(event.detail?.text || "");
        this.paintProgress();
    }

    paintProgress() {
        this.progressBox.hidden = !this.working;
        this.fill.style.width = Math.round(Math.max(0, Math.min(1, this.progress)) * 100) + "%";
        this.progressLabel.textContent = this.said || "Running";
    }

    async cancel() {
        try {
            await api.interrupt();
            this.setStatus("Asked to stop. It stops between stages, so give it a moment; "
                + "everything sung so far is kept.");
        } catch (error) {
            this.setStatus("The run could not be stopped: " + (error?.message || error), true);
        }
    }

    sameEdit() {

        if (!this.payload) return false;
        const answered = list.readEdits(this.payload.edits || "", nodeTakes(this.node));
        const mine = nodeList(this.node);
        if (answered.error || mine.error) return false;
        if (!answered.edits.length || answered.edits.length !== mine.edits.length) return false;
        const there = answered.edits[answered.edits.length - 1];
        const here = mine.edits[mine.edits.length - 1];
        return here.op === there.op && here.seed === there.seed
            && JSON.stringify(here.bars) === JSON.stringify(there.bars)
            && JSON.stringify(here.seconds) === JSON.stringify(there.seconds)
            && JSON.stringify(here.lines) === JSON.stringify(there.lines)
            && Boolean(here.smart) === Boolean(there.smart)
            && here.text === there.text && here.to === there.to;
    }

    clearPick() {
        if (!this.selection) return;
        this.selection = null;
        this.paintButtons();
        this.draw();
        this.setStatus("Nothing selected.");
    }

    waiting() {
        const mine = nodeList(this.node);
        if (mine.error || !this.payload) return false;
        const answered = list.readEdits(this.payload.edits || "", nodeTakes(this.node));
        return !answered.error
            && list.writeEdits(answered.edits) !== list.writeEdits(mine.edits);
    }

    refresh() {
        if (this.isClosed) return;
        this.paintWords();
        this.paintTakes();
        this.paintList();
        this.paintButtons();
        this.draw();
    }

    knob(row, label, why, low, high, step, name) {
        const box = element("span", "yue2-t-knob");
        box.title = why;
        box.appendChild(element("span", "yue2-t-knoblabel", label));
        const slide = document.createElement("input");
        slide.type = "range";
        slide.className = "yue2-t-knobslide";
        slide.min = String(low);
        slide.max = String(high);
        slide.step = String(step);
        slide.addEventListener("input", () => this.knobMoved(name, Number(slide.value)));
        box.appendChild(slide);
        const said = element("span", "yue2-t-knobsaid", "");
        box.appendChild(said);
        row.appendChild(box);
        return { box, slide, said };
    }

    knobMoved(name, value) {
        const sung = this.payload?.sung || {};
        const own = name === "vary" ? Number(sung.vary) || 1 : Number(sung.guide) || 1;
        const step = name === "vary" ? 0.03 : 0.06;
        this.knobs[name] = name !== "fade" && Math.abs(value - own) < step ? null : value;
        this.paintKnobs();
    }

    seedTyped() {
        const value = Number(this.seedBox.value);
        if (Number.isSafeInteger(value) && value >= 0) this.knobs.seed = value;
        this.paintKnobs();
    }

    fadeFor(edge) {
        if (typeof this.knobs.fade === "number") return this.knobs.fade;
        return edge === "head" ? FADE_IN : FADE_OUT;
    }

    cutEdge() {
        return list.cutEdge(this.selection, this.grid(), this.total());
    }

    paintKnobs() {
        const sung = this.payload?.sung || {};
        const edge = this.cutEdge();
        const canRetake = Boolean(this.payload) && !this.retakeButton.disabled;
        const canFade = Boolean(this.payload) && !this.cutButton.disabled && Boolean(edge);
        const sings = canRetake || ((Boolean(this.editing) || Boolean(this.going)
            || Boolean(this.breaking) || Boolean(this.restyling)) && !this.working);
        this.knobsRow.hidden = !sings && !canFade;
        this.seedKnob.hidden = !sings;
        this.varyKnob.box.hidden = !sings;
        this.guideKnob.box.hidden = !sings;
        this.fadeKnob.box.hidden = !canFade;
        this.seedBox.value = String(this.knobs.seed);
        const vary = this.knobs.vary === null ? Number(sung.vary) || 1 : this.knobs.vary;
        this.varyKnob.slide.value = String(vary);
        this.varyKnob.said.textContent = vary.toFixed(2)
            + (this.knobs.vary === null ? AS_SUNG : "");
        const guide = this.knobs.guide === null ? Number(sung.guide) || 1 : this.knobs.guide;
        this.guideKnob.slide.value = String(guide);
        this.guideKnob.said.textContent = (guide <= 1.001 ? "none" : guide.toFixed(1))
            + (this.knobs.guide === null ? AS_SUNG : "");
        const fade = this.fadeFor(edge);
        this.fadeKnob.slide.value = String(fade);
        this.fadeKnob.said.textContent = (fade < 0.05 ? "none" : fade.toFixed(1) + " s")
            + (edge === "head" ? " in" : " out");
    }

    paintButtons() {
        const { edits, error } = nodeList(this.node);
        const drawn = Boolean(this.payload);
        this.empty.hidden = drawn;
        this.canvas.hidden = !drawn;
        if (!drawn) {
            this.empty.replaceChildren();
            this.empty.appendChild(element("div", "", NOT_DRAWN));
            const go = element("button", "yue2-t-go", "Render");
            go.disabled = this.working;
            go.addEventListener("click", () => this.render());
            this.empty.appendChild(go);
        }
        const busy = this.working;
        const why = list.whyNotEdit(this.selection, this.total()) || this.whyNotMore(this.selection);
        this.look = { stale: this.waiting() && !this.onlyTheTake(), swapped: this.swappedTake() };
        this.retakeButton.disabled = busy || !drawn || Boolean(why);
        this.cutButton.disabled = busy || !drawn || Boolean(why)
            || Boolean(list.whyNotCut(this.selection, this.hasScore()));
        const audioWhy = drawn ? this.whyNotAudio() : NOT_DRAWN;
        this.audioButton.disabled = busy || Boolean(audioWhy);
        this.audioButton.title = audioWhy || "Adjust the volume of the selected audio.";
        if (this.audioButton.disabled) this.showAudioTools(false);
        this.snapLabel.hidden = !this.hasScore();
        if (this.editing) this.updateWordRange?.();
        this.notesButton.disabled = busy || !drawn || !this.payload?.score;
        this.notesButton.title = drawn && !this.payload?.score ? NO_NOTES_HERE : NOTES_WHY;
        this.goOnButton.disabled = busy || !drawn || !this.payload?.goes_on;
        this.goOnButton.title = drawn && !this.payload?.goes_on ? NO_GO_ON_HERE : GO_ON_WHY;
        const breaks = list.breakLines(this.grid()).length > 0;
        this.breakButton.disabled = busy || !drawn || !breaks;
        this.breakButton.title = drawn && !breaks ? NO_BREAK_HERE : BREAK_WHY;
        this.styleButton.disabled = busy || !drawn || !this.payload?.score;
        this.styleButton.title = drawn && !this.payload?.score ? NO_STYLE_HERE : STYLE_WHY;
        this.undoButton.disabled = busy || !edits.length;
        this.songsButton.disabled = busy;
        this.renderButton.disabled = busy || this.queueingWorkflow;
        this.applyButton.disabled = busy || this.queueingWorkflow || Boolean(error);
        this.paintKnobs();
        if (this.loop && this.loop !== this.selection) this.stopSound();
        const entry = this.songEntry();
        const hasSound = Boolean(entry);
        const canPlayPick = hasSound && Boolean(this.selection);
        this.playButton.disabled = !hasSound;
        this.fitButton.disabled = !drawn || !this.view;
        this.playPickButton.disabled = !canPlayPick;
        this.loopButton.disabled = !canPlayPick;
        this.exportButton.disabled = !canPlayPick || !trackSound(entry)
            || Math.max(0, this.selection.from) >= Math.min(this.total(), this.selection.to);
        this.slider.hidden = !drawn || !this.view;
        this.pickLabel.textContent = this.selection
            ? "Selected: " + list.describeSelection(this.selection, !this.snap.checked || !this.hasScore())
            : (drawn ? "Nothing selected" : "");
        this.clearButton.hidden = !this.selection;
        this.renderButton.classList.toggle("yue2-t-wait", !busy && this.waiting());
        if (error) this.setStatus(error, true);
    }

    paintList() {
        const { edits, error } = nodeList(this.node);
        this.listBox.replaceChildren();
        if (error) return;
        if (!edits.length) {
            this.listBox.appendChild(element("div", "yue2-t-dim",
                "No edits yet: the node hands the song on as it came in."));
            return;
        }
        const count = list.barCount(this.grid());
        edits.forEach((edit, index) => {
            const row = element("div", "yue2-t-line", list.describeEdit(edit, index, count));
            if (index === edits.length - 1) row.classList.add("yue2-t-last");
            this.listBox.appendChild(row);
        });
    }

    aheadOfTheTrack(drawn, edits) {
        if (edits.length === drawn.length + 1
            && list.sameEdits(drawn, edits.slice(0, drawn.length))) return true;
        return edits.length === drawn.length && edits.length > 0
            && list.sameEdits(drawn.slice(0, -1), edits.slice(0, -1));
    }

    pendingNotes(drawn, edits) {
        if (edits.length <= drawn.length + 1) return null;
        if (!list.sameEdits(drawn, edits.slice(0, drawn.length))) return null;
        const pending = edits.slice(drawn.length);
        const score = pending[0].score;
        return pending.every((edit) => edit.op === "notes" && edit.bars && edit.score === score)
            ? pending : null;
    }

    aboutNotes(pending) {
        const places = pending.map((edit) => list.barsText(edit.bars[0], edit.bars[1]));
        const head = "New notes in " + places.join(" and ") + ": " + pending.length
            + " edits, one a place";
        const facts = pending.map((edit) => this.spanFact(edit)).filter(Boolean);
        facts.push(NOTES_SUNG, NOTES_APART, this.takeFact(pending[pending.length - 1]), SUNG_ONCE);
        return { head: head, facts: facts, label: NEXT_NOTES, why: RUN_WHY };
    }

    aboutEdit(edit, at) {
        if (list.AUDIO_EDITS.includes(edit.op)) {
            return { head: list.describeAudioEdit(edit.op, edit.seconds, edit.db), facts: [],
                     label: "Apply audio edit", why: RUN_WHY };
        }
        const head = list.describeEdit(edit, at, list.barCount(this.grid())).slice(3);
        if (edit.op === "move") {
            const facts = [this.moveFact(edit), MOVE_HOW, MOVE_SEAMS];
            return { head: head, facts: facts.filter(Boolean), label: NEXT_MOVE, why: RUN_WHY };
        }
        if (edit.op === "cut") {
            return { head: head, facts: this.cutFacts(edit), label: NEXT_CUT, why: RUN_WHY };
        }
        if (edit.op === "break") {
            const facts = [this.breakFact(edit.to, edit.length, edit.at), BREAK_SUNG, this.takeFact(edit),
                           SUNG_ONCE];
            return { head: head, facts: facts.filter(Boolean), label: NEXT_BREAK, why: RUN_WHY };
        }
        if (edit.op === "restyle") {
            const facts = [this.restyleFact(edit), STYLE_SUNG, this.takeFact(edit), SUNG_ONCE];
            return { head: head, facts: facts.filter(Boolean), label: NEXT_RESTYLE, why: RUN_WHY };
        }
        if (edit.op === "extend") {
            const facts = [this.goOnFact()];
            const sung = list.sungLines(edit.text);
            if (sung.length) facts.push("Sings: " + sung.join(" / "));
            facts.push(GO_ON_SUNG, this.takeFact(edit), SUNG_ONCE);
            return { head: head, facts: facts.filter(Boolean), label: NEXT_GO_ON, why: RUN_WHY };
        }
        if (edit.op === "words") {
            const said = [this.spanFact(edit) || (edit.smart ? WORDS_SMART : WORDS_HEARD)];
            const written = String(edit.text || "").split(/\r?\n/).filter((line) => line.trim());
            if (written.length) said.push("Sings: " + written.join(" / "));
            said.push(this.takeFact(edit));
            said.push(SUNG_ONCE);
            return { head: head, facts: said, label: NEXT_WORDS, why: RUN_WHY };
        }
        const facts = [this.spanFact(edit)];
        if (edit.op === "notes") facts.push(NOTES_SUNG);
        facts.push(this.takeFact(edit));
        facts.push(SUNG_ONCE);
        return { head: head, facts: facts.filter(Boolean),
                 label: edit.op === "notes" ? NEXT_NOTES : NEXT_RETAKE, why: RUN_WHY };
    }

    takeFact(edit) {
        if (edit.take !== null && edit.take !== undefined) {
            return "Sings take " + (edit.take + 1) + " of " + edit.takes + " and keeps it.";
        }
        if (edit.op === "break") {
            return "Plays it " + edit.takes + (edit.takes === 1 ? " time" : " times")
                + ", each take writing its own tune, and keeps one with no voice left in it.";
        }
        if (edit.op === "restyle") {
            return "Sings the song in the style " + edit.takes
                + (edit.takes === 1 ? " time" : " times")
                + (this.payload?.hears
                    ? ", hears every take, and keeps the one heard singing the most of the words "
                        + "there."
                    : ", and keeps the first take; the others are there to compare.");
        }
        if (edit.op === "extend") {
            return "Sings it " + edit.takes + (edit.takes === 1 ? " time" : " times")
                + ", each take writing its own tune, and keeps one that ends the song by itself"
                + (list.sungLines(edit.text).length
                    ? ", heard singing the most of the new words." : ".");
        }
        return "Sings it " + edit.takes + (edit.takes === 1 ? " time" : " times")
            + (edit.op === "words"
                ? ", hears every take, and keeps the one heard singing the most of the new words."
                : this.payload?.hears
                    ? ", hears every take, and keeps the one heard singing the most of the words "
                        + "there."
                    : ", and keeps the take whose join the model likes best.");
    }

    editSpan(edit) {
        if (edit.seconds) return [edit.seconds[0], edit.seconds[1]];
        const grid = this.grid();
        if (!edit.bars || !list.barCount(grid)) return null;
        return [list.lineAt(grid, edit.bars[0]), list.lineAt(grid, edit.bars[1])];
    }

    movedNames(first, stop) {
        const sections = this.grid()?.sections || [];
        const names = sections.filter((section) => section.bar >= first && section.bar < stop)
            .map((section) => section.name);
        if (!names.length) return list.barsText(first, stop);
        if (names.length === 1) return "the " + names[0];
        return "the " + names.slice(0, -1).join(", the ") + " and the " + names[names.length - 1];
    }

    movedTo(to) {
        const grid = this.grid();
        if (to >= list.barCount(grid)) return "to the end of the song";
        const section = (grid?.sections || []).find((item) => item.bar === to);
        return "before the " + (section ? section.name : "bar " + (to + 1));
    }

    moveFact(edit) {
        const grid = this.grid();
        if (!list.barCount(grid) || !edit.bars) return "";
        const from = list.lineAt(grid, edit.bars[0]);
        const to = list.lineAt(grid, edit.bars[1]);
        const moved = this.movedNames(edit.bars[0], edit.bars[1]);
        return moved.charAt(0).toUpperCase() + moved.slice(1) + ", " + list.spanText(from, to)
            + ", goes " + this.movedTo(edit.to) + ", at " + roll.clock(list.lineAt(grid, edit.to))
            + " on the track as it is drawn.";
    }

    breakFact(to, length, at = null, marked = false) {
        const grid = this.grid();
        if (!list.barCount(grid)) return "";
        const bar = list.lineAt(grid, to);
        const next = list.lineAt(grid, Math.min(list.barCount(grid), to + 1));
        const about = Math.max(0, next - bar) * length;
        const place = this.breakPlaces(to).find((item) => item.at === (at ?? null));
        return "Plays " + length + (length === 1 ? " bar " : " bars ") + list.breakBetween(grid, to)
            + " at " + roll.clock(bar)
            + ", about " + about.toFixed(1) + " s; everything after it comes in that much later."
            + (place ? " It goes in at " + tenths(place.second) + ", " + beatsText(place.beats)
                + (marked ? ", where the green mark is." : ".") : "");
    }

    breakPlaces(to) {
        const found = (this.payload?.breaks || []).find((item) => item.bar === to);
        return found && Array.isArray(found.places) ? found.places : [];
    }

    breakPlace() {
        if (!this.breaking) return null;
        const places = this.breakPlaces(this.breaking.to);
        return places.find((place) => place.at === this.breaking.at) || null;
    }

    goOnFact() {
        const at = this.payload?.goes_on;
        if (!at) return "";
        return "The song goes on from " + roll.clock(at.second) + ", bar " + (at.bar + 1)
            + ", where its singing ends.";
    }

    spanFact(edit) {
        const span = this.editSpan(edit);
        if (!span) return "";
        return list.spanText(span[0], span[1]) + ", " + roll.clock(Math.max(0, span[1] - span[0]))
            + " of the song.";
    }

    cutFacts(edit) {
        const span = this.editSpan(edit);
        const said = [];
        if (span) {
            const gone = Math.max(0, span[1] - span[0]);
            said.push("Takes out " + list.spanText(span[0], span[1]) + " -- " + roll.clock(gone)
                + " of the song. What is left plays "
                + roll.clock(Math.max(0, this.total() - gone)) + ".");
            const words = this.wordsCut(span[0], span[1]);
            if (words.sections.length) {
                said.push("Empties " + words.sections.join(", ")
                    + ", whose words leave the lyrics with it.");
            }
            if (words.lines.length) {
                const shown = words.lines.slice(0, 4).join(" / ");
                said.push("The words it takes: " + shown
                    + (words.lines.length > 4 ? " ... and " + (words.lines.length - 4) + " more"
                        : ""));
            }
        }
        said.push(CUT_MOVES);
        return said;
    }

    wordsCut(from, to) {
        const sections = this.grid()?.sections || [];
        const emptied = [];
        sections.forEach((section, index) => {
            const stop = sections[index + 1] ? sections[index + 1].start
                : Math.max(section.end, this.total());
            if (section.start >= from - 0.02 && stop <= to + 0.02) {
                emptied.push(list.sectionName(section) || "the lines with no tag");
            }
        });
        const lines = [];
        const timed = this.timedLines();
        if (timed) {
            for (const [number, start, stop] of timed) {
                const where = this.whereLine(number);
                const middle = (start + stop) / 2;
                if (!where || middle < from || middle > to) continue;
                const said = this.blocks[where.block].block.lines[where.line];
                if (said && /\p{L}/u.test(said)) lines.push(said.trim());
            }
            return { sections: emptied, lines };
        }
        const first = this.wordAt(from);
        const last = this.wordAt(Math.max(from, to - 0.01));
        if (first && last && last.block >= first.block) {
            for (let at = first.block; at <= last.block; at += 1) {
                const row = this.blocks[at];
                if (!row) continue;
                const said = row.block.lines;
                const start = at === first.block ? Math.max(0, first.line) : 0;
                const end = at === last.block ? Math.max(0, last.line) : said.length - 1;
                for (let line = start; line <= end && line < said.length; line += 1) {
                    if (said[line] && /\p{L}/u.test(said[line])) lines.push(said[line].trim());
                }
            }
        }
        return { sections: emptied, lines };
    }

    nextWork() {
        const { edits, error } = nodeList(this.node);
        if (error) return null;
        const answered = list.readEdits(this.payload?.edits || "", nodeTakes(this.node));
        const drawn = answered.error ? [] : answered.edits;
        const last = edits.length ? edits[edits.length - 1] : null;
        if (!this.payload) {
            if (last) return this.aboutEdit(last, edits.length - 1);
            return nodeSong(this.node) || audioJoined(this.node)
                ? { head: "The track is not drawn yet.", facts: [OPEN_SAID], label: NEXT_OPEN,
                    why: RUN_WHY }
                : null;
        }
        if (!list.sameEdits(drawn, edits)) {
            const pending = this.pendingNotes(drawn, edits);
            if (pending) return this.aboutNotes(pending);
            if (last && this.aheadOfTheTrack(drawn, edits)) {
                return this.aboutEdit(last, edits.length - 1);
            }
            const changed = changedEdits(drawn, edits);
            if (changed.length && changed.every((edit) => list.AUDIO_EDITS.includes(edit.op))) {
                return { head: "Audio edits to apply.", facts: [], label: "Apply audio edits",
                         why: RUN_WHY };
            }
            return { head: "The list and the track no longer say the same thing.",
                     facts: [CATCHUP_SAID], label: NEXT_CATCHUP, why: RUN_WHY };
        }
        if (this.take === BEFORE && this.payload.before && last && this.sameEdit()) {
            return { head: "The song as it was, without the last edit, is on the track.",
                     facts: [WAS_SAID], label: NEXT_DROP, why: DROP_WHY,
                     act: () => this.dropLast() };
        }
        if (last && singsAgain(last.op)) {
            const kept = last.take === null || last.take === undefined ? null : last.take;
            const chosen = this.payload.chosen === null || this.payload.chosen === undefined
                ? null : this.payload.chosen;
            if (kept !== null && chosen !== null && kept !== chosen) {
                return { head: "Take " + (kept + 1) + " is chosen, take " + (chosen + 1)
                             + " is what the node hands on.",
                         facts: [KEPT_ELSEWHERE], label: NEXT_CHOOSE, why: RUN_WHY };
            }
        }
        return null;
    }

    paintNext() {
        const work = this.nextWork();
        if (!work) return;
        const box = element("div", "yue2-t-next");
        box.appendChild(element("div", "yue2-t-nexthead", work.head));
        for (const said of work.facts) box.appendChild(element("div", "yue2-t-dim", said));
        const go = element("button", "yue2-t-go", work.label);
        go.title = work.why;
        go.disabled = this.working;
        go.addEventListener("click", () => (work.act ? work.act() : this.render()));
        box.appendChild(go);
        this.takesRow.appendChild(box);
    }

    paintTakes() {
        this.takesRow.replaceChildren();
        this.paintNext();
        const takes = this.payload?.takes || [];
        if (!takes.length || !singsAgain(this.payload?.kind)) return;
        const { edits } = nodeList(this.node);
        const last = edits.length - 1;
        const same = this.sameEdit();
        const mine = same && last >= 0 && singsAgain(edits[last].op);
        const shown = this.shownTake();
        const going = this.payload.kind === "extend";
        const playing = this.payload.kind === "break";
        const words = this.payload.kind === "words" || going;
        const head = element("div", "yue2-t-takehead");
        const where = !this.payload.at ? ""
            : going || playing ? roll.clock(this.payload.at[0])
                : list.spanText(this.payload.at[0], this.payload.at[1], words);
        head.appendChild(element("span", "", (going ? "Takes of the song going on from "
            : playing ? "Takes of the break at "
            : words ? "Takes of the new words at "
            : this.payload.kind === "notes" ? "Takes of the new notes at "
            : this.payload.kind === "restyle" ? "Takes of the new style at "
            : "Takes of the retake at ")
            + where + " -- the one chosen is the track above, so playing compares them in place."));
        this.takesRow.appendChild(head);
        if (!same) this.takesRow.appendChild(element("div", "yue2-t-warn", OTHER_LIST));
        if (takes.some((take) => take.sung === false)) {
            this.takesRow.appendChild(element("div", "yue2-t-dim", GONE_WITH_SESSION));
        }
        const was = this.payload.before;
        if (was) {
            const row = element("label", "yue2-t-take yue2-t-was");
            row.title = WAS_WHY + (was.said ? "\n\nHeard there before: " + was.said : "");
            const box = document.createElement("input");
            box.type = "radio";
            box.name = "yue2-take-" + this.node.id;
            box.checked = Boolean(shown) && shown.index === BEFORE;
            box.disabled = this.working;
            box.addEventListener("change", () => this.showTake(BEFORE));
            row.appendChild(box);
            row.appendChild(element("span", "yue2-t-takename", WAS_NAME));
            row.appendChild(element("span", "yue2-t-dim", wasFacts(was, this.payload.kind)));
            const heard = heardFacts(was);
            if (heard) {
                const tag = element("span", "yue2-t-heard", heard);
                tag.title = HEARD_BEFORE + (was.said ? "\n\nHeard: " + was.said : "")
                    + (this.payload.asked ? "\n\nThe words there: " + this.payload.asked : "");
                row.appendChild(tag);
            }
            this.takesRow.appendChild(row);
        }
        const heardAny = takes.some((take) => Array.isArray(take.heard));
        for (const take of takes) {
            const gone = take.sung === false;
            const row = element(gone ? "div" : "label", "yue2-t-take");
            if (gone) {
                row.appendChild(element("span", "yue2-t-takegap", ""));
            } else {
                const box = document.createElement("input");
                box.type = "radio";
                box.name = "yue2-take-" + this.node.id;
                box.checked = Boolean(shown) && take.index === shown.index;
                box.disabled = this.working;
                box.addEventListener("change", () => this.showTake(take.index));
                row.appendChild(box);
            }
            row.appendChild(element("span", "yue2-t-takename", "Take " + (take.index + 1)));
            row.appendChild(element("span", "yue2-t-dim", takeFacts(take, this.payload.kind)));
            const voice = voiceFacts(take);
            if (voice) {
                const tag = element("span", take.voiced ? "yue2-t-warn" : "yue2-t-heard", voice);
                tag.title = VOICE_LEFT_WHY;
                row.appendChild(tag);
            }
            const heard = heardFacts(take);
            if (heard) {
                const tag = element("span", take.mumbled ? "yue2-t-warn" : "yue2-t-heard", heard);
                tag.title = (words ? HEARD_WHY : HEARD_AGAIN)
                    + (take.said ? "\n\nHeard: " + take.said : "")
                    + (!words && this.payload.asked
                        ? "\n\nThe words there: " + this.payload.asked : "");
                row.appendChild(tag);
            }
            if (take.kept) {
                const mark = element("span", "yue2-t-dim", "the model's pick");
                mark.title = going ? PICK_GO_ON : playing ? PICK_BREAK
                    : (words ? PICK_WORDS : heardAny ? PICK_HEARD : PICK_JOIN);
                row.appendChild(mark);
            }
            if (take.flagged) {
                const flag = element("span", "yue2-t-warn", "may be heard");
                flag.title = "This take joins the old song further below the song's own join here "
                    + "than the takes that sounded right did on the stand. Listen to it, ask for "
                    + "another take, or select a wider stretch.";
                row.appendChild(flag);
            }
            if (gone) {
                const sing = element("button", "yue2-t-small", "Sing it");
                sing.title = "Keep this take instead, and sing it on the next run. It is the only "
                    + "one sung, and its seed has not changed, so it comes back the take it was.";
                sing.disabled = this.working || !mine;
                sing.addEventListener("click", () => this.singTake(take.index));
                row.appendChild(sing);
            }
            this.takesRow.appendChild(row);
        }
        const foot = element("div", "yue2-t-takefoot");
        const more = element("button", "yue2-t-small", "More takes");
        more.title = "Ask for one more take of this edit. The takes already sung are kept, so "
            + "only the new one is sung.";
        more.disabled = this.working || !mine || edits[last].takes >= list.MAX_TAKES;
        more.addEventListener("click", () => this.moreTakes());
        foot.appendChild(more);
        this.takesRow.appendChild(foot);
    }

    paintWords() {
        this.styleLoras?.dispose();
        this.styleLoras = null;
        this.words.replaceChildren();
        this.blocks = [];
        this.paired = [];
        this.marked = "";
        const text = this.payload?.lyrics || "";
        this.goArea = null;
        this.styleArea = null;
        if (!text.trim() && !this.going && !this.breaking && !this.restyling) {
            this.words.hidden = true;
            this.split.hidden = true;
            return;
        }
        this.words.hidden = false;
        this.split.hidden = false;
        const head = element("div", "yue2-t-wordhead");
        head.appendChild(element("span", "yue2-t-grow", "Words"));
        const take = this.shownTake();
        const files = list.lyricFiles(this.payload, take);
        for (const format of ["lrc", "srt"]) {
            const button = element("button", "yue2-t-small", format.toUpperCase());
            button.type = "button";
            button.disabled = !files;
            button.title = files
                ? "Download " + (format === "lrc" ? "synced lyrics" : "subtitles")
                    + " for the entire version on the track, including its current take."
                : "No saved line times for this version. Render on GPU with Qwen3-ForcedAligner installed.";
            button.addEventListener("click", () => this.exportLyrics(format, files[format]));
            head.appendChild(button);
        }
        this.words.appendChild(head);
        if (this.breaking) this.words.appendChild(this.breakBox());
        if (this.restyling) this.words.appendChild(this.styleBox());
        const raw = this.rawLines();
        let at = 0;
        this.wordArea = null;
        for (const block of parseLyrics(text)) {
            const row = { block, tag: null, lines: [], numbers: [] };
            if (block.tag) {
                row.tag = element("div", "yue2-t-tag",
                    "[" + block.tag + (block.number ? " " + block.number : "") + "]");
                this.words.appendChild(row.tag);
            }
            for (const line of block.lines) {
                while (at < raw.length && raw[at].trim() !== line) at += 1;
                const number = at < raw.length ? at : -1;
                at += 1;
                const said = element("div", "yue2-t-word", line || " ");
                if (number >= 0 && /\p{L}|\p{N}/u.test(line)) {
                    const at = row.lines.length;
                    const block = this.blocks.length;
                    said.classList.add("yue2-t-writable");
                    said.title = WORDS_HOW + "\n\n"
                        + (this.lineTime(number) ? WORDS_WHERE_HEARD : WORDS_WHERE);
                    said.addEventListener("click", (event) => this.pickLine(number, event));
                    said.addEventListener("pointerenter", () => this.overWords(block, at));
                    said.addEventListener("pointerleave", () => this.overWords(null, null));
                }
                if (this.editing && number >= this.editing.first && number < this.editing.stop) {
                    if (number === this.editing.first) this.words.appendChild(this.wordBox());
                    said.hidden = true;
                }
                row.lines.push(said);
                row.numbers.push(number);
                this.words.appendChild(said);
            }
            this.blocks.push(row);
        }
        if (this.going) this.words.appendChild(this.goBox());
        this.pairWords();
        this.words.title = this.timedLines() ? WORDS_TIMED
            : (!(this.grid()?.sections || []).length ? WORDS_NO_SCORE
                : (WORDS_SAID[this.pairedBy] || WORDS_UNPAIRED));
        this.markWords();
        this.fitArea();
        if (this.knobsRow) this.paintKnobs();
    }

    overWords(block, line) {
        const over = block === null ? null : { block, line };
        const was = this.overSaid;
        if ((was === null) === (over === null)
            && (over === null || (was.block === over.block && was.line === over.line))) return;
        this.overSaid = over;
        this.draw();
    }

    timedLines() {
        const take = this.shownTake();
        const lines = take ? take.lines : this.payload?.lines;
        return Array.isArray(lines) && lines.length ? lines : null;
    }

    lineTime(number) {
        return (this.timedLines() || []).find((span) => span[0] === number) || null;
    }

    lineSpan(block, line) {
        const row = this.blocks[block];
        if (row && this.timedLines()) {
            const numbers = line < 0 ? row.numbers : [row.numbers[line]];
            const spans = numbers.map((number) => this.lineTime(number)).filter(Boolean);
            if (spans.length) {
                return [Math.min(...spans.map((span) => span[1])),
                        Math.max(...spans.map((span) => span[2]))];
            }
        }
        return this.guessedSpan(block, line);
    }

    guessedSpan(block, line) {
        const sections = this.grid()?.sections || [];
        const row = this.blocks[block];
        const index = this.paired.indexOf(block);
        if (!sections.length || !row || index < 0) return null;
        const section = sections[index];
        const stop = sections[index + 1] ? sections[index + 1].start
            : Math.max(section.end, this.total());
        const from = typeof section.sung === "number" && section.sung > section.start
            ? section.sung : section.start;
        if (!row.lines.length || stop <= from) return null;
        if (line < 0) return [from, stop];
        const step = (stop - from) / row.lines.length;
        return [from + step * line, from + step * (line + 1)];
    }

    whereLine(number) {
        for (let block = 0; block < this.blocks.length; block += 1) {
            const at = this.blocks[block].numbers.indexOf(number);
            if (at >= 0) return { block, line: at };
        }
        return null;
    }

    saidSpan() {
        if (this.breaking && !this.overSaid && list.barCount(this.grid())) {
            const place = this.breakPlace();
            const line = place ? place.second : list.lineAt(this.grid(), this.breaking.to);
            return [Math.max(0, line - 0.15), Math.min(this.total(), line + 0.15)];
        }
        const going = this.going && this.payload?.goes_on;
        if (going && !this.overSaid) return [going.second, Math.max(going.second, this.total())];
        let over = this.overSaid;
        if (!over && this.editing) {
            const first = this.whereLine(this.editing.first);
            const last = this.whereLine(this.editing.stop - 1);
            if (first && last) {
                const a = this.lineSpan(first.block, first.line);
                const b = this.lineSpan(last.block, last.line);
                if (a && b) return [Math.min(a[0], b[0]), Math.max(a[1], b[1])];
            }
            return null;
        }
        return over ? this.lineSpan(over.block, over.line) : null;
    }

    rawLines() {
        return String(this.payload?.lyrics || "").replace(/\r\n?/g, "\n").split("\n");
    }

    linesText(first, stop) {
        return this.rawLines().slice(first, stop).map((line) => line.trim()).join("\n");
    }

    tagLine(line) {
        const said = String(line === null || line === undefined ? "" : line).trim();
        return Boolean(said) && /^\[[^\]]*\]$/.test(said);
    }

    pickLine(number, event) {
        if (this.working) return;
        const held = this.editing;
        if (event && event.shiftKey && held) {
            const first = Math.min(held.first, number);
            const stop = Math.max(held.stop, number + 1);
            if (this.rawLines().slice(first, stop).some((line) => this.tagLine(line))) {
                this.setStatus(WORDS_APART, true);
                return;
            }
            if (number >= held.stop) {
                this.editing = { first: held.first, stop: number + 1,
                                 text: [held.text, this.linesText(held.stop, number + 1)]
                                     .filter((part) => part !== "").join("\n") };
            } else if (number < held.first) {
                this.editing = { first: number, stop: held.stop,
                                 text: [this.linesText(number, held.first), held.text]
                                     .filter((part) => part !== "").join("\n") };
            }
        } else if (held && held.first === number && held.stop === number + 1) {
            this.editing = null;
        } else {
            this.editing = { first: number, stop: number + 1,
                             text: this.linesText(number, number + 1) };
        }
        if (this.editing) {
            this.breaking = null;
            this.restyling = null;
        }
        this.paintWords();
        if (this.wordArea) {
            this.wordArea.focus();
            const end = this.wordArea.value.length;
            this.wordArea.setSelectionRange(end, end);
        }
    }

    fitArea() {
        this.fitBox(this.wordArea);
        this.fitBox(this.goArea);
    }

    fitBox(area) {
        if (!area) return;
        area.style.height = "auto";
        area.style.height = Math.min(WORDS_TALL, Math.max(WORDS_SHORT, area.scrollHeight + 2))
            + "px";
    }

    wordBox() {
        const box = element("div", "yue2-t-wordbox");
        const area = document.createElement("textarea");
        area.className = "yue2-t-wordarea";
        area.rows = 1;
        area.value = this.editing.text;
        area.spellcheck = false;
        area.addEventListener("input", () => {
            if (this.editing) this.editing.text = area.value;
            this.fitArea();
        });
        area.addEventListener("keydown", (event) => {
            if (event.key === "Escape") {
                event.stopPropagation();
                this.stopEditing();
            } else if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
                event.preventDefault();
                this.singWords();
            }
        });
        box.appendChild(area);
        this.wordArea = area;
        const row = element("div", "yue2-t-wordrow");
        const go = element("button", "yue2-t-go", NEXT_WORDS);
        const tick = element("label", "yue2-t-wordrow yue2-t-tickrow");
        const smart = element("input");
        smart.type = "checkbox";
        smart.checked = this.editing.smart !== false;
        tick.append(smart, document.createTextNode("Smart Replace"));
        box.appendChild(tick);
        go.disabled = this.working;
        go.addEventListener("click", () => this.singWords());
        row.appendChild(go);
        const stop = element("button", "", "Cancel");
        stop.addEventListener("click", () => this.stopEditing());
        row.appendChild(stop);
        box.appendChild(row);
        const why = element("div", "yue2-t-wordwhy");
        const hint = element("div");
        why.appendChild(hint);
        this.updateWordRange = () => {
            const eligible = !this.selection && this.editing.stop === this.editing.first + 1;
            tick.style.display = eligible ? "" : "none";
            go.title = this.selection ? WORDS_PICKED
                : eligible && smart.checked ? WORDS_SMART : WORDS_HEARD;
            hint.textContent = go.title;
        };
        smart.addEventListener("change", () => {
            this.editing.smart = smart.checked;
            this.updateWordRange();
        });
        this.updateWordRange();
        why.appendChild(element("div", "yue2-t-wordknobs", WORDS_KNOBS));
        box.appendChild(why);
        return box;
    }

    goBox() {
        const box = element("div", "yue2-t-wordbox yue2-t-gobox");
        box.appendChild(element("div", "yue2-t-tag", "After the last line"));
        const area = document.createElement("textarea");
        area.className = "yue2-t-wordarea";
        area.rows = 3;
        area.value = this.going.text;
        area.placeholder = "[Chorus]";
        area.spellcheck = false;
        area.addEventListener("input", () => {
            if (this.going) this.going.text = area.value;
            this.fitBox(area);
        });
        area.addEventListener("keydown", (event) => {
            if (event.key === "Escape") {
                event.stopPropagation();
                this.stopGoing();
            } else if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
                event.preventDefault();
                this.singOn();
            }
        });
        box.appendChild(area);
        this.goArea = area;
        const row = element("div", "yue2-t-wordrow");
        const go = element("button", "yue2-t-go", NEXT_GO_ON);
        go.title = GO_ON_WHY;
        go.disabled = this.working;
        go.addEventListener("click", () => this.singOn());
        row.appendChild(go);
        const last = list.lastSung(this.payload?.lyrics || "");
        const again = element("button", "", GO_ON_AGAIN);
        again.title = GO_ON_AGAIN_WHY;
        again.disabled = !last;
        again.addEventListener("click", () => {
            if (!this.going) return;
            this.going.text = last;
            area.value = last;
            this.fitBox(area);
            area.focus();
        });
        row.appendChild(again);
        const stop = element("button", "", "Cancel");
        stop.addEventListener("click", () => this.stopGoing());
        row.appendChild(stop);
        box.appendChild(row);
        const why = element("div", "yue2-t-wordwhy", [GO_ON_HOW, this.goOnFact()]
            .filter(Boolean).join(" "));
        why.appendChild(element("div", "yue2-t-wordknobs", WORDS_KNOBS));
        box.appendChild(why);
        return box;
    }

    openGoOn() {
        const why = this.whyNotGoOn();
        if (why) {
            this.setStatus(why, true);
            return;
        }
        this.editing = null;
        this.wordArea = null;
        this.breaking = null;
        this.restyling = null;
        if (!this.going) this.going = { text: "" };
        this.paintWords();
        this.paintKnobs();
        this.draw();
        if (this.goArea) {
            this.goArea.focus();
            this.goArea.scrollIntoView?.({ block: "nearest" });
        }
        this.setStatus(GO_ON_HOW);
    }

    breakBox() {
        const box = element("div", "yue2-t-wordbox yue2-t-gobox yue2-t-breakbox");
        box.appendChild(element("div", "yue2-t-tag", "A break"));
        const grid = this.grid();
        const moves = element("div", "yue2-t-wordrow yue2-t-nudges");
        const earlier = element("button", "yue2-t-nudge", "\u2190");
        earlier.title = BREAK_EARLIER;
        earlier.addEventListener("click", () => this.nudgeBreak(-1));
        moves.appendChild(earlier);
        const later = element("button", "yue2-t-nudge", "\u2192");
        later.title = BREAK_LATER;
        later.addEventListener("click", () => this.nudgeBreak(1));
        moves.appendChild(later);
        this.breakWhere = element("span", "yue2-t-dim", "");
        moves.appendChild(this.breakWhere);
        box.appendChild(moves);
        this.breakArrows = [earlier, later];
        const row = element("div", "yue2-t-wordrow");
        const bars = document.createElement("input");
        bars.type = "number";
        bars.className = "yue2-t-seed";
        bars.min = String(list.BREAK_BARS[0]);
        bars.max = String(list.BREAK_BARS[1]);
        bars.step = "1";
        bars.value = String(this.breaking.length);
        bars.title = BREAK_BARS_WHY;
        bars.addEventListener("change", () => {
            const wanted = Math.round(Number(bars.value));
            if (!this.breaking) return;
            this.breaking.length = Number.isFinite(wanted)
                ? Math.max(list.BREAK_BARS[0], Math.min(list.BREAK_BARS[1], wanted))
                : list.BREAK_LENGTH;
            bars.value = String(this.breaking.length);
            this.paintBreakFact();
        });
        bars.addEventListener("keydown", (event) => this.breakKey(event));
        row.appendChild(bars);
        row.appendChild(element("span", "yue2-t-dim", "bars between"));
        const before = document.createElement("select");
        before.title = BREAK_BEFORE_WHY;
        for (const bar of list.breakLines(grid)) {
            const option = document.createElement("option");
            option.value = String(bar);
            option.textContent = list.breakPair(grid, bar) + ", " + roll.clock(list.lineAt(grid, bar));
            option.title = list.breakBetween(grid, bar) + ", bar " + (bar + 1);
            before.appendChild(option);
        }
        before.value = String(this.breaking.to);
        before.addEventListener("change", () => {
            if (!this.breaking) return;
            this.breaking.to = Number(before.value);
            this.breaking.at = null;
            this.paintBreakFact();
            this.draw();
        });
        before.addEventListener("keydown", (event) => this.breakKey(event));
        row.appendChild(before);
        box.appendChild(row);
        this.breakBars = bars;
        const buttons = element("div", "yue2-t-wordrow");
        const go = element("button", "yue2-t-go", NEXT_BREAK);
        go.title = BREAK_WHY;
        go.disabled = this.working;
        go.addEventListener("click", () => this.putBreak());
        buttons.appendChild(go);
        const stop = element("button", "", "Cancel");
        stop.addEventListener("click", () => this.stopBreaking());
        buttons.appendChild(stop);
        box.appendChild(buttons);
        this.breakWhy = element("div", "yue2-t-wordwhy", "");
        box.appendChild(this.breakWhy);
        this.paintBreakFact();
        return box;
    }

    paintBreakFact() {
        if (!this.breakWhy || !this.breaking) return;
        this.breakWhy.replaceChildren();
        const places = this.breakPlaces(this.breaking.to);
        this.breakWhy.appendChild(document.createTextNode(
            [BREAK_HOW, this.breakFact(this.breaking.to, this.breaking.length, this.breaking.at, true),
             places.length > 1 ? BREAK_ARROWS : ""].filter(Boolean).join(" ")));
        this.breakWhy.appendChild(element("div", "yue2-t-wordknobs", WORDS_KNOBS));
        const place = this.breakPlace();
        if (this.breakWhere) this.breakWhere.textContent = place ? "in at " + tenths(place.second) : "";
        if (this.breakArrows) {
            const now = places.indexOf(place);
            this.breakArrows[0].disabled = now <= 0;
            this.breakArrows[1].disabled = now < 0 || now >= places.length - 1;
        }
    }

    nudgeBreak(step) {
        if (!this.breaking) return;
        const places = this.breakPlaces(this.breaking.to);
        const now = places.indexOf(this.breakPlace());
        const next = now < 0 ? null : places[now + step];
        if (!next) return;
        this.breaking.at = next.at;
        this.paintBreakFact();
        this.draw();
    }

    breakKey(event) {
        if (event.key === "Escape") {
            event.stopPropagation();
            this.stopBreaking();
        } else if (event.key === "Enter") {
            event.preventDefault();
            event.target.dispatchEvent(new Event("change"));
            this.putBreak();
        }
    }

    breakBefore() {
        return list.breakLineFor(this.grid(), this.selection);
    }

    openBreak() {
        const why = this.whyNotBreak();
        if (why) {
            this.setStatus(why, true);
            return;
        }
        const to = this.breakBefore();
        if (to === null) {
            this.setStatus(NO_BREAK_HERE, true);
            return;
        }
        this.editing = null;
        this.wordArea = null;
        this.going = null;
        this.goArea = null;
        this.restyling = null;
        this.breaking = { to, length: this.breaking ? this.breaking.length : list.BREAK_LENGTH,
                          at: null };
        this.paintWords();
        this.paintKnobs();
        this.draw();
        if (this.breakBars) {
            this.breakBars.focus();
            this.breakBars.scrollIntoView?.({ block: "nearest" });
        }
        this.setStatus(BREAK_HOW);
    }

    stopBreaking() {
        if (!this.breaking) return false;
        this.breaking = null;
        this.breakBars = null;
        this.breakWhy = null;
        this.breakArrows = null;
        this.breakWhere = null;
        this.paintWords();
        this.paintKnobs();
        this.draw();
        return true;
    }

    putBreak() {
        if (!this.breaking || this.working) return;
        const why = this.whyNotBreak();
        if (why) {
            this.setStatus(why, true);
            return;
        }
        const { edits, error } = nodeList(this.node);
        if (error) {
            this.setStatus(error, true);
            return;
        }
        const made = list.breakFor(this.breaking.to, this.breaking.length, nodeTakes(this.node),
            this.knobs.seed, { vary: this.knobs.vary, guide: this.knobs.guide }, this.breaking.at);
        writeList(this.node, [...edits, made]);
        paintSummary(this.node);
        this.breaking = null;
        this.breakBars = null;
        this.breakWhy = null;
        this.breakArrows = null;
        this.breakWhere = null;
        this.selection = null;
        this.refresh();
        this.setStatus(list.describeEdit(made, edits.length).slice(3) + " is on the list. "
            + BY_ITSELF);
    }

    whyNotBreak() {
        if (!this.payload) return NOT_DRAWN;
        if (!list.breakLines(this.grid()).length) return NO_BREAK_HERE;
        const drawn = list.readEdits(this.payload.edits || "", nodeTakes(this.node));
        const mine = nodeList(this.node);
        if (drawn.error) return "";
        if (mine.error) return mine.error;
        const spelled = (edit) => list.writeEdits([{ ...edit, take: null }]);
        let shared = 0;
        while (shared < drawn.edits.length && shared < mine.edits.length
            && spelled(drawn.edits[shared]) === spelled(mine.edits[shared])) shared += 1;
        const apart = drawn.edits.slice(shared).concat(mine.edits.slice(shared));
        return apart.some((edit) => edit.op === "cut" || edit.op === "extend"
            || edit.op === "move" || edit.op === "break" || edit.op === "restyle")
            ? RENDER_FIRST_BREAK : "";
    }

    styleChoice(row, why, choices, value, chosen) {
        const box = document.createElement("select");
        box.title = why;
        for (const [option, said] of choices) {
            const item = document.createElement("option");
            item.value = String(option);
            item.textContent = said;
            box.appendChild(item);
        }
        box.value = String(value);
        box.addEventListener("change", () => {
            if (!this.restyling) return;
            chosen(box.value);
            this.paintStyleFact();
        });
        box.addEventListener("keydown", (event) => {
            if (event.key === "Escape") {
                event.stopPropagation();
                this.stopStyling();
            }
        });
        row.appendChild(box);
        return box;
    }

    styleBox() {
        const box = element("div", "yue2-t-wordbox yue2-t-gobox yue2-t-stylebox");
        box.appendChild(element("div", "yue2-t-tag", "Another style"));
        const area = document.createElement("textarea");
        area.className = "yue2-t-wordarea";
        area.rows = 3;
        area.value = this.restyling.style;
        area.placeholder = this.payload?.style || "";
        area.spellcheck = false;
        area.title = STYLE_HOW;
        area.addEventListener("input", () => {
            if (this.restyling) this.restyling.style = area.value;
            this.fitBox(area);
        });
        area.addEventListener("keydown", (event) => {
            if (event.key === "Escape") {
                event.stopPropagation();
                this.stopStyling();
            } else if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
                event.preventDefault();
                this.putStyle();
            }
        });
        box.appendChild(area);
        this.styleArea = area;
        const row = element("div", "yue2-t-wordrow");
        this.styleChoice(row, STYLE_MELODY_WHY, [["same", "Same notes"], ["new", "New melody"]],
            this.restyling.melody, (value) => { this.restyling.melody = value; });
        this.styleChoice(row, STYLE_VOICE_WHY,
            [[0, "Voice where it is"], [-1, "An octave down"], [1, "An octave up"]],
            this.restyling.octave, (value) => { this.restyling.octave = Number(value); });
        box.appendChild(row);
        const adapters = element("div", "yue2-t-wordrow");
        adapters.appendChild(element("span", "yue2-t-dim", "LoRA"));
        const ownRows = loraEditor(this.restyling.loras, (rows) => {
            if (!this.restyling) return;
            this.restyling.loras = rows;
            this.paintStyleFact();
        });
        this.styleLoras = ownRows;
        ownRows.element.hidden = this.restyling.loraMode !== "custom";
        if (this.restyling.loraMode === "custom") ownRows.refresh();
        this.styleChoice(adapters, "LoRAs for this edit",
            [["inherit", "As in the original song"], ["custom", "Choose for this edit"],
                ["none", "Without LoRA"]], this.restyling.loraMode, (value) => {
                this.restyling.loraMode = value;
                ownRows.element.hidden = value !== "custom";
                if (value === "custom") ownRows.refresh();
            });
        box.append(adapters, ownRows.element);
        box.appendChild(element("div", "yue2-t-dim",
            "Only this edit. Put any LoRA trigger words into the style above."));
        const others = list.sameSections(this.grid(), this.restyling.selection);
        if (others.length) {
            const named = list.sectionStretch(this.grid(), this.restyling.selection).name;
            const line = element("label", "yue2-t-wordrow yue2-t-tickrow yue2-t-dim");
            line.title = STYLE_ALSO_WHY;
            const tick = document.createElement("input");
            tick.type = "checkbox";
            tick.checked = this.restyling.also;
            tick.addEventListener("change", () => {
                if (!this.restyling) return;
                this.restyling.also = tick.checked;
                this.paintStyleFact();
                this.draw();
            });
            line.appendChild(tick);
            const many = others.length === 1 ? named : others.length + " " + named + "s";
            line.appendChild(element("span", "yue2-t-grow",
                "and the other " + many + ", in the same voice"));
            box.appendChild(line);
        }
        const buttons = element("div", "yue2-t-wordrow");
        const go = element("button", "yue2-t-go", NEXT_STYLE);
        go.title = STYLE_WHY;
        go.disabled = this.working;
        go.addEventListener("click", () => this.putStyle());
        buttons.appendChild(go);
        const stop = element("button", "", "Cancel");
        stop.addEventListener("click", () => this.stopStyling());
        buttons.appendChild(stop);
        box.appendChild(buttons);
        this.styleWhy = element("div", "yue2-t-wordwhy", "");
        box.appendChild(this.styleWhy);
        this.paintStyleFact();
        return box;
    }

    styledEdit() {
        if (!this.restyling) return null;
        const chosen = this.restyling.selection;
        const also = this.restyling.also ? list.sameSections(this.grid(), chosen) : [];
        return list.restyleFor(chosen, also, this.restyling.style, this.restyling.melody,
            this.restyling.octave, nodeTakes(this.node), this.knobs.seed,
            { vary: this.knobs.vary, guide: this.knobs.guide,
                loras: this.restyling.loraMode === "none" ? []
                    : this.restyling.loraMode === "custom" ? this.restyling.loras : null });
    }

    paintStyleFact() {
        if (!this.styleWhy || !this.restyling) return;
        this.styleWhy.replaceChildren();
        const edit = this.styledEdit();
        const whole = list.wholeSections(this.grid(), edit.bars[0], edit.bars[1]);
        this.styleWhy.appendChild(document.createTextNode(
            [this.restyleFact(edit, false), list.adapterText(edit) + ".",
                edit.melody === "new" && !whole ? NEW_WHOLE : STYLE_HOW]
                .filter(Boolean).join(" ")));
        this.styleWhy.appendChild(element("div", "yue2-t-wordknobs", WORDS_KNOBS));
    }

    restyleFact(edit, named = true) {
        const grid = this.grid();
        if (!list.barCount(grid) || !edit.bars) return "";
        const spans = [edit.bars].concat(edit.also || []).sort((one, two) => one[0] - two[0])
            .map((bars) => list.spanText(list.lineAt(grid, bars[0]), list.lineAt(grid, bars[1])));
        return "Sings " + spans.join(" and ") + (named ? " in the style " + list.restyleTitle(edit)
            : " in the new style")
            + (edit.melody === "new" ? ", to a melody the model writes for it"
                : ", to the song's own notes")
            + (edit.octave < 0 ? ", an octave lower" : edit.octave > 0 ? ", an octave higher" : "")
            + ".";
    }

    whyNotStyle() {
        if (!this.payload) return NOT_DRAWN;
        if (!this.payload.score) return NO_STYLE_HERE;
        const chosen = this.selection;
        if (!chosen || chosen.first === null || chosen.first === undefined) return STYLE_SELECT;
        return list.whyNotEdit(this.selection, this.total()) || this.whyNotMore(this.selection);
    }

    openStyle() {
        const why = this.whyNotStyle();
        if (why) {
            this.setStatus(why, true);
            return;
        }
        this.editing = null;
        this.wordArea = null;
        this.going = null;
        this.goArea = null;
        this.stopBreaking();
        const kept = this.restyling;
        this.restyling = { selection: { ...this.selection },
                           style: kept ? kept.style : String(this.payload?.style || ""),
                           melody: kept ? kept.melody : "same",
                           octave: kept ? kept.octave : 0, also: kept ? kept.also : true,
                           loraMode: kept ? kept.loraMode : "inherit",
                           loras: (kept ? kept.loras : this.payload?.loras || [])
                               .map((entry) => ({ ...entry })) };
        this.paintWords();
        this.paintKnobs();
        this.draw();
        if (this.styleArea) {
            this.styleArea.focus();
            this.styleArea.scrollIntoView?.({ block: "nearest" });
        }
        this.setStatus(STYLE_HOW);
    }

    stopStyling() {
        if (!this.restyling) return false;
        this.restyling = null;
        this.styleArea = null;
        this.styleWhy = null;
        this.paintWords();
        this.paintKnobs();
        this.draw();
        return true;
    }

    putStyle() {
        if (!this.restyling || this.working) return;
        const made = this.styledEdit();
        if (!made.style) {
            this.setStatus("Write the style to sing these bars in first.", true);
            return;
        }
        const tooLong = list.styleLengthError(made.style, "This edit");
        if (tooLong) {
            this.setStatus(tooLong, true);
            return;
        }
        if (made.melody === "new" && !list.wholeSections(this.grid(), made.bars[0], made.bars[1])) {
            this.setStatus(NEW_WHOLE, true);
            return;
        }
        const why = this.whyNotMore(this.restyling.selection);
        if (why) {
            this.setStatus(why, true);
            return;
        }
        const { edits, error } = nodeList(this.node);
        if (error) {
            this.setStatus(error, true);
            return;
        }
        writeList(this.node, [...edits, made]);
        paintSummary(this.node);
        this.restyling = null;
        this.styleArea = null;
        this.styleWhy = null;
        this.selection = null;
        this.refresh();
        this.setStatus(list.describeEdit(made, edits.length).slice(3) + " is on the list. "
            + BY_ITSELF);
    }

    stopGoing() {
        if (!this.going) return false;
        this.going = null;
        this.goArea = null;
        this.paintWords();
        this.paintKnobs();
        this.draw();
        return true;
    }

    singOn() {
        if (!this.going || this.working) return;
        const { edits, error } = nodeList(this.node);
        if (error) {
            this.setStatus(error, true);
            return;
        }
        const made = list.extendFor(this.going.text, nodeTakes(this.node), this.knobs.seed,
            { vary: this.knobs.vary, guide: this.knobs.guide });
        writeList(this.node, [...edits, made]);
        paintSummary(this.node);
        this.going = null;
        this.goArea = null;
        this.selection = null;
        this.refresh();
        this.setStatus(list.describeEdit(made, edits.length).slice(3) + " is on the list. "
            + BY_ITSELF);
    }

    stopEditing() {
        if (!this.editing) return false;
        this.editing = null;
        this.wordArea = null;
        this.paintWords();
        return true;
    }

    singWords() {
        if (!this.editing || this.working) return;
        const said = String(this.editing.text || "");
        if (!/\p{L}|\p{N}/u.test(said)) {
            this.setStatus(WORDS_EMPTY, true);
            return;
        }
        const { edits, error } = nodeList(this.node);
        if (error) {
            this.setStatus(error, true);
            return;
        }
        const made = list.wordsFor([this.editing.first, this.editing.stop], said,
            nodeTakes(this.node), this.knobs.seed, this.selection,
            { vary: this.knobs.vary, guide: this.knobs.guide, smart: this.editing.smart !== false });
        writeList(this.node, [...edits, made]);
        paintSummary(this.node);
        this.editing = null;
        this.wordArea = null;
        this.selection = null;
        this.refresh();
        this.setStatus(list.describeEdit(made, edits.length).slice(3) + " is on the list. "
            + BY_ITSELF);
    }

    pairWords() {
        const sections = this.grid()?.sections || [];
        this.paired = sections.map(() => null);
        this.pairedBy = "";
        if (!sections.length || !this.blocks.length) return;
        const singing = [];
        this.blocks.forEach((row, index) => {
            if (row.block.lines.some((line) => /\p{L}/u.test(line))) singing.push(index);
        });
        const names = sections.map(list.sectionName);
        const labels = singing.map((index) => list.labelOf(this.blocks[index].block.tag));
        const notes = sections.every((section) => typeof section.notes === "number")
            ? sections.map((section) => section.notes) : null;
        const places = list.pairSections(names, labels, notes);
        if (!places) return;
        places.forEach((where, at) => {
            this.paired[where] = singing[at];
        });
        this.pairedBy = places.length < labels.length ? "some"
            : (places.every((where, at) => names[where] === labels[at]) ? "name" : "order");
    }

    wordAt(second) {
        const timed = this.timedLines();
        if (!timed || !this.blocks.length) return this.guessedAt(second);
        let at = -1;
        for (let index = 0; index < timed.length; index += 1) {
            if (timed[index][1] <= second) at = index;
        }
        if (at >= 0) {
            const stop = timed[at][2];
            const next = timed[at + 1];
            const held = second <= stop + LINE_HOLD
                || (Boolean(next) && second < next[1] && next[1] - stop <= LINE_GAP);
            const where = held ? this.whereLine(timed[at][0]) : null;
            if (where) return where;
        }
        const guess = this.guessedAt(second);
        return guess ? { block: guess.block, line: -1 } : null;
    }

    guessedAt(second) {
        const sections = this.grid()?.sections || [];
        if (!sections.length || !this.blocks.length) return null;
        let index = -1;
        for (let at = 0; at < sections.length; at += 1) {
            if (sections[at].start <= second) index = at;
        }
        if (index < 0) return null;
        const block = this.paired[index];
        if (block === null || block === undefined) return null;
        const section = sections[index];
        const stop = sections[index + 1] ? sections[index + 1].start
            : Math.max(section.end, this.total());
        const from = typeof section.sung === "number" && section.sung > section.start
            ? section.sung : section.start;
        const lines = this.blocks[block].lines;
        if (!lines.length || stop <= from || second < from) return { block, line: -1 };
        const step = (stop - from) / lines.length;
        return { block, line: Math.max(0, Math.min(lines.length - 1,
            Math.floor((second - from) / step))) };
    }

    markWords() {
        if (!this.blocks.length) return;
        const now = this.wordAt(this.playhead);
        const over = this.hover === null ? null : this.wordAt(this.hover);
        const key = (now ? now.block + ":" + now.line : "-")
            + "/" + (over ? over.block + ":" + over.line : "-");
        if (key === this.marked) return;
        this.marked = key;
        for (let at = 0; at < this.blocks.length; at += 1) {
            const row = this.blocks[at];
            const here = Boolean(now) && now.block === at;
            const under = Boolean(over) && over.block === at;
            row.tag?.classList.toggle("yue2-t-now", here);
            row.tag?.classList.toggle("yue2-t-over", under && !here);
            for (let index = 0; index < row.lines.length; index += 1) {
                const lit = here && now.line === index;
                row.lines[index].classList.toggle("yue2-t-now", lit);
                row.lines[index].classList.toggle("yue2-t-over",
                    under && over.line === index && !lit);
            }
        }
        if (this.sound && now && now.line >= 0) {
            this.keepWordSeen(this.blocks[now.block].lines[now.line]);
        }
    }

    keepWordSeen(said) {
        if (!said || this.words.hidden) return;
        const mine = said.getBoundingClientRect();
        const room = this.words.getBoundingClientRect();
        if (mine.top < room.top) this.words.scrollTop -= room.top - mine.top + 12;
        else if (mine.bottom > room.bottom) {
            this.words.scrollTop += mine.bottom - room.bottom + 12;
        }
    }

    resize() {
        if (this.isClosed) return;
        const rect = this.box.getBoundingClientRect();
        this.ratio = window.devicePixelRatio || 1;
        this.width = Math.max(200, Math.round(rect.width));
        this.height = Math.max(WAVE_LEAST, Math.round(rect.height));
        this.canvas.width = Math.round(this.width * this.ratio);
        this.canvas.height = Math.round(this.height * this.ratio);
        this.canvas.style.width = this.width + "px";
        this.canvas.style.height = this.height + "px";
        this.draw();
    }

    shown() {
        const total = this.total();
        if (!this.view) return { from: 0, span: total || 1 };
        const span = Math.min(total, Math.max(SHORTEST_VIEW, this.view.span));
        const from = Math.max(0, Math.min(total - span, this.view.from));
        return { from, span };
    }

    xOf(second) {
        const view = this.shown();
        return ((second - view.from) / view.span) * this.width;
    }

    atX(x) {
        const view = this.shown();
        return view.from + (x / Math.max(1, this.width)) * view.span;
    }

    slid() {
        this.trailing = false;
        const view = this.shown();
        const room = Math.max(0, this.total() - view.span);
        this.view = { from: (Number(this.slider.value) / 1000) * room, span: view.span };
        this.draw();
    }

    wheeled(event) {
        if (!this.payload) return;
        event.preventDefault();
        this.trailing = false;
        const total = this.total();
        const view = this.shown();
        if (event.shiftKey) {
            this.view = view.span >= total ? null
                : { from: view.from + view.span * 0.15 * Math.sign(event.deltaY || 1),
                    span: view.span };
            this.draw();
            this.paintButtons();
            return;
        }
        const at = this.atX(event.offsetX);
        const span = Math.min(total, Math.max(SHORTEST_VIEW,
            view.span * (event.deltaY > 0 ? ZOOM_STEP : 1 / ZOOM_STEP)));
        if (span >= total) this.view = null;
        else this.view = { from: at - ((at - view.from) / view.span) * span, span };
        this.draw();
        this.paintButtons();
    }

    pointerDown(event) {
        if (!this.payload || event.button !== 0) return;
        this.canvas.setPointerCapture?.(event.pointerId);
        const at = this.atX(event.offsetX);
        if (event.offsetY < STRIP_H && this.hasScore()) {
            const section = list.sectionAt(this.grid(), at);
            this.drag = null;
            this.lift = null;
            if (section) {
                const picked = this.selection;
                const whole = picked && picked.first !== null && picked.first !== undefined
                    && list.wholeSections(this.grid(), picked.first, picked.stop)
                    && section.bar >= picked.first && section.bar < picked.stop;
                this.lift = { first: whole ? picked.first : section.bar,
                              stop: whole ? picked.stop : section.bar + section.bars,
                              section, x: event.offsetX, grabbed: at, at, moved: false, to: null };
            }
            return;
        }
        const edge = this.edgeAt(event.offsetX);
        if (edge) {
            this.drag = { from: edge === "from" ? this.selection.to : this.selection.from,
                x: event.offsetX, moved: true, alt: roll.modifiersOf(event).alt };
            return;
        }
        this.drag = { from: at, x: event.offsetX, moved: false, alt: roll.modifiersOf(event).alt };
    }

    edgeAt(x) {
        if (!this.selection) return null;
        const left = Math.abs(x - this.xOf(this.selection.from));
        const right = Math.abs(x - this.xOf(this.selection.to));
        if (Math.min(left, right) > GRAB_PX) return null;
        return left <= right ? "from" : "to";
    }

    pointerMove(event) {
        if (!this.payload) return;
        const at = this.atX(event.offsetX);
        this.placeLabel.textContent = this.placeText(at);
        this.hover = at;
        this.markWords();
        if (this.lift) {
            if (!this.lift.moved && Math.abs(event.offsetX - this.lift.x) <= DRAG_PX) return;
            this.lift.moved = true;
            this.lift.at = at;
            this.lift.to = list.dropLine(this.grid(), this.lift.first, this.lift.stop, at);
            this.canvas.style.cursor = "grabbing";
            this.setStatus(this.liftSaid());
            this.draw();
            return;
        }
        if (!this.drag) {
            this.canvas.style.cursor = event.offsetY < STRIP_H && this.hasScore() ? "grab"
                : (this.edgeAt(event.offsetX) ? "ew-resize" : "");
            return;
        }
        if (Math.abs(event.offsetX - this.drag.x) > DRAG_PX) this.drag.moved = true;
        if (!this.drag.moved) return;
        this.drag.alt = roll.modifiersOf(event).alt;
        this.select(this.selectionBetween(this.drag.from, at, this.drag.alt), true);
    }

    pointerUp(event) {
        this.canvas.releasePointerCapture?.(event.pointerId);
        const lift = this.lift;
        this.lift = null;
        if (lift) {
            this.canvas.style.cursor = "";
            if (!lift.moved) {
                this.select(list.selectBars(this.grid(), lift.section.bar,
                    lift.section.bar + lift.section.bars));
                return;
            }
            this.draw();
            if (lift.to === null || lift.to === undefined) {
                this.setStatus(MOVE_NOWHERE, true);
                return;
            }
            this.addMove(lift.first, lift.stop, lift.to);
            return;
        }
        const drag = this.drag;
        this.drag = null;
        if (!drag) return;
        if (!drag.moved) {
            this.playhead = Math.max(0, Math.min(this.total(), drag.from));
            if (this.loop) {
                this.stopSound();
            } else if (this.sound) {
                this.until = null;
                this.disarmStop();
                this.seekTo(this.playhead);
            }
            this.draw();
            return;
        }
        this.select(this.selectionBetween(drag.from, this.atX(event.offsetX), drag.alt));
    }

    selectionBetween(from, to, alt) {
        const clamp = (second) => Math.max(0, Math.min(this.total(), second));
        return list.selectionBetween(this.snap.checked ? this.grid() : null,
            clamp(from), clamp(to), alt);
    }

    placeText(second) {
        const grid = this.grid();
        const where = roll.clock(second);
        if (!this.hasScore()) return where;
        const section = list.sectionAt(grid, second);
        const named = !section ? "" : (second >= section.end - 0.001
            ? ", after " + section.name : ", " + section.name);
        return "bar " + (list.barAt(grid, second) + 1) + named + ", " + where;
    }

    select(selection, dragging = false) {
        this.selection = selection;
        this.paintButtons();
        if (!dragging && selection) {
            const why = list.whyNotEdit(selection, this.total()) || this.whyNotMore(selection);
            this.setStatus(why || ("Selected "
                + list.describeSelection(selection, !this.snap.checked || !this.hasScore()) + "."),
                Boolean(why));
        }
        this.draw();
    }

    draw() {
        if (this.isClosed || !this.canvas || this.canvas.hidden) return;
        const c = this.canvas.getContext("2d");
        if (!c) return;
        c.setTransform(this.ratio, 0, 0, this.ratio, 0, 0);
        c.clearRect(0, 0, this.width, this.height);
        c.fillStyle = SKIN.back;
        c.fillRect(0, 0, this.width, this.height);
        const top = STRIP_H;
        const tall = Math.max(20, this.height - STRIP_H - RULER_H);
        this.drawWave(c, top, tall);
        this.drawLines(c, top, tall);
        this.drawMade(c, top, tall);
        this.drawSaid(c, top, tall);
        this.drawPick(c, top, tall);
        this.drawStrip(c);
        this.drawLift(c, top, tall);
        this.drawNumbers(c, top);
        this.drawRuler(c, this.height - RULER_H);
        this.drawHead(c);
        this.timeLabel.textContent = roll.clock(this.playhead) + " / " + roll.clock(this.total());
        this.markWords();
        const view = this.shown();
        const room = Math.max(0, this.total() - view.span);
        this.slider.value = String(room > 0 ? Math.round((view.from / room) * 1000) : 0);
    }

    drawWave(c, top, tall) {
        const drawn = this.wave();
        const peaks = drawn.peaks || [];
        const body = drawn.rms || [];
        const total = this.total();
        if (!peaks.length || total <= 0) return;
        const middle = top + tall / 2;
        const half = tall / 2 - 2;
        for (let x = 0; x < this.width; x += 1) {
            const from = this.atX(x);
            const to = this.atX(x + 1);
            if (to <= 0 || from >= total) continue;
            const low = Math.max(0, Math.floor((from / total) * peaks.length));
            const high = Math.min(peaks.length,
                Math.max(low + 1, Math.ceil((to / total) * peaks.length)));
            let loudest = 0;
            let inside = 0;
            for (let index = low; index < high; index += 1) {
                if (peaks[index] > loudest) loudest = peaks[index];
                if ((body[index] || 0) > inside) inside = body[index];
            }
            c.fillStyle = SKIN.wave;
            const size = Math.max(1, loudest * half);
            c.fillRect(x, middle - size, 1, size * 2);
            if (!inside) continue;
            c.fillStyle = SKIN.body;
            const core = Math.max(1, inside * half);
            c.fillRect(x, middle - core, 1, core * 2);
        }
    }

    barPixels() {
        const bars = this.grid()?.bars || [];
        if (bars.length < 2) return 0;
        const view = this.shown();
        const inside = bars.filter((second) => second >= view.from
            && second <= view.from + view.span);
        if (inside.length < 2) return this.width;
        return this.width / (inside.length - 1);
    }

    drawLines(c, top, tall) {
        const grid = this.grid();
        if (!grid) return;
        const barPx = this.barPixels();
        if (barPx >= MIN_BEAT_PX * 2) {
            c.fillStyle = SKIN.beat;
            for (const beat of grid.beats || []) {
                const x = Math.round(this.xOf(beat));
                if (x >= 0 && x <= this.width) c.fillRect(x, top, 1, tall);
            }
        }
        if (!barPx || barPx >= MIN_BAR_PX) {
            c.fillStyle = SKIN.bar;
            for (const bar of grid.bars || []) {
                const x = Math.round(this.xOf(bar));
                if (x >= 0 && x <= this.width) c.fillRect(x, top, 1, tall);
            }
        }
        c.fillStyle = SKIN.seam;
        for (const section of grid.sections || []) {
            const x = Math.round(this.xOf(section.start));
            if (x >= 0 && x <= this.width) c.fillRect(x, top, 1, tall);
        }
    }

    madeSpan() {
        const at = this.payload?.at;
        if (!Array.isArray(at)) return null;
        if (this.payload.kind === "cut") return [at[0], at[0]];
        if (this.payload.kind === "move") {
            return Array.isArray(this.payload.placed) ? this.payload.placed : null;
        }
        const take = this.shownTake();
        const length = take && typeof take.seconds === "number" ? take.seconds : at[1] - at[0];
        return [at[0], at[0] + length];
    }

    swappedTake() {
        const take = this.shownTake();
        return Boolean(take) && !take.kept;
    }

    onlyTheTake() {
        const take = this.shownTake();
        if (!take || !this.sameEdit()) return false;
        const mine = nodeList(this.node);
        if (mine.error || !mine.edits.length) return false;
        const last = mine.edits[mine.edits.length - 1];
        if (!singsAgain(last.op)) return false;
        const wanted = last.take === null || last.take === undefined ? 0 : last.take;
        return wanted === take.index;
    }

    drawMade(c, top, tall) {
        const made = this.madeSpan();
        if (!made) return;
        const x0 = this.xOf(made[0]);
        const x1 = this.xOf(made[1]);
        const stale = this.look.stale;
        const swapped = this.look.swapped;
        const fill = stale ? SKIN.stale : (swapped ? SKIN.swapped : SKIN.made);
        const edge = stale ? SKIN.staleEdge : (swapped ? SKIN.swappedEdge : SKIN.madeEdge);
        const blended = this.payload.kind === "words" && this.shownTake()?.blended;
        if (Array.isArray(blended) && blended.length === 2) {
            const left = this.xOf(blended[0]);
            const right = this.xOf(blended[1]);
            c.save();
            c.globalAlpha *= 0.55;
            c.fillStyle = fill;
            c.fillRect(left, top, Math.max(0, x0 - left), tall);
            c.fillRect(x1, top, Math.max(0, right - x1), tall);
            c.fillStyle = edge;
            c.fillRect(Math.round(left), top, 1, tall);
            c.fillRect(Math.round(right), top, 1, tall);
            c.restore();
        }
        if (x1 > x0) {
            c.fillStyle = fill;
            c.fillRect(x0, top, x1 - x0, tall);
        }
        c.fillStyle = edge;
        c.fillRect(Math.round(x0), top, 1, tall);
        if (x1 > x0) c.fillRect(Math.round(x1), top, 1, tall);
    }

    drawSaid(c, top, tall) {
        const said = this.saidSpan();
        if (!said) return;
        const x0 = this.xOf(said[0]);
        const x1 = this.xOf(said[1]);
        c.fillStyle = SKIN.said;
        c.fillRect(x0, top, Math.max(1, x1 - x0), tall);
        c.fillStyle = SKIN.saidEdge;
        c.fillRect(Math.round(x0), top, 1, tall);
        c.fillRect(Math.round(x1) - 1, top, 1, tall);
    }

    drawPick(c, top, tall) {
        if (!this.selection) return;
        const x0 = this.xOf(this.selection.from);
        const x1 = this.xOf(this.selection.to);
        c.fillStyle = SKIN.pick;
        c.fillRect(x0, top, Math.max(1, x1 - x0), tall);
        c.fillStyle = SKIN.pickEdge;
        c.fillRect(Math.round(x0), top, 1, tall);
        c.fillRect(Math.round(x1) - 1, top, 1, tall);
    }

    drawStrip(c) {
        c.fillStyle = SKIN.strip;
        c.fillRect(0, 0, this.width, STRIP_H);
        c.font = "11px system-ui, sans-serif";
        c.textBaseline = "middle";
        const grid = this.grid();
        const sections = grid && Array.isArray(grid.sections) ? grid.sections : [];
        if (!sections.length) {
            c.fillStyle = SKIN.rulerText;
            c.fillText("no score, so no bars: select seconds", 6, STRIP_H / 2);
            return;
        }
        const tall = STRIP_H - 2;
        for (let index = 0; index < sections.length; index += 1) {
            const section = sections[index];
            const next = sections[index + 1];
            const stop = next ? next.start : Math.max(section.end, this.total());
            const x0 = Math.round(this.xOf(section.start));
            const x1 = Math.round(this.xOf(stop));
            if (x1 < 0 || x0 > this.width) continue;
            const own = Math.max(x0, Math.min(x1, Math.round(this.xOf(section.end))));
            c.fillStyle = sectionColor(section.name);
            c.globalAlpha = 0.55;
            c.fillRect(x0, 0, Math.max(1, own - x0), tall);
            if (x1 > own) {
                c.globalAlpha = 0.20;
                c.fillRect(own, 0, x1 - own, tall);
            }
            c.globalAlpha = 1;
            if (index && x0 > 0 && x0 <= this.width) {
                c.fillStyle = SKIN.strip;
                c.fillRect(x0 - 1, 0, 1, tall);
            }
            if (section.sung !== null && section.sung !== undefined
                && section.sung > section.start + 0.01) {
                c.fillStyle = SKIN.sung;
                c.fillRect(Math.round(this.xOf(section.sung)), tall / 2, 1, tall / 2);
            }
            const from = Math.max(x0, 0);
            if (Math.min(x1, this.width) - from > 26) {
                c.save();
                c.beginPath();
                c.rect(from + 3, 0, Math.max(1, Math.min(x1, this.width) - from - 6), tall);
                c.clip();
                c.fillStyle = "#fff";
                c.fillText(section.name, from + 5, STRIP_H / 2 - 1);
                c.restore();
            }
        }
    }

    drawLift(c, top, tall) {
        const lift = this.lift;
        const grid = this.grid();
        if (!lift || !lift.moved || !grid) return;
        const x0 = this.xOf(list.lineAt(grid, lift.first));
        const x1 = this.xOf(list.lineAt(grid, lift.stop));
        c.fillStyle = SKIN.lifted;
        c.fillRect(x0, 0, Math.max(1, x1 - x0), top + tall);
        if (lift.to !== null && lift.to !== undefined) {
            const x = Math.round(this.xOf(list.lineAt(grid, lift.to)));
            c.fillStyle = SKIN.drop;
            c.fillRect(x - 1, 0, 3, top + tall);
        }
        const left = x0 + this.xOf(lift.at) - this.xOf(lift.grabbed);
        const wide = Math.max(8, x1 - x0);
        c.fillStyle = sectionColor(lift.section.name);
        c.fillRect(left, 1, wide, STRIP_H - 4);
        c.strokeStyle = SKIN.drop;
        c.lineWidth = 1;
        c.strokeRect(left + 0.5, 1.5, wide - 1, STRIP_H - 5);
        const from = Math.max(left, 0);
        const to = Math.min(left + wide, this.width);
        if (to - from > 26) {
            c.save();
            c.beginPath();
            c.rect(from + 3, 0, to - from - 6, STRIP_H);
            c.clip();
            c.font = "11px system-ui, sans-serif";
            c.textBaseline = "middle";
            c.fillStyle = "#fff";
            c.fillText(this.movedNames(lift.first, lift.stop).replace(/^the /, ""), from + 5,
                STRIP_H / 2 - 1);
            c.restore();
        }
    }

    drawNumbers(c, top) {
        const bars = this.grid()?.bars || [];
        const barPx = this.barPixels();
        if (bars.length < 2 || barPx < MIN_BAR_PX) return;
        const every = Math.max(1, Math.ceil(BAR_NUMBER_PX / barPx));
        c.font = "10px system-ui, sans-serif";
        c.textBaseline = "top";
        c.fillStyle = SKIN.rulerText;
        for (let index = 0; index < bars.length - 1; index += 1) {
            if (index % every) continue;
            const x = Math.round(this.xOf(bars[index]));
            if (x < -10 || x > this.width) continue;
            c.fillText(String(index + 1), x + 2, top + 2);
        }
    }

    drawRuler(c, top) {
        c.fillStyle = SKIN.ruler;
        c.fillRect(0, top, this.width, RULER_H);
        const view = this.shown();
        const perSecond = this.width / view.span;
        const step = TIME_STEPS.find((seconds) => seconds * perSecond >= LABEL_PX)
            || TIME_STEPS[TIME_STEPS.length - 1];
        c.font = "10px system-ui, sans-serif";
        c.textBaseline = "middle";
        for (let second = Math.ceil(view.from / step) * step; second <= view.from + view.span;
            second += step) {
            const x = Math.round(this.xOf(second));
            c.fillStyle = SKIN.rulerTick;
            c.fillRect(x, top, 1, 4);
            const said = roll.clock(second);
            if (x + 3 + c.measureText(said).width > this.width) continue;
            c.fillStyle = SKIN.rulerText;
            c.fillText(said, x + 3, top + RULER_H / 2);
        }
    }

    drawHead(c) {
        const x = Math.round(this.xOf(this.playhead));
        if (x < 0 || x > this.width) return;
        c.fillStyle = SKIN.playhead;
        c.fillRect(x, 0, 1, this.height - RULER_H);
    }

    togglePlay() {
        if (this.sound) {
            this.stopSound();
            return;
        }
        this.playSong(this.startAt());
    }

    startAt() {
        if (this.playhead > 0.05 && this.playhead < this.total() - 0.1) return this.playhead;
        if (this.selection) return this.selection.from;
        const made = this.madeSpan();
        return made ? Math.max(0, made[0] - RUN_UP_SECONDS) : 0;
    }

    sounder(url) {
        const had = this.players.get(url);
        if (had) return had;
        const sound = new Audio();
        sound.preload = "auto";
        sound.__yue2Wanted = null;
        sound.addEventListener("loadedmetadata", () => this.seekWanted(sound));
        sound.addEventListener("playing", () => this.started(sound));
        sound.addEventListener("timeupdate", () => this.ticked(sound));
        sound.addEventListener("ended", () => {
            if (this.sound === sound && sound.ended && !this.stopAtEnd()) this.stopSound();
        });
        sound.addEventListener("error", () => this.soundFailed(sound));
        sound.src = url;
        sound.load();
        this.players.set(url, sound);
        for (const old of [...this.players.keys()]) {
            if (this.players.size <= PLAYERS_KEPT || old === url) break;
            if (this.players.get(old) === this.player) continue;
            this.release(this.players.get(old));
            this.players.delete(old);
        }
        return sound;
    }

    release(sound) {
        if (!sound) return;
        sound.pause();
        sound.removeAttribute("src");
        sound.load();
    }

    warmTakes() {
        for (const take of this.payload?.takes || []) {
            if (!take.audio) continue;
            const url = soundUrl(take.audio, this.stamp, this.viaView);
            if (url && !this.players.has(url)) this.sounder(url);
        }
    }

    started(sound) {
        if (this.player !== sound) return;
        this.hushSound();
        this.armStop();
        this.warmTakes();
    }

    ticked(sound) {
        if (this.player !== sound || !this.sound) return;
        this.playhead = sound.currentTime;
        if (this.stopAtEnd()) return;
        this.keepUp();
        this.draw();
    }

    stopAtEnd() {
        const sound = this.player;
        if (this.until === null || !this.sound || !sound) return false;
        if (sound.seeking) return false;
        if (sound.__yue2Wanted !== null && sound.__yue2Wanted !== undefined) return false;
        if (sound.currentTime < this.until && !(this.loop && sound.ended)) return false;
        if (this.loop) {
            const trailing = this.trailing;
            this.playSong(this.loop.from, null, this.loop);
            this.trailing = trailing;
            return true;
        }
        const end = this.until;
        this.stopSound();
        this.playhead = end;
        this.draw();
        return true;
    }

    armStop() {
        this.disarmStop();
        if (this.until === null || !this.sound || !this.player) return;
        const rate = this.player.playbackRate || 1;
        const at = this.player.currentTime;
        const left = (this.until - at) / (rate > 0 ? rate : 1);
        this.timer = setTimeout(() => {
            this.timer = null;
            if (!this.stopAtEnd() && this.loop && this.player.currentTime > at) this.armStop();
        }, Math.max(10, left * 1000));
    }

    disarmStop() {
        if (this.timer === null) return;
        clearTimeout(this.timer);
        this.timer = null;
    }

    stopSound() {
        this.asked += 1;
        this.disarmStop();
        this.sound = null;
        this.until = null;
        this.loop = null;
        this.stuck = false;
        if (this.player) {
            this.player.pause();
            this.player.__yue2Wanted = null;
        }
        if (this.playButton) this.playButton.textContent = "Play";
        this.loopButton?.setAttribute("aria-pressed", "false");
    }

    dropSound() {
        this.stopSound();
        for (const sound of this.players.values()) this.release(sound);
        this.players.clear();
        this.player = null;
    }

    seekTo(second) {
        const sound = this.player;
        if (!sound) return;
        const tail = this.total() - (this.loop ? 0 : 0.05);
        const at = Math.max(0, Math.min(tail, second || 0));
        if (sound.__yue2Wanted !== null && sound.__yue2Wanted !== undefined) {
            sound.__yue2Wanted = at;
            return;
        }
        sound.currentTime = at;
        this.armStop();
    }

    seekWanted(sound) {
        const at = sound.__yue2Wanted;
        if (at === null || at === undefined) return;
        sound.__yue2Wanted = null;
        const loop = this.sound === sound ? this.loop : null;
        const duration = Number.isFinite(sound.duration) ? sound.duration : Infinity;
        let to = Math.min(at, Math.max(0, duration - (loop ? 0 : 0.05)));
        if (loop) {
            this.until = Math.min(this.until, duration);
            if (this.until <= loop.from) {
                this.stopSound();
                return;
            }
            if (to >= this.until) to = loop.from;
        }
        if (loop || Math.abs(sound.currentTime - to) > 0.05) sound.currentTime = to;
        if (this.player === sound) this.armStop();
    }

    soundFailed(sound) {
        if (this.isClosed || !this.sound || this.player !== sound) return;
        const code = sound.error?.code;
        if (!this.viaView && (code === 2 || code === 4)
            && String(sound.currentSrc || sound.src).includes(SOUND_ROUTE)) {
            this.viaView = true;
            const loop = this.loop;
            const at = sound.__yue2Wanted ?? this.playhead;
            const until = this.until;
            this.dropSound();
            this.playSong(at, until, loop);
            return;
        }
        const why = SOUND_FAULTS[code] || "the browser gave no reason";
        this.stopSound();
        this.saySound(SOUND_BAD + why + ".", true);
    }

    playPick() {
        if (!this.selection) return;
        this.playSong(this.selection.from, this.selection.to);
    }

    loopPick() {
        if (this.loop) {
            this.stopSound();
        } else if (this.selection) {
            this.playSong(this.selection.from, null, this.selection);
        }
    }

    exportLyrics(format, text) {
        const link = document.createElement("a");
        const name = this.songEntry()?.filename || "YuE2.wav";
        link.download = name.replace(/\.wav$/i, "") + "." + format;
        link.href = URL.createObjectURL(new Blob([text], { type: "text/plain;charset=utf-8" }));
        document.body.appendChild(link);
        link.click();
        link.remove();
        setTimeout(() => URL.revokeObjectURL(link.href), 10000);
    }

    exportPick() {
        if (this.exportButton.disabled) return;
        const query = new URLSearchParams({
            name: this.songEntry().filename,
            start: String(this.selection.from),
            stop: String(this.selection.to),
        });
        const route = SOUND_ROUTE + "/selection?" + query.toString();
        const link = document.createElement("a");
        link.href = api.apiURL ? api.apiURL(route) : route;
        link.download = "";
        document.body.appendChild(link);
        link.click();
        link.remove();
    }

    playSong(from, until, loop = null) {
        const url = soundUrl(this.songEntry(), this.stamp, this.viaView);
        if (!url) {
            this.saySound("This run wrote no sound to play: the song could not be remembered.",
                true);
            return;
        }
        const sound = this.sounder(url);
        const total = this.total();
        const duration = Number.isFinite(sound.duration) ? sound.duration : total;
        const tail = loop ? Math.min(total, duration) : total - 0.05;
        const end = loop ? Math.min(loop.to, tail) : until;
        if (loop && end <= loop.from) {
            this.stopSound();
            return;
        }
        const start = Math.max(0, Math.min(tail, from || 0));
        const at = loop && (start < loop.from || start >= end) ? loop.from : start;
        this.until = typeof end === "number" && end > at ? end : null;
        this.loop = loop;
        this.asked += 1;
        const mine = this.asked;
        if (this.player && this.player !== sound) this.player.pause();
        this.player = sound;
        if (sound.readyState >= 1) {
            sound.__yue2Wanted = null;
            if (loop || Math.abs(sound.currentTime - at) > 0.05) sound.currentTime = at;
        } else {
            sound.__yue2Wanted = at;
        }
        this.playhead = at;
        this.sound = sound;
        this.stuck = false;
        this.trailing = true;
        this.hushSound();
        this.playButton.textContent = "Stop";
        this.loopButton.setAttribute("aria-pressed", String(Boolean(loop)));
        this.follow(sound, mine);
        this.armStop();
        const going = sound.play();
        if (!going || !going.catch) return;
        going.catch((error) => {
            if (this.isClosed || mine !== this.asked) return;
            if (error && error.name === "AbortError") return;
            this.stopSound();
            this.saySound(SOUND_BAD + (error?.message || error), true);
        });
    }

    keepUp() {
        if (!this.trailing || !this.view) return;
        const view = this.shown();
        if (this.playhead >= view.from && this.playhead <= view.from + view.span) return;
        this.view = { from: Math.max(0, this.playhead - view.span * 0.1), span: view.span };
    }

    follow(sound, mine) {
        let last = -1;
        let since = performance.now();
        let nudged = false;
        const step = () => {
            if (this.isClosed || this.sound !== sound || mine !== this.asked) return;
            const now = sound.currentTime;
            if (this.stopAtEnd()) return;
            if (now !== last) {
                last = now;
                since = performance.now();
                this.stuck = false;
                nudged = false;
                this.playhead = now;
                this.keepUp();
                this.draw();
            } else if (!this.stuck && performance.now() - since > STUCK_MS) {
                if (!nudged && !sound.paused) {
                    nudged = true;
                    since = performance.now();
                    if (sound.__yue2Wanted === null) this.seekTo(now);
                } else {
                    this.stuck = true;
                    this.saySound(STUCK_SAID, true);
                }
            }
            requestAnimationFrame(step);
        };
        requestAnimationFrame(step);
    }

    whyNotMore(selection) {
        if (!selection || !this.payload) return "";
        const drawn = list.readEdits(this.payload.edits || "", nodeTakes(this.node));
        const mine = nodeList(this.node);
        if (drawn.error || mine.error) return "";
        const apart = changedEdits(drawn.edits, mine.edits).filter(
            (edit) => !list.AUDIO_EDITS.includes(edit.op));
        if (!apart.length) return "";
        if (apart.some((edit) => edit.op === "cut")) return RENDER_FIRST_CUT;
        if (apart.some((edit) => edit.op === "extend")) return RENDER_FIRST_GO_ON;
        if (apart.some((edit) => edit.op === "move")) return RENDER_FIRST_MOVE;
        if (apart.some((edit) => edit.op === "break")) return RENDER_FIRST_BREAK;
        if (apart.some((edit) => edit.op === "restyle")) return RENDER_FIRST_RESTYLE;
        if (selection.first === undefined || selection.first === null) return RENDER_FIRST_SECONDS;
        return "";
    }

    whyNotAudio() {
        const pick = this.selection;
        if (!pick || Math.max(0, pick.from) >= Math.min(this.total(), pick.to)) {
            return "Select audio on the waveform first.";
        }
        if (this.take === BEFORE) return "Choose a take or undo the last edit first.";
        const mine = nodeList(this.node);
        const drawn = list.readEdits(this.payload.edits, nodeTakes(this.node));
        if (mine.error || drawn.error) return mine.error || drawn.error;
        const shown = this.shownTake();
        const visible = shown && !shown.kept && this.take !== null
            ? list.withTake(drawn.edits, drawn.edits.length - 1, shown.index) : drawn.edits;
        return changedEdits(visible, mine.edits, true).some((edit) => !list.AUDIO_EDITS.includes(edit.op))
            ? "Press Render to apply the other edits before selecting audio." : "";
    }

    addAudioEdit(op, db) {
        if (this.working || !this.payload) return;
        const why = this.whyNotAudio();
        if (why) {
            this.setStatus(why, true);
            return;
        }
        const { edits } = nodeList(this.node);
        let made;
        try {
            made = list.audioEditFor(this.selection, op, db);
        } catch (error) {
            this.setStatus(error.message, true);
            return;
        }
        writeList(this.node, [...edits, made]);
        paintSummary(this.node);
        this.showAudioTools(false);
        this.refresh();
        this.setStatus(list.describeAudioEdit(made.op, made.seconds, made.db) + " is on the list. "
            + BY_ITSELF);
    }

    addEdit(op) {
        const why = (op === "cut" ? list.whyNotCut(this.selection, this.hasScore())
            : list.whyNotEdit(this.selection, this.total())) || this.whyNotMore(this.selection);
        if (why) {
            this.setStatus(why, true);
            return;
        }
        const { edits, error } = nodeList(this.node);
        if (error) {
            this.setStatus(error, true);
            return;
        }
        const edge = this.cutEdge();
        const made = list.editFor(this.selection, op, nodeTakes(this.node), this.knobs.seed, {
            vary: this.knobs.vary, guide: this.knobs.guide,
            fade: edge ? this.fadeFor(edge) : null,
        });
        writeList(this.node, [...edits, made]);
        paintSummary(this.node);
        this.selection = null;
        this.refresh();
        this.setStatus(list.describeEdit(made, edits.length).slice(3) + " is on the list. "
            + BY_ITSELF);
    }

    addMove(first, stop, to) {
        const why = this.whyNotMore({ first, stop, from: 0, to: 0 });
        if (why) {
            this.setStatus(why, true);
            return;
        }
        const { edits, error } = nodeList(this.node);
        if (error) {
            this.setStatus(error, true);
            return;
        }
        const said = "Moving " + this.movedNames(first, stop) + " " + this.movedTo(to);
        writeList(this.node, [...edits, list.moveFor(first, stop, to)]);
        paintSummary(this.node);
        this.selection = null;
        this.refresh();
        this.setStatus(said + " is on the list. " + BY_ITSELF);
    }

    liftSaid() {
        const lift = this.lift;
        if (!lift) return "";
        if (lift.to === null || lift.to === undefined) return MOVE_NOWHERE;
        return "Let go to move " + this.movedNames(lift.first, lift.stop) + " "
            + this.movedTo(lift.to) + ". Escape leaves it where it is.";
    }

    whyNotNotes() {
        if (!this.payload) return NOT_DRAWN;
        if (!this.payload.score) return NO_NOTES_HERE;
        const drawn = list.readEdits(this.payload.edits || "", nodeTakes(this.node));
        const mine = nodeList(this.node);
        if (drawn.error) return "";
        if (mine.error) return mine.error;
        const spelled = (edit) => list.writeEdits([{ ...edit, take: null }]);
        let shared = 0;
        while (shared < drawn.edits.length && shared < mine.edits.length
            && spelled(drawn.edits[shared]) === spelled(mine.edits[shared])) shared += 1;
        const apart = drawn.edits.slice(shared).concat(mine.edits.slice(shared));
        return apart.some((edit) => edit.op === "cut" || edit.op === "notes"
            || edit.op === "extend" || edit.op === "move" || edit.op === "break"
            || edit.op === "restyle") ? RENDER_FIRST_NOTES : "";
    }

    whyNotGoOn() {
        if (!this.payload) return NOT_DRAWN;
        if (!this.payload.goes_on) return NO_GO_ON_HERE;
        const drawn = list.readEdits(this.payload.edits || "", nodeTakes(this.node));
        const mine = nodeList(this.node);
        if (drawn.error) return "";
        if (mine.error) return mine.error;
        const spelled = (edit) => list.writeEdits([{ ...edit, take: null }]);
        let shared = 0;
        while (shared < drawn.edits.length && shared < mine.edits.length
            && spelled(drawn.edits[shared]) === spelled(mine.edits[shared])) shared += 1;
        const apart = drawn.edits.slice(shared).concat(mine.edits.slice(shared));
        return apart.some((edit) => edit.op === "cut" || edit.op === "notes"
            || edit.op === "extend" || edit.op === "move" || edit.op === "break"
            || edit.op === "restyle") ? RENDER_FIRST_GOING : "";
    }

    openNotes() {
        const why = this.whyNotNotes();
        if (why) {
            this.setStatus(why, true);
            return;
        }
        const selection = this.selection;
        const focus = selection && selection.first !== null && selection.first !== undefined
            ? { first: selection.first, stop: selection.stop } : null;
        this.notesEditor = openScoreFor(this.payload.score, {
            title: this.node.title || "YuE2 Edit Track",
            focus,
            lyrics: String(this.payload.lyrics || ""),
            apply: (score, changed) => this.notesChanged(score, changed, selection),
        });
    }

    notesChanged(score, changed, selection) {
        const { edits, error } = nodeList(this.node);
        if (error) {
            this.setStatus(error, true);
            return;
        }
        const seeds = [this.knobs.seed];
        for (let index = 1; index < Math.max(1, changed.length); index += 1) {
            seeds.push(list.newSeed());
        }
        const made = list.notesFor(score, changed, nodeTakes(this.node), seeds, selection, {
            vary: this.knobs.vary, guide: this.knobs.guide,
        });
        writeList(this.node, [...edits, ...made]);
        paintSummary(this.node);
        this.selection = null;
        this.refresh();
        this.setStatus(made.map((edit, index) => list.describeEdit(edit, edits.length + index)
            .slice(3)).join("; ") + (made.length === 1 ? " is" : " are") + " on the list. "
            + BY_ITSELF);
    }

    undo() {
        const { edits, error } = nodeList(this.node);
        if (error || !edits.length) return;
        writeList(this.node, list.dropLast(edits));
        paintSummary(this.node);
        this.refresh();
        this.setStatus("The last edit is off the list. " + WAITING);
    }

    showTake(index) {
        const at = this.sound ? (this.sound.__yue2Wanted ?? this.sound.currentTime) : null;
        const loop = this.loop;
        const until = this.until;
        const fromTakes = this.takesRow.contains(document.activeElement);
        this.take = index;
        this.stopSound();
        const { edits, error } = nodeList(this.node);
        const mine = !error && edits.length && singsAgain(edits[edits.length - 1].op)
            && this.sameEdit();
        if (mine && index !== BEFORE) {
            writeList(this.node, list.withTake(edits, edits.length - 1, index));
            paintSummary(this.node);
        }
        this.refresh();
        if (fromTakes) this.takesRow.querySelector("input:checked")?.focus();
        if (index === BEFORE) {
            this.setStatus("The song as it was, before this edit, is on the track."
                + (mine ? " Nothing is sung: drop the edit with the button below, or pick a take "
                    + "again." : " " + OTHER_LIST));
        } else {
            this.setStatus(this.payload.kind === "words" && this.shownTake()?.blended && mine
                ? this.saidAboutTheRun()
                : "Take " + (index + 1) + " is on the track."
                + (mine ? " Nothing is sung again for it: keep it with the button below, and the "
                    + "song this node hands on is built on it." : " " + OTHER_LIST));
        }
        if (at !== null) this.playSong(at, until, loop);
    }

    dropLast() {
        this.take = null;
        this.undo();
        this.render();
    }

    singTake(index) {
        const { edits, error } = nodeList(this.node);
        if (error || !edits.length) return;
        const last = edits.length - 1;
        if (!singsAgain(edits[last].op) || !this.sameEdit()) return;
        writeList(this.node, list.withTake(edits, last, index));
        paintSummary(this.node);
        this.refresh();
        this.setStatus("Take " + (index + 1) + " is the one the list keeps. It is the only take "
            + "sung, and the song comes back built on it.");
        this.render();
    }

    moreTakes() {
        const { edits, error } = nodeList(this.node);
        if (error || !edits.length) return;
        const last = edits[edits.length - 1];
        if (!singsAgain(last.op) || last.takes >= list.MAX_TAKES) return;
        writeList(this.node, list.withTakes(edits, edits.length - 1, last.takes + 1));
        paintSummary(this.node);
        this.refresh();
        this.setStatus("Take " + (last.takes + 1) + " is asked for. Only the new take is sung.");
        this.render();
    }

    async applyAndRun() {
        if (this.working || this.queueingWorkflow || this.isClosed) return;
        if (this.editing || this.going || this.breaking || this.restyling) {
            this.setStatus(this.editing
                ? "Click Sing these words to add the new words first, or cancel the change."
                : "Add the unfinished edit to the list or cancel it first.", true);
            return;
        }
        if (this.take === BEFORE && this.payload?.before && this.sameEdit()) {
            this.setStatus("Choose a take or undo the last edit first.", true);
            return;
        }
        this.queueingWorkflow = true;
        this.paintButtons();
        try {
            const original = nodeSong(this.node);
            if (original && audioJoined(this.node)) {
                const choice = await confirmed(
                    "With audio on, a new seed or an empty cache can make ComfyUI generate "
                    + "the song again. Your edits belong to the saved original.\n\n"
                    + "Turn off audio to use that original. The cable stays connected.",
                    { title: "Turn off audio before running?", ok: "Turn off & Run",
                      alternative: "Keep on & Run" });
                if (!choice || this.isClosed || this.working) return;
                if (original !== nodeSong(this.node)) {
                    this.setStatus("The song changed. Check the track before running.", true);
                    return;
                }
                if (choice === true && audioOn(this.node)) toggleAudio(this.node);
            }
            const queued = await app.queuePrompt(0, 1);
            if (this.isClosed) return;
            if (queued === false) {
                this.setStatus("Check the ComfyUI queue and any workflow errors.", true);
                return;
            }
            this.close();
        } catch (error) {
            if (!this.isClosed) this.setStatus("Could not run the workflow: "
                + (error?.message || error), true);
        } finally {
            this.queueingWorkflow = false;
            if (!this.isClosed) this.paintButtons();
        }
    }

    async render() {
        if (this.working || this.queueingWorkflow) return;
        this.promptId = null;
        this.others = new Set();
        this.setWorking(true);
        this.setStatus("Running this node alone. The bar above follows it, and Cancel stops it "
            + "between stages.");
        try {
            await runAlone(this.node);
        } catch (error) {
            this.finished();
            this.setStatus("This node could not be queued: " + (error?.message || error), true);
        }
    }
}

const STYLE = `
.yue2-panel.yue2-track { width: min(1280px, 97vw); height: auto;
    max-height: calc(100vh - 32px); }
.yue2-track [hidden] { display: none !important; }
.yue2-track h3 { font-size: 15px; font-weight: 600; margin: 0; }
.yue2-track .yue2-t-sub { font-size: 11px; color: var(--descrip-text, #999); margin: 2px 0 10px; }
.yue2-track button, .yue2-track input[type="range"] { box-sizing: border-box; font: inherit;
    font-size: 12px; padding: 4px 9px; border-radius: 6px; color: var(--input-text, #ddd);
    background: var(--comfy-input-bg, #2b2b2b); border: 1px solid var(--border-color, #4e4e4e); }
.yue2-track button { cursor: pointer; }
.yue2-track button:hover { background: var(--comfy-menu-bg, #353535); border-color: #6a6a6a; }
.yue2-track button[aria-pressed="true"],
.yue2-track button.yue2-t-go { background: #3B7DD8; border-color: #3B7DD8; color: #fff; }
.yue2-track button.yue2-t-wait { box-shadow: 0 0 0 2px rgba(240, 176, 88, 0.85);
    animation: yue2-t-pulse 1.6s ease-in-out infinite; }
@keyframes yue2-t-pulse {
    0%, 100% { box-shadow: 0 0 0 1px rgba(240, 176, 88, 0.30); }
    50% { box-shadow: 0 0 0 4px rgba(240, 176, 88, 0.85); }
}
@media (prefers-reduced-motion: reduce) {
    .yue2-track button.yue2-t-wait { animation: none; }
}
.yue2-track button[disabled] { opacity: 0.45; cursor: not-allowed; }
.yue2-track button.yue2-t-small { font-size: 11px; padding: 2px 8px; }
.yue2-t-bar { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; margin-bottom: 8px; }
.yue2-t-picks { margin-top: 5px; }
.yue2-t-knobs { margin-top: -2px; gap: 12px; }
.yue2-t-knob { display: inline-flex; align-items: center; gap: 6px; }
.yue2-t-level { width: 5em; }
.yue2-t-knoblabel { font-size: 12px; color: var(--descrip-text, #999); }
.yue2-t-knobslide { width: 92px; accent-color: #3B7DD8; }
.yue2-t-knobsaid { font-size: 12px; font-variant-numeric: tabular-nums; min-width: 66px;
    color: var(--input-text, #ddd); }
.yue2-t-seed { width: 118px; font: inherit; font-size: 12px; padding: 2px 6px; border-radius: 5px;
    color: var(--input-text, #ddd); background: var(--comfy-input-bg, #2b2b2b);
    border: 1px solid var(--border-color, #4e4e4e); }
.yue2-t-grow { flex: 1 1 auto; }
.yue2-t-facts { font-size: 12px; color: var(--descrip-text, #999); white-space: nowrap; }
.yue2-t-pick { font-size: 12px; color: var(--input-text, #ddd); white-space: nowrap; }
.yue2-t-body { flex: 1 1 auto; min-height: 0; max-height: 62vh; display: flex; gap: 10px; }
.yue2-t-left { flex: 1 1 auto; min-width: 0; min-height: 0; display: flex; flex-direction: column; }
.yue2-t-canvas { position: relative; flex: 0 0 auto; min-width: 0;
    height: clamp(150px, 30vh, 300px);
    border: 1px solid var(--border-color, #4e4e4e); border-radius: 6px; overflow: hidden; }
.yue2-t-canvas canvas { position: absolute; inset: 0; touch-action: none; cursor: text; }
.yue2-panel.yue2-track.yue2-held .yue2-t-body { max-height: none; }
.yue2-panel.yue2-track.yue2-held .yue2-t-canvas { flex: 1 1 auto; min-height: clamp(150px, 30vh, 300px); }
.yue2-t-split { flex: 0 0 10px; margin: 0 -10px; position: relative; cursor: col-resize;
    touch-action: none; user-select: none; }
.yue2-t-split::after { content: ""; position: absolute; top: 25%; bottom: 25%; left: 4px; width: 2px;
    border-radius: 1px; background: rgba(255, 255, 255, 0.10); }
.yue2-t-split:hover::after, .yue2-t-split.yue2-t-splitting::after { background: #3B7DD8; }
.yue2-t-empty { position: absolute; inset: 0; display: flex; flex-direction: column; gap: 10px;
    align-items: center; justify-content: center; text-align: center; padding: 14px;
    overflow: auto; font-size: 12px; line-height: 1.5; color: var(--descrip-text, #aaa); }
.yue2-t-empty div { max-width: 620px; }
.yue2-t-words { flex: 0 1 230px; min-width: 120px; min-height: 0; overflow: auto; font-size: 11px;
    line-height: 1.5;
    color: var(--descrip-text, #aaa); background: rgba(0, 0, 0, 0.14); border-radius: 6px;
    padding: 6px 10px; border: 1px solid var(--border-color, #4e4e4e); }
.yue2-t-wordhead { font-size: 12px; font-weight: 600; color: var(--input-text, #ddd);
    display: flex; flex-wrap: wrap; align-items: center; gap: 4px; margin-bottom: 4px; }
.yue2-t-words:has(.yue2-lora-inline:not([hidden])) {
    flex-basis: 400px; flex-shrink: 0; min-width: 360px; }
.yue2-t-tag { color: #9CC4E0; margin-top: 6px; border-left: 2px solid transparent;
    padding-left: 4px; border-radius: 3px; }
.yue2-t-word { overflow-wrap: anywhere; border-left: 2px solid transparent; padding-left: 4px;
    border-radius: 3px; }
.yue2-t-word.yue2-t-writable { cursor: text; }
.yue2-t-word.yue2-t-writable:hover { background: rgba(255, 255, 255, 0.07); }
.yue2-t-wordbox { display: flex; flex-direction: column; gap: 5px; margin: 5px 0;
    padding: 6px; border-radius: 6px; border: 1px solid #3B7DD8;
    background: rgba(59, 125, 216, 0.10); }
.yue2-panel textarea.yue2-t-wordarea { width: 100%; box-sizing: border-box; resize: none;
    overflow-y: auto; font: inherit; min-height: 0; line-height: 1.5;
    color: var(--input-text, #ddd); background: var(--comfy-input-bg, #222);
    border: 1px solid #3B7DD8; border-radius: 4px; padding: 4px 6px; }
.yue2-t-wordwhy { border-top: 1px solid rgba(255, 255, 255, 0.12); padding-top: 5px;
    font-size: 10px; line-height: 1.45; color: var(--descrip-text, #8FA3AD); }
.yue2-t-wordknobs { margin-top: 4px; color: #9CC4E0; }
.yue2-t-wordrow { display: flex; gap: 6px; flex-wrap: wrap; }
.yue2-t-tickrow { flex-wrap: nowrap; align-items: center; cursor: pointer; }
.yue2-t-tickrow > span { min-width: 0; }
.yue2-t-nudge { min-width: 30px; padding: 2px 8px; }
.yue2-t-nudges { align-items: center; margin-bottom: 4px; }
.yue2-t-breakbox select { max-width: 100%; min-width: 0; }
.yue2-t-breakbox .yue2-t-seed { width: 56px; }
.yue2-t-words .yue2-t-now { background: rgba(240, 176, 88, 0.16); border-left-color: #F0B058;
    color: var(--input-text, #eee); }
.yue2-t-words .yue2-t-over { background: rgba(255, 255, 255, 0.05);
    border-left-color: rgba(255, 255, 255, 0.25); }
.yue2-t-slide { width: 100%; margin: 6px 0 2px; accent-color: #3B7DD8; padding: 0;
    flex: 0 0 auto; }
.yue2-t-takes { flex: 0 1 auto; min-height: 0; max-height: 30vh; overflow: auto;
    margin-bottom: 4px; }
.yue2-t-takehead { font-size: 11px; color: var(--descrip-text, #888); margin: 2px 0 4px; }
.yue2-t-takefoot { margin-top: 6px; }
.yue2-t-take { display: flex; gap: 10px; align-items: center; font-size: 12px; padding: 3px 4px;
    border-radius: 5px; cursor: pointer; color: var(--input-text, #ddd); user-select: none; }
.yue2-t-take:hover { background: rgba(255, 255, 255, 0.06); }
.yue2-t-next { display: flex; flex-direction: column; gap: 3px; align-items: flex-start;
    margin-bottom: 8px; padding: 8px 10px; border-radius: 8px;
    border: 1px solid #3B7DD8; background: rgba(59, 125, 216, 0.14); }
.yue2-t-nexthead { font-size: 12px; font-weight: 600; }
.yue2-track button.yue2-t-go { margin-top: 5px; font-size: 12px; padding: 3px 14px;
    background: #3B7DD8; border-color: #3B7DD8; color: #fff; }
.yue2-t-takename { min-width: 54px; }
.yue2-t-takegap { display: inline-block; width: 13px; }
.yue2-t-take input { accent-color: #3B7DD8; margin: 0; }
.yue2-t-was { border-bottom: 1px solid var(--border-color, #4e4e4e); padding-bottom: 5px;
    margin-bottom: 2px; }
.yue2-t-run { display: flex; gap: 8px; align-items: center; margin-bottom: 8px; }
.yue2-t-progress { flex: 1 1 auto; height: 6px; border-radius: 3px; overflow: hidden;
    background: rgba(255, 255, 255, 0.10); }
.yue2-t-fill { height: 100%; width: 0%; background: #3B7DD8; transition: width 0.2s linear; }
.yue2-t-dim { color: var(--descrip-text, #999); }
.yue2-t-warn { color: #E0A45A; }
.yue2-t-heard { color: #7ED394; }
.yue2-t-status { font-size: 12px; min-height: 18px; margin: 2px 0;
    color: var(--descrip-text, #aaa); }
.yue2-t-status.yue2-t-bad { color: #E08A8A; }
.yue2-t-list { font-size: 11px; line-height: 1.5; color: var(--descrip-text, #999);
    max-height: 50px; overflow: auto; }
.yue2-t-list .yue2-t-last { color: var(--input-text, #ddd); }
.yue2-t-hint { font-size: 11px; line-height: 1.45; color: var(--descrip-text, #888);
    margin: 4px 0 0; }
.yue2-t-foot { display: flex; gap: 8px; align-items: center; margin-top: 10px; }
.yue2-track .yue2-t-foot > button { margin: 0; font-size: 13px; padding: 6px 14px; }
.yue2-t-summary { width: 100%; height: 100%; box-sizing: border-box; overflow: hidden;
    padding: 5px 8px; border-radius: 6px; cursor: pointer; font-family: system-ui, sans-serif;
    font-size: 11px; line-height: 16px; color: var(--input-text, #ddd);
    background: var(--comfy-input-bg, #2b2b2b); border: 1px solid var(--border-color, #4e4e4e); }
.yue2-t-summary:hover { border-color: #3B7DD8; }
.yue2-t-summary div { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
`;

function installTrack(node) {
    installStyle(STYLE_ID, STYLE);
    buttonRow(node, BUTTONS, [
        { label: EDIT_LABEL, tooltip: EDIT_TOOLTIP, onClick: () => openTrack(node) },
        { label: SONGS_LABEL, tooltip: SONGS_TOOLTIP, onClick: () => chooseSong(node) },
        { label: RESET_LABEL, tooltip: RESET_TOOLTIP, onClick: () => resetTrack(node) },
    ]);
    const summary = element("div", "yue2-t-summary");
    summary.title = "Click to open the track";
    summary.addEventListener("click", () => openTrack(node));
    node.__yue2TrackSummary = summary;
    panelWidget(node, SUMMARY, summary, () => SUMMARY_H);
    showWidget(node, EDITS, false);
    showWidget(node, SONG, false);
    showWidget(node, USE_AUDIO, vueNodes());
    paintSummary(node);
    growNode(node);
}

app.registerExtension({
    name: "yue2.edit_track",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== NODE) return;

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const result = onNodeCreated?.apply(this, arguments);
            try {
                installTrack(this);
            } catch (error) {
                console.error("[YuE2] the track could not be added to this node:", error);
                showWidget(this, EDITS, true);
            }
            return result;
        };

        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const result = onConfigure?.apply(this, arguments);
            setTimeout(() => paintSummary(this), 0);
            return result;
        };

        const onDrawForeground = nodeType.prototype.onDrawForeground;
        nodeType.prototype.onDrawForeground = function (ctx) {
            const result = onDrawForeground?.apply(this, arguments);
            if (!this.flags?.collapsed && ctx) drawSwitch(this, ctx);
            return result;
        };

        const onMouseDown = nodeType.prototype.onMouseDown;
        nodeType.prototype.onMouseDown = function (event, pos) {
            if (!this.flags?.collapsed && onSwitch(this, pos)) {
                toggleAudio(this);
                return true;
            }
            return onMouseDown ? onMouseDown.apply(this, arguments) : undefined;
        };

        const onConnectionsChange = nodeType.prototype.onConnectionsChange;
        nodeType.prototype.onConnectionsChange = function () {
            const result = onConnectionsChange?.apply(this, arguments);
            paintSummary(this);
            return result;
        };

        const onExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (message) {
            const result = onExecuted?.apply(this, arguments);
            const drawn = message?.[TRACK_UI]?.[0];
            if (drawn && typeof drawn === "object") {
                if (drawn.joined && typeof drawn.was === "string" && drawn.was
                    && (audioOn(this) || !this.__yue2SongChosen)) {
                    setWidgetValue(this, SONG, drawn.was);
                    this.__yue2SongSaid = "";
                }
                this.__yue2SongChosen = false;
                this.__yue2TrackDrawn = drawn;
                this.__yue2TrackSong = message?.[AUDIO_UI]?.[0] || null;
                this.__yue2TrackStamp = Date.now();
                paintSummary(this);
                window.dispatchEvent(new CustomEvent(TRACK_EVENT, { detail: { id: this.id } }));
            }
            return result;
        };

        const onRemoved = nodeType.prototype.onRemoved;
        nodeType.prototype.onRemoved = function () {
            this.__yue2TrackWindow?.close();
            return onRemoved?.apply(this, arguments);
        };
    },
});
