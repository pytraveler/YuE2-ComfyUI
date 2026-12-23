import { clock } from "./yue2_roll.js";

export const MAX_TAKES = 4;

export const SEED_CEILING = 2147483648;

export const AUDIO_EDITS = ["gain", "fade_in", "fade_out", "normalize_peak"];

export const OPS = ["retake", "cut", "words", "notes", "extend", "move", "break", "restyle",
    ...AUDIO_EDITS];

export const MELODIES = ["same", "new"];

export const OCTAVES = [-1, 0, 1];

export const STYLE_LONGEST = 4000;

export const BREAK_BARS = [1, 16];

export const BREAK_LENGTH = 4;

export const ONE_TAKE = ["cut", "move", ...AUDIO_EDITS];

export const GAIN_DB = [-24, 12];

export const NORMALIZE_PEAK_DB = -1;

export const LONGEST_SCORE = 200000;

export const LONGEST_WORDS = 4000;

export const NOTES_APART = 2;

export const NOT_A_LIST =
    "The edits field does not hold a JSON list. 'Reset track' on the node clears it.";

export const SECONDS_CUT =
    "A cut of a song that has a score goes by whole bars, so that its score and its words can be "
    + "cut with it. Let go of Alt and select bars.";

export const PAST_THE_END = "The song stops before that, so there is nothing there to edit.";

const PY_SPACE = /^[\t\n\v\f\r \x1c-\x1f\x85\xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]*$/u;

const PY_EDGES = new RegExp("^" + PY_SPACE.source.slice(1, -2) + "+|" + PY_SPACE.source.slice(1, -2)
    + "+$", "gu");

function whole(value) {
    return typeof value === "number" && Number.isInteger(value);
}

function seedly(value) {
    return whole(value) && Number.isSafeInteger(value) && value >= 0;
}

const VARY = [0, 5];
const GUIDE = [1, 10];
const FADE = [0, 6];

function measure(item, key, where, what, span) {
    const value = given(item, key);
    if (value === null) return null;
    if (typeof value !== "number" || !Number.isFinite(value)) {
        throw new Error(where + ": " + what + " is not a number.");
    }
    if (value < span[0] || value > span[1]) {
        throw new Error(where + ": " + what + " is " + value + ", and it is between " + span[0]
            + " and " + span[1] + ".");
    }
    return value;
}

function pair(value) {
    return Array.isArray(value) && value.length === 2;
}

function given(item, name) {
    const value = item[name];
    return value === undefined ? null : value;
}

function asked(item, name, fallback) {
    return Object.prototype.hasOwnProperty.call(item, name) ? item[name] : fallback;
}

function rangeOf(item, where, op) {
    const bars = given(item, "bars");
    const seconds = given(item, "seconds");
    if (op === "extend") {
        if (bars !== null || seconds !== null) {
            throw new Error(where + " makes the song go on, which it does from where the singing "
                + "ends, so it selects no bars and no seconds.");
        }
        return { bars: null, seconds: null };
    }
    if (op === "break") {
        if (bars !== null || seconds !== null) {
            throw new Error(where + " puts a break before a bar line, which 'to' names: it selects "
                + "no bars and no seconds.");
        }
        return { bars: null, seconds: null };
    }
    if (op === "move" && (bars === null || seconds !== null)) {
        throw new Error(where + " moves sections, which go by bars: it selects bars, and 'to' "
            + "names the bar line they go to.");
    }
    if (op === "restyle" && (bars === null || seconds !== null)) {
        throw new Error(where + " sings bars in another style, which go by the score: it selects "
            + "bars, not seconds.");
    }
    if (AUDIO_EDITS.includes(op) && bars !== null) {
        throw new Error(where + " adjusts the selected audio in seconds.");
    }
    if ((op === "words" || op === "notes") && bars === null && seconds === null) {
        return { bars: null, seconds: null };
    }
    if (op === "notes" && seconds !== null) {
        throw new Error(where + " changes notes, which go by bars, and it selects seconds. Select "
            + "bars, or none: the bars whose notes changed are the ones sung again.");
    }
    if ((bars === null) === (seconds === null)) {
        throw new Error(where + " selects neither bars nor seconds, or both at once. It takes one "
            + "of them.");
    }
    const chosen = seconds === null ? bars : seconds;
    if (!pair(chosen)) {
        throw new Error(where + " selects " + (seconds === null ? "bars" : "seconds")
            + ", which is not a pair.");
    }
    if (seconds === null) {
        if (!whole(chosen[0]) || !whole(chosen[1])) {
            throw new Error(where + ": a bar is not a whole number.");
        }
        if (!(chosen[0] >= 0 && chosen[0] < chosen[1])) {
            throw new Error(where + " selects bars " + (chosen[0] + 1) + " to " + chosen[1]
                + ", which is not a stretch of a score.");
        }
        return { bars: [chosen[0], chosen[1]], seconds: null };
    }
    for (const value of chosen) {
        if (typeof value !== "number" || !Number.isFinite(value)) {
            throw new Error(where + ": a second is not a number.");
        }
    }
    if (!(chosen[0] >= 0 && chosen[0] < chosen[1])) {
        throw new Error(where + " selects " + chosen[0].toFixed(2) + " to " + chosen[1].toFixed(2)
            + " seconds, which is not a stretch of a song.");
    }
    return { bars: null, seconds: [chosen[0], chosen[1]] };
}

export function styleLengthError(style, where) {
    const length = [...style].length;
    if (length <= STYLE_LONGEST) return "";
    return where + " gives a style of " + length + " characters, and it may have "
        + STYLE_LONGEST + ".";
}

function restyling(item, where, bars) {
    let style = given(item, "style");
    if (typeof style !== "string" || PY_SPACE.test(style)) {
        throw new Error(where + " gives no style to sing in.");
    }
    style = style.replace(PY_EDGES, "");
    const tooLong = styleLengthError(style, where);
    if (tooLong) throw new Error(tooLong);
    const melody = given(item, "melody") === null ? "same" : given(item, "melody");
    if (!MELODIES.includes(melody)) {
        throw new Error(where + " asks for the melody '" + melody + "'; it is 'same' or 'new'.");
    }
    const octave = given(item, "octave") === null ? 0 : given(item, "octave");
    if (!whole(octave)) throw new Error(where + ": the octave is not a whole number.");
    if (!OCTAVES.includes(octave)) {
        throw new Error(where + " moves the voice " + octave + " octaves, and it moves it -1, 0 "
            + "or 1.");
    }
    const listed = given(item, "also") === null ? [] : given(item, "also");
    if (!Array.isArray(listed)) {
        throw new Error(where + " sings more bars in the style, and they are not a list.");
    }
    const also = [];
    for (const stretch of listed) {
        if (!pair(stretch)) {
            throw new Error(where + " sings more bars in the style that are not a pair.");
        }
        if (!whole(stretch[0])) throw new Error(where + ": the first bar is not a whole number.");
        if (!whole(stretch[1])) throw new Error(where + ": the last bar is not a whole number.");
        if (!(stretch[0] >= 0 && stretch[0] < stretch[1])) {
            throw new Error(where + " sings bars " + (stretch[0] + 1) + " to " + stretch[1]
                + " in the style, which is not a stretch of a score.");
        }
        also.push([stretch[0], stretch[1]]);
    }
    const ordered = [bars].concat(also).sort((one, two) => one[0] - two[0] || one[1] - two[1]);
    for (let at = 1; at < ordered.length; at += 1) {
        if (ordered[at][0] < ordered[at - 1][1]) {
            throw new Error(where + " sings bars " + (ordered[at - 1][0] + 1) + " to "
                + ordered[at - 1][1] + " and bars " + (ordered[at][0] + 1) + " to "
                + ordered[at][1] + " in another style, and those overlap. Each stretch is sung "
                + "once.");
        }
    }
    const result = { style, melody, octave, also };
    if (given(item, "loras") !== null) result.loras = adapterRows(item.loras, where);
    return result;
}

function adapterRows(value, where) {
    if (!Array.isArray(value)) throw new Error(where + ": LoRA rows must be a list.");
    return value.map((row, index) => {
        if (!row || typeof row !== "object" || Array.isArray(row)) {
            throw new Error(where + ": LoRA row " + (index + 1) + " is not an object.");
        }
        if (row.name !== undefined && typeof row.name !== "string") {
            throw new Error(where + ": LoRA name must be text.");
        }
        if (row.on !== undefined && typeof row.on !== "boolean") {
            throw new Error(where + ": LoRA on must be true or false.");
        }
        const entry = { name: (row.name || "").replace(PY_EDGES, ""), on: row.on !== false };
        for (const half of ["ar", "nar"]) {
            const number = row[half] === undefined ? 1 : row[half];
            if (typeof number !== "number" || !Number.isFinite(number) || Math.abs(number) > 10) {
                throw new Error(where + ": LoRA " + half + " strength must be between -10 and 10.");
            }
            entry[half] = number;
        }
        return entry;
    });
}

function editOf(item, index, takes) {
    const where = "Edit " + (index + 1);
    if (!item || typeof item !== "object" || Array.isArray(item)) {
        throw new Error(where + " is not an object with an 'op' in it.");
    }
    const op = given(item, "op");
    if (!OPS.includes(op)) {
        throw new Error(where + " asks for '" + op + "', which is not something an edit does. "
            + "Choose from " + OPS.join(", ") + ".");
    }
    const span = rangeOf(item, where, op);
    if (("smart" in item && typeof item.smart !== "boolean") || (item.smart && op !== "words")) {
        throw new Error(where + " needs a boolean 'smart' for a change of words only.");
    }
    if (op !== "restyle" && given(item, "loras") !== null) {
        throw new Error(where + " selects LoRAs, which only a restyle can do.");
    }
    if (op === "cut") {
        return { op, bars: span.bars, seconds: span.seconds, seed: 0, takes: 1, take: null,
                 vary: null, guide: null, lines: null, text: null, score: null,
                 fade: measure(item, "fade", where, "the fade", FADE), to: null, length: null,
                 at: null };
    }
    if (AUDIO_EDITS.includes(op)) {
        const edit = { op, bars: null, seconds: span.seconds, seed: 0, takes: 1, take: null,
                       vary: null, guide: null, fade: null, lines: null, text: null, score: null,
                       to: null, length: null, at: null };
        if (op === "gain") {
            if (!Object.hasOwn(item, "db")) {
                throw new Error(where + " needs a gain in dB or null to mute.");
            }
            edit.db = measure(item, "db", where, "the gain in dB", GAIN_DB);
        }
        return edit;
    }
    if (op === "move") {
        const to = given(item, "to");
        if (to === null) {
            throw new Error(where + " moves sections, which go by bars: it selects bars, and 'to' "
                + "names the bar line they go to.");
        }
        if (!whole(to)) throw new Error(where + ": the bar line the bars go to is not a whole number.");
        if (to < 0) {
            throw new Error(where + " moves bars to bar line " + (to + 1) + ", which is before the "
                + "song.");
        }
        return { op, bars: span.bars, seconds: null, seed: 0, takes: 1, take: null, vary: null,
                 guide: null, fade: null, lines: null, text: null, score: null, to,
                 length: null, at: null };
    }
    const seed = asked(item, "seed", 0);
    if (!whole(seed)) throw new Error(where + ": the seed is not a whole number.");
    if (!seedly(seed)) {
        throw new Error(where + ": the seed is not between 0 and 2**53 - 1, the numbers the "
            + "track window can write back without changing them.");
    }
    const wanted = asked(item, "takes", takes);
    if (!whole(wanted) || wanted < 1 || wanted > MAX_TAKES) {
        throw new Error(where + " asks for " + wanted + " takes; between 1 and " + MAX_TAKES
            + " can be sung.");
    }
    const take = given(item, "take");
    if (take !== null) {
        if (!whole(take)) throw new Error(where + ": the take kept is not a whole number.");
        if (take < 0 || take >= wanted) {
            throw new Error(where + " keeps take " + (take + 1) + " of " + wanted + ".");
        }
    }
    let lines = null;
    let said = null;
    if (op === "words") {
        const chosen = given(item, "lines");
        if (!pair(chosen)) {
            throw new Error(where + " does not say which lines of the words it rewrites.");
        }
        if (!whole(chosen[0])) throw new Error(where + ": the first line is not a whole number.");
        if (!whole(chosen[1])) throw new Error(where + ": the last line is not a whole number.");
        if (!(chosen[0] >= 0 && chosen[0] < chosen[1])) {
            throw new Error(where + " rewrites lines " + (chosen[0] + 1) + " to " + chosen[1]
                + ", which is not a stretch of words.");
        }
        const words = given(item, "text");
        if (typeof words !== "string") {
            throw new Error(where + " holds no new words to sing.");
        }
        lines = [chosen[0], chosen[1]];
        said = words;
    }
    let score = null;
    if (op === "notes") {
        score = given(item, "score");
        if (typeof score !== "string" || PY_SPACE.test(score)) {
            throw new Error(where + " holds no score to sing.");
        }
        if (score.length > LONGEST_SCORE && [...score].length > LONGEST_SCORE) {
            throw new Error(where + " holds a score far longer than any song.");
        }
    }
    if (op === "extend") {
        const words = given(item, "text");
        said = words === null ? "" : words;
        if (typeof said !== "string") {
            throw new Error(where + " holds new words that are not text.");
        }
        if (said.length > LONGEST_WORDS && [...said].length > LONGEST_WORDS) {
            throw new Error(where + " goes on with more than " + LONGEST_WORDS
                + " characters of words.");
        }
    }
    let to = null;
    let length = null;
    let at = null;
    if (op === "break") {
        to = given(item, "to");
        if (to === null) {
            throw new Error(where + " puts a break before a bar line, which 'to' names: it selects "
                + "no bars and no seconds.");
        }
        if (!whole(to)) {
            throw new Error(where + ": the bar line the break goes before is not a whole number.");
        }
        if (to < 0) {
            throw new Error(where + " puts a break before bar line " + (to + 1) + ", which is "
                + "before the song.");
        }
        length = asked(item, "length", BREAK_LENGTH);
        if (!whole(length)) throw new Error(where + ": the bars of the break is not a whole number.");
        if (length < BREAK_BARS[0] || length > BREAK_BARS[1]) {
            throw new Error(where + " asks for a break of " + length + " bars; it has "
                + BREAK_BARS[0] + " to " + BREAK_BARS[1] + ".");
        }
        at = given(item, "at");
        if (at !== null && !whole(at)) {
            throw new Error(where + ": the beat the break goes in at is not a whole number.");
        }
    }
    const edit = { op, bars: span.bars, seconds: span.seconds, seed, takes: wanted, take,
                   vary: measure(item, "vary", where, "the variety", VARY),
                   guide: measure(item, "guide", where, "the guide", GUIDE), fade: null,
                   lines, text: said, score, to, length, at };
    if (item.smart && !span.bars && !span.seconds) edit.smart = true;
    return op === "restyle" ? { ...edit, ...restyling(item, where, span.bars) } : edit;
}

export function readEdits(text, takes = 1) {
    if (text === null || text === undefined) return { edits: [], error: "", song: "" };
    if (typeof text !== "string") return { edits: [], error: NOT_A_LIST, song: "" };
    const body = text.trim();
    if (!body) return { edits: [], error: "", song: "" };
    let found = null;
    try {
        found = JSON.parse(body);
    } catch (error) {
        return { edits: [], error: NOT_A_LIST, song: "" };
    }
    let song = "";
    if (found && typeof found === "object" && !Array.isArray(found)) {
        if (found.song !== undefined && typeof found.song !== "string") {
            return { edits: [], error: NOT_A_LIST, song: "" };
        }
        song = (found.song || "").trim();
        found = found.edits;
    }
    if (!Array.isArray(found)) return { edits: [], error: NOT_A_LIST, song: "" };
    const edits = [];
    for (let index = 0; index < found.length; index += 1) {
        try {
            edits.push(editOf(found[index], index, takes));
        } catch (error) {
            return { edits: [], error: error.message, song };
        }
    }
    return { edits, error: "", song };
}

export function writeEdits(edits, song = "") {
    const items = editItems(edits);
    return song ? JSON.stringify({ song, edits: items }) : JSON.stringify(items);
}

function editItems(edits) {
    return (edits || []).map((edit) => {
        const item = { op: edit.op };
        if (edit.bars) item.bars = [edit.bars[0], edit.bars[1]];
        else if (edit.seconds) item.seconds = [edit.seconds[0], edit.seconds[1]];
        if (edit.op === "gain") item.db = edit.db;
        if (edit.op === "words") {
            item.lines = [edit.lines[0], edit.lines[1]];
            item.text = edit.text;
            if (edit.smart) item.smart = true;
        }
        if (edit.op === "notes") item.score = edit.score;
        if (edit.op === "extend") item.text = edit.text;
        if (edit.op === "move") item.to = edit.to;
        if (edit.op === "break") {
            item.to = edit.to;
            item.length = edit.length;
            if (whole(edit.at)) item.at = edit.at;
        }
        if (edit.op === "restyle") {
            item.style = edit.style;
            item.melody = edit.melody;
            item.octave = edit.octave;
            if (edit.also && edit.also.length) item.also = edit.also.map((one) => [one[0], one[1]]);
            if (edit.loras !== undefined && edit.loras !== null) {
                item.loras = edit.loras.map((row) => ({ ...row }));
            }
        }
        if (edit.op === "retake" || edit.op === "words" || edit.op === "notes"
            || edit.op === "extend" || edit.op === "break" || edit.op === "restyle") {
            item.seed = edit.seed;
            item.takes = edit.takes;
            if (edit.take !== null && edit.take !== undefined) item.take = edit.take;
            if (typeof edit.vary === "number") item.vary = edit.vary;
            if (typeof edit.guide === "number") item.guide = edit.guide;
        } else if (typeof edit.fade === "number") {
            item.fade = edit.fade;
        }
        return item;
    });
}

export function newSeed() {
    return Math.floor(Math.random() * SEED_CEILING);
}

export function barCount(grid) {
    const lines = grid && Array.isArray(grid.bars) ? grid.bars : [];
    return Math.max(0, lines.length - 1);
}

export function lineAt(grid, bar) {
    const lines = grid && Array.isArray(grid.bars) ? grid.bars : [];
    if (!lines.length) return 0;
    const at = Math.max(0, Math.min(lines.length - 1, Math.round(bar)));
    return lines[at];
}

export function nearestIn(values, second) {
    let best = -1;
    let gap = Infinity;
    for (let index = 0; index < values.length; index += 1) {
        const away = Math.abs(values[index] - second);
        if (away < gap) {
            gap = away;
            best = index;
        }
    }
    return best;
}

export function barAt(grid, second) {
    const lines = grid && Array.isArray(grid.bars) ? grid.bars : [];
    let found = 0;
    for (let index = 0; index < lines.length - 1; index += 1) {
        if (lines[index] <= second) found = index;
    }
    return found;
}

export function snapped(grid, second, toBeats) {
    if (!grid) return { second, bar: null };
    const lines = toBeats ? grid.beats || [] : grid.bars || [];
    const at = nearestIn(lines, second);
    if (at < 0) return { second, bar: null };
    return { second: lines[at], bar: toBeats ? null : at };
}

export function selectSeconds(from, to) {
    return { from: Math.min(from, to), to: Math.max(from, to), first: null, stop: null };
}

export function selectBars(grid, first, stop) {
    const count = barCount(grid);
    if (!count) return null;
    const low = Math.max(0, Math.min(count - 1, Math.min(first, stop)));
    const high = Math.max(low + 1, Math.min(count, Math.max(first, stop)));
    return { from: lineAt(grid, low), to: lineAt(grid, high), first: low, stop: high };
}

export function selectionBetween(grid, from, to, toBeats) {
    if (!grid || toBeats) {
        const low = snapped(grid, Math.min(from, to), true);
        const high = snapped(grid, Math.max(from, to), true);
        if (low.second === high.second) return null;
        return selectSeconds(low.second, high.second);
    }
    const low = snapped(grid, Math.min(from, to), false);
    const high = snapped(grid, Math.max(from, to), false);
    return selectBars(grid, low.bar, high.bar === low.bar ? low.bar + 1 : high.bar);
}

export function sectionsBetween(grid, from, to) {
    const sections = grid && Array.isArray(grid.sections) ? grid.sections : [];
    return sections.filter((section) => section.end > from + 0.001 && section.start < to - 0.001);
}

export function sectionAt(grid, second) {
    const sections = grid && Array.isArray(grid.sections) ? grid.sections : [];
    let found = null;
    for (const section of sections) {
        if (section.start <= second) found = section;
    }
    return found || sections[0] || null;
}

export function spanText(from, to, precise = false) {
    const time = (second) => {
        if (!precise) return clock(second);
        const milliseconds = Math.max(0, Math.round(second * 1000));
        return clock(milliseconds / 1000) + "." + String(milliseconds % 1000).padStart(3, "0");
    };
    return time(from) + "-" + time(to);
}

export function barsText(first, stop) {
    return stop - first === 1 ? "bar " + (first + 1) : "bars " + (first + 1) + "-" + stop;
}

export function describeSelection(selection, precise = false) {
    if (!selection) return "";
    const when = spanText(selection.from, selection.to, precise);
    if (selection.first === null) return when;
    return barsText(selection.first, selection.stop) + ", " + when;
}

export function linesText(first, stop) {
    return stop - first === 1 ? "line " + (first + 1) : "lines " + (first + 1) + "-" + stop;
}

export function sungLines(text) {
    return String(text === null || text === undefined ? "" : text).split(/\r?\n/)
        .map((line) => line.trim())
        .filter((line) => /\p{L}|\p{N}/u.test(line) && !/^\[[^\]]*\]$/.test(line));
}

function goingOn(edit) {
    const sung = sungLines(edit.text);
    if (!sung.length) return "A new ending";
    const more = sung.length - 1;
    return "Go on with \"" + sung[0] + "\""
        + (more ? " and " + more + (more === 1 ? " more line" : " more lines") : "");
}

export function restyledBars(edit) {
    return [edit.bars].concat(edit.also || []).sort((one, two) => one[0] - two[0])
        .map((one) => barsText(one[0], one[1])).join(" and ");
}

export function restyleTitle(edit) {
    const said = [...String(edit.style || "")];
    const short = said.length > 40 ? said.slice(0, 39).join("") + "\u2026" : said.join("");
    return "\"" + short + "\"";
}

export function describeAudioEdit(op, seconds, db) {
    const at = " at " + spanText(...seconds, true);
    if (op === "gain") {
        const level = db === null ? "Mute" : "Gain " + (db > 0 ? "+" : "") + db + " dB";
        return level + at;
    }
    if (op === "normalize_peak") return "Normalize peak to " + NORMALIZE_PEAK_DB + " dBFS" + at;
    return (op === "fade_in" ? "Fade in" : "Fade out") + at;
}

export function describeEdit(edit, index, count = 0) {
    if (AUDIO_EDITS.includes(edit.op)) {
        return (index + 1) + ". " + describeAudioEdit(edit.op, edit.seconds, edit.db);
    }
    const named = { cut: "Cut", words: "New words", retake: "Retake", notes: "New notes",
                    move: "Move" };
    const what = edit.op === "extend" ? goingOn(edit)
        : edit.op === "break" ? "A break of " + edit.length + (edit.length === 1 ? " bar" : " bars")
        : edit.op === "restyle" ? "Style " + restyleTitle(edit)
        : named[edit.op] || "Retake";
    let where = "";
    if (edit.op === "move") {
        where = barsText(edit.bars[0], edit.bars[1]) + (count && edit.to >= count ? " to the end"
            : " before bar " + (edit.to + 1));
    } else if (edit.op === "break") where = "before bar " + (edit.to + 1) + beatsFrom(edit.at);
    else if (edit.op === "restyle") {
        where = restyledBars(edit) + (edit.melody === "new" ? ", a new melody" : "")
            + (edit.octave ? (edit.octave < 0 ? ", an octave down" : ", an octave up") : "");
    }
    else if (edit.bars) where = barsText(edit.bars[0], edit.bars[1]);
    else if (edit.seconds) where = spanText(edit.seconds[0], edit.seconds[1]);
    else if (edit.lines) where = linesText(edit.lines[0], edit.lines[1]);
    else if (edit.op !== "extend") where = "the bars they change";
    const joiner = edit.op === "extend" ? "" : edit.op === "words" ? " for "
        : edit.op === "notes" || edit.op === "restyle" ? " in "
        : edit.op === "move" || edit.op === "break" ? " " : " of ";
    const kept = !ONE_TAKE.includes(edit.op) && edit.take !== null && edit.take !== undefined
        ? ", take " + (edit.take + 1) + " of " + edit.takes : "";
    const extra = [];
    if (edit.smart) extra.push("Smart Replace");
    if (typeof edit.vary === "number") extra.push("variety " + edit.vary.toFixed(2));
    if (typeof edit.guide === "number") extra.push("guide " + edit.guide.toFixed(1));
    if (typeof edit.fade === "number") extra.push("fade " + edit.fade.toFixed(1) + " s");
    if (edit.op === "restyle" && edit.loras !== undefined && edit.loras !== null) {
        extra.push(adapterText(edit));
    }
    return (index + 1) + ". " + what + joiner + where + kept
        + (extra.length ? ", " + extra.join(", ") : "");
}

export function adapterText(edit) {
    if (edit.loras === undefined || edit.loras === null) return "LoRA: as in the original song";
    const active = edit.loras.filter((row) => row.on !== false && row.name && (row.ar || row.nar));
    return active.length ? "LoRA: " + active.map((row) => row.name + " (AR " + row.ar
        + ", NAR " + row.nar + ")").join("; ") : "LoRA: none";
}

function twoDigits(value) {
    return String(value).padStart(2, "0");
}

function srtTime(ms) {
    return twoDigits(Math.floor(ms / 3600000)) + ":" + twoDigits(Math.floor(ms / 60000) % 60)
        + ":" + twoDigits(Math.floor(ms / 1000) % 60) + "," + String(ms % 1000).padStart(3, "0");
}

function lrcTime(ms) {
    const ticks = Math.round(ms / 10);
    return "[" + twoDigits(Math.floor(ticks / 6000)) + ":" + twoDigits(Math.floor(ticks / 100) % 60)
        + "." + twoDigits(ticks % 100) + "]";
}

export function lyricFiles(song, take) {
    const before = take?.index === -1;
    const text = before ? song?.before_words?.lyrics : song?.lyrics;
    const spans = before ? song?.before_words?.lines : (take ? take.lines : song?.lines);
    const end = Math.round((take?.total ?? song?.seconds) * 1000);
    if (typeof text !== "string" || !Array.isArray(spans) || !spans.length || !Number.isFinite(end)) return null;
    const raw = text.split(/\r\n?|\n|\v|\f|[\u001c-\u001e\u0085\u2028\u2029]/);
    const cues = [];
    for (const span of spans) {
        if (!Array.isArray(span)) return null;
        const [index, from, to] = span;
        if (!Number.isInteger(index)) return null;
        const line = raw[index]?.trim();
        if (!line || !Number.isFinite(from) || !Number.isFinite(to)) return null;
        const start = Math.max(0, Math.round(from * 1000));
        const stop = Math.min(end, Math.round(to * 1000));
        const last = cues.at(-1);
        if (start >= end || stop < start || (last && start < last.start)) return null;
        if (last && lrcTime(last.start) === lrcTime(start)) {
            last.lines.push(line);
            last.stop = Math.max(last.stop, stop);
        } else {
            if (last) last.stop = Math.min(last.stop, start);
            cues.push({ start, stop, lines: [line] });
        }
    }
    if (cues.some((cue) => cue.stop <= cue.start)) return null;
    const lrc = [];
    const srt = [];
    for (const [i, cue] of cues.entries()) {
        lrc.push(lrcTime(cue.start) + cue.lines.join(" "));
        if ((cues[i + 1]?.start ?? end) - cue.stop >= 2000) lrc.push(lrcTime(cue.stop));
        srt.push(String(i + 1), srtTime(cue.start) + " --> " + srtTime(cue.stop), ...cue.lines, "");
    }
    return { lrc: lrc.join("\r\n") + "\r\n", srt: srt.join("\r\n") + "\r\n" };
}

export function wordsFor(lines, said, takes, seed, selection = null, knobs = {}) {
    const edit = { op: "words", bars: null, seconds: null, seed,
                   takes: Math.max(1, Math.min(MAX_TAKES, takes)), take: null,
                   vary: null, guide: null, fade: null,
                   lines: [lines[0], lines[1]], text: String(said), score: null, to: null };
    if (!selection && knobs.smart && lines[1] === lines[0] + 1) edit.smart = true;
    if (selection && selection.first !== null && selection.first !== undefined) {
        edit.bars = [selection.first, selection.stop];
    } else if (selection) {
        edit.seconds = [Number(selection.from.toFixed(3)), Number(selection.to.toFixed(3))];
    }
    if (typeof knobs.vary === "number") edit.vary = knobs.vary;
    if (typeof knobs.guide === "number") edit.guide = knobs.guide;
    return edit;
}

export function extendFor(text, takes, seed, knobs = {}) {
    const edit = { op: "extend", bars: null, seconds: null, seed,
                   takes: Math.max(1, Math.min(MAX_TAKES, takes)), take: null,
                   vary: null, guide: null, fade: null, lines: null,
                   text: String(text === null || text === undefined ? "" : text).trim(),
                   score: null, to: null };
    if (typeof knobs.vary === "number") edit.vary = knobs.vary;
    if (typeof knobs.guide === "number") edit.guide = knobs.guide;
    return edit;
}

export function lastSung(lyrics) {
    const blocks = [];
    let current = null;
    for (const raw of String(lyrics || "").replace(/\r\n?/g, "\n").split("\n")) {
        const line = raw.trim();
        if (/^\[[^\]]*\]$/.test(line)) {
            current = { tag: line, lines: [] };
            blocks.push(current);
        } else if (line) {
            if (!current) {
                current = { tag: "", lines: [] };
                blocks.push(current);
            }
            current.lines.push(line);
        }
    }
    const sung = blocks.filter((block) => block.lines.some((line) => /\p{L}|\p{N}/u.test(line)));
    const last = sung[sung.length - 1];
    if (!last) return "";
    return (last.tag ? [last.tag] : []).concat(last.lines).join("\n");
}

export function stretchesOf(changed, apart = NOTES_APART) {
    const bars = [...new Set((changed || []).filter((bar) => whole(bar) && bar >= 0))]
        .sort((a, b) => a - b);
    const found = [];
    for (const bar of bars) {
        const last = found[found.length - 1];
        if (last && bar - last[1] < apart) last[1] = bar + 1;
        else found.push([bar, bar + 1]);
    }
    return found;
}

export function notesFor(score, changed, takes, seeds, selection = null, knobs = {}) {
    const stretches = stretchesOf(changed);
    const inside = selection && selection.first !== null && selection.first !== undefined
        && stretches.length
        && stretches.every(([first, stop]) => first >= selection.first && stop <= selection.stop);
    const wanted = inside ? [[selection.first, selection.stop]]
        : stretches.length ? stretches : [null];
    return wanted.map((bars, index) => {
        const edit = { op: "notes", bars: bars ? [bars[0], bars[1]] : null, seconds: null,
                       seed: seeds[index],
                       takes: Math.max(1, Math.min(MAX_TAKES, takes)), take: null,
                       vary: null, guide: null, fade: null, lines: null, text: null,
                       score: String(score), to: null };
        if (typeof knobs.vary === "number") edit.vary = knobs.vary;
        if (typeof knobs.guide === "number") edit.guide = knobs.guide;
        return edit;
    });
}

export function editFor(selection, op, takes, seed, knobs = {}) {
    const edit = { op, bars: null, seconds: null, seed: 0, takes: 1, take: null,
                   vary: null, guide: null, fade: null, lines: null, text: null, score: null,
                   to: null };
    if (selection.first === null) {
        edit.seconds = [Number(selection.from.toFixed(3)), Number(selection.to.toFixed(3))];
    } else {
        edit.bars = [selection.first, selection.stop];
    }
    if (op === "retake") {
        edit.seed = seed;
        edit.takes = Math.max(1, Math.min(MAX_TAKES, takes));
        if (typeof knobs.vary === "number") edit.vary = knobs.vary;
        if (typeof knobs.guide === "number") edit.guide = knobs.guide;
    } else if (typeof knobs.fade === "number") {
        edit.fade = knobs.fade;
    }
    return edit;
}

export function audioEditFor(selection, op, db) {
    const seconds = [Math.max(0, selection.from), selection.to]
        .map((second) => Number(second.toFixed(6)));
    return editOf({ op, seconds, db }, 0, 1);
}

export function beatsFrom(at) {
    if (!whole(at)) return "";
    if (at === 0) return ", on its downbeat";
    const count = Math.abs(at);
    return ", " + count + (count === 1 ? " beat " : " beats ") + (at < 0 ? "ahead of it" : "into it");
}

export function breakFor(to, length, takes, seed, knobs = {}, at = null) {
    const edit = { op: "break", bars: null, seconds: null, seed,
                   takes: Math.max(1, Math.min(MAX_TAKES, takes)), take: null,
                   vary: null, guide: null, fade: null, lines: null, text: null, score: null, to,
                   length: Math.max(BREAK_BARS[0], Math.min(BREAK_BARS[1], Math.round(length))),
                   at: whole(at) ? at : null };
    if (typeof knobs.vary === "number") edit.vary = knobs.vary;
    if (typeof knobs.guide === "number") edit.guide = knobs.guide;
    return edit;
}

export function breakLines(grid) {
    const count = barCount(grid);
    return sectionLines(grid).filter((bar) => bar > 0 && bar < count);
}

function breakSides(grid, to) {
    const sections = grid && Array.isArray(grid.sections) ? grid.sections : [];
    const ahead = sections.filter((section) => section.bar < to)
        .sort((one, two) => two.bar - one.bar)[0];
    const next = sections.find((section) => section.bar === to);
    return [ahead ? ahead.name : "bar " + to, next ? next.name : "bar " + (to + 1)];
}

export function breakBetween(grid, to) {
    const [ahead, next] = breakSides(grid, to);
    return "after the " + ahead + ", before the " + next;
}

export function breakPair(grid, to) {
    const [ahead, next] = breakSides(grid, to);
    return ahead + " \u2192 " + next;
}

export function breakLineFor(grid, selection) {
    const lines = breakLines(grid);
    if (!lines.length) return null;
    if (selection) {
        const bars = selection.first !== null && selection.first !== undefined;
        if (bars && lines.includes(selection.stop)) return selection.stop;
        const seconds = lines.map((bar) => lineAt(grid, bar));
        return lines[nearestIn(seconds, bars ? lineAt(grid, selection.stop) : selection.to)];
    }
    const chorus = grid.sections.find((section) => lines.includes(section.bar)
        && labelOf(section.name) === "chorus");
    return chorus ? chorus.bar : lines[0];
}

export function restyleFor(selection, also, style, melody, octave, takes, seed, knobs = {}) {
    const edit = { op: "restyle", bars: [selection.first, selection.stop], seconds: null, seed,
                   takes: Math.max(1, Math.min(MAX_TAKES, takes)), take: null,
                   vary: null, guide: null, fade: null, lines: null, text: null, score: null,
                   to: null, length: null, at: null,
                   style: String(style || "").replace(PY_EDGES, ""),
                   melody: MELODIES.includes(melody) ? melody : "same",
                   octave: OCTAVES.includes(octave) ? octave : 0,
                   also: (also || []).map((one) => [one[0], one[1]]) };
    if (typeof knobs.vary === "number") edit.vary = knobs.vary;
    if (typeof knobs.guide === "number") edit.guide = knobs.guide;
    if (knobs.loras !== undefined && knobs.loras !== null) {
        edit.loras = adapterRows(knobs.loras, "This edit");
    }
    return edit;
}

export function sectionStretch(grid, selection) {
    const sections = grid && Array.isArray(grid.sections) ? grid.sections : [];
    if (!selection || selection.first === null || selection.first === undefined) return null;
    const inside = sections.filter((section) => section.bar >= selection.first
        && section.bar + section.bars <= selection.stop);
    if (inside.length !== 1 || inside[0].bar !== selection.first
        || inside[0].bar + inside[0].bars !== selection.stop) return null;
    return inside[0];
}

export function sameSections(grid, selection) {
    const chosen = sectionStretch(grid, selection);
    if (!chosen) return [];
    const name = sectionName(chosen);
    return grid.sections.filter((section) => section !== chosen && sectionName(section) === name)
        .map((section) => [section.bar, section.bar + section.bars]);
}

export function moveFor(first, stop, to) {
    return { op: "move", bars: [first, stop], seconds: null, seed: 0, takes: 1, take: null,
             vary: null, guide: null, fade: null, lines: null, text: null, score: null, to };
}

export function sectionLines(grid) {
    const sections = grid && Array.isArray(grid.sections) ? grid.sections : [];
    const count = barCount(grid);
    return [...new Set(sections.map((section) => section.bar).concat(count ? [count] : []))]
        .sort((a, b) => a - b);
}

export function wholeSections(grid, first, stop) {
    const lines = sectionLines(grid);
    return lines.includes(first) && lines.includes(stop) && first < stop;
}

export function dropLine(grid, first, stop, second) {
    const lines = sectionLines(grid);
    const at = lines.filter((bar) => bar < first || bar > stop);
    if (!at.length) return null;
    const seconds = at.map((bar) => lineAt(grid, bar));
    return at[nearestIn(seconds, second)];
}

export function cutEdge(selection, grid, seconds) {
    const bars = barCount(grid);
    if (!selection) return "";
    const head = selection.first === null ? selection.from <= 0.02 : selection.first === 0;
    const tail = selection.first === null ? selection.to >= seconds - 0.02
        : bars > 0 && selection.stop >= bars;
    if (head === tail) return "";
    return head ? "head" : "tail";
}

export function whyNotCut(selection, hasScore) {
    if (!selection) return "Select a stretch of the song first.";
    if (hasScore && selection.first === null) return SECONDS_CUT;
    return "";
}

export function whyNotEdit(selection, seconds) {
    if (!selection) return "Select a stretch of the song first.";
    if (selection.from >= seconds - 0.001) return PAST_THE_END;
    return "";
}

export function withTake(edits, index, take) {
    return edits.map((edit, at) => (at === index ? { ...edit, take } : edit));
}

export function withTakes(edits, index, takes) {
    return edits.map((edit, at) => (at === index
        ? { ...edit, takes, take: edit.take !== null && edit.take < takes ? edit.take : null }
        : edit));
}

export function dropLast(edits) {
    return edits.slice(0, Math.max(0, edits.length - 1));
}

export function sameEdits(one, other) {
    const bare = (edits) => (edits || []).map((edit) => ({ ...edit, take: null }));
    return writeEdits(bare(one)) === writeEdits(bare(other));
}

export const SECTION_TAGS = ["intro", "verse", "pre-chorus", "chorus", "post-chorus", "bridge",
    "outro", "rap", "interlude", "instrumental", "solo", "fade-out", "pre-outro", "loop",
    "intro and verse", "pre-chorus and chorus", "verse and pre-chorus", "theme", "development",
    "variation", "irregular", "preshot", "silence"];

export const TAG_ALIASES = {
    "prechorus": "pre-chorus", "pre chorus": "pre-chorus", "post chorus": "post-chorus",
    "hook": "chorus", "refrain": "chorus",
};

export const QUIET_SECTIONS = ["intro", "interlude", "instrumental", "solo", "fade-out",
    "silence", "preshot"];

export function labelOf(tag) {
    let clean = String(tag === null || tag === undefined ? "" : tag)
        .toLowerCase().replace(/_/g, " ").replace(/^[\s\x1c-\x1f]+|[\s\x1c-\x1f]+$/gu, "")
        .replace(/[\s\x1c-\x1f]+/gu, " ");
    clean = clean.replace(/[\s\x1c-\x1f\p{Nd}:.#-]+$/u, "");
    clean = TAG_ALIASES[clean] || clean;
    return SECTION_TAGS.includes(clean) ? clean : "verse";
}

export function sectionName(section) {
    return String(section && section.name !== null && section.name !== undefined
        ? section.name : "").toLowerCase().trim().replace(/\s+/g, " ");
}

export function pairSections(names, labels, notes) {
    if (!labels.length) return [];
    const found = [];
    let at = 0;
    for (const label of labels) {
        while (at < names.length && names[at] !== label) at += 1;
        if (at >= names.length) break;
        found.push(at);
        at += 1;
    }
    if (found.length === labels.length) return found;
    if (Array.isArray(notes) && notes.length === names.length) {
        const sung = [];
        for (let index = 0; index < names.length; index += 1) {
            if (Number(notes[index]) > 0) sung.push(index);
        }
        if (sung.length === labels.length) return sung;
    }
    for (const quiet of [QUIET_SECTIONS, QUIET_SECTIONS.concat(["outro"]), []]) {
        const left = [];
        for (let index = 0; index < names.length; index += 1) {
            if (!quiet.includes(names[index])) left.push(index);
        }
        if (left.length === labels.length) return left;
    }
    return found.length ? found : null;
}
