# Changelog

[Russian version](CHANGELOG_RU.md)

The version in `pyproject.toml`, the git tag and the release on GitHub always say
the same thing; the release workflow refuses a tag that disagrees with
`pyproject.toml`, or one that either changelog has no section for. The section it
finds is published as the release notes, English above Russian.

## 0.24.0 - 2026-12-23

- **YuE2 Vocals Only** now returns the backing on a second output,
  `instrumental`. Connect the full mix. Existing `vocals` connections stay
  in place and the separator runs once.
- **Edit Track** exports synced lyrics (LRC) and subtitles (SRT) from the
  Words panel. Files follow the full version you are listening to, including
  **As it was**. The buttons require measured line times.
- **Generation Info** includes the pack version, VAE and, when available,
  layer count and file precision in JSON and text. Existing outputs keep
  their order. The console logs the pack version at startup and the selected
  checkpoint details before loading the model.

Restart ComfyUI and refresh the browser after updating.

## 0.23.0 - 2026-12-19

- **Smart Replace** checks uncertain word boundaries on short clips and
  uses the vocal score when it matches the lyrics. If needed, it checks
  the isolated voice. If it cannot locate the words reliably, it asks for
  a selection on the waveform before singing. This protects instrumental
  breaks when the aligner puts several words at the same instant.
- **Edit Track** highlights the words sung again and the surrounding
  audio blended into the recording for each take. Times include fractions
  of a second. Short replacements get more context during speech recognition.

Restart ComfyUI and refresh the browser after updating. Manual selections
and edits saved without Smart Replace keep their previous behaviour.

## 0.22.2 - 2026-12-19

- **YuE2 Options** now accepts up to 256 acoustic steps (`ode_steps`), up
  from 64. The default stays at 32. Existing workflows keep their settings.
  More steps take longer and can change the sound without improving quality.
- The nodes now warn when the score or song reaches its token limit, even
  when generating without a score. The `generation_info` JSON records each
  limit separately in `truncated.abc` and `truncated.semantic`.

## 0.22.1 - 2026-12-17

- **Apply & Run** in Edit Track closes the editor and runs the full workflow
  with the chosen take, including Save Audio. **Render** still previews edits
  in the editor and **Close** only closes the window.
- When a saved original is available, **Apply & Run** offers to switch off
  the connected `audio` input and use that song. The cable stays connected.

## 0.22.0 - 2026-12-17

- **YuE2 Import Audio** prepares an existing recording for Edit Track with
  YuE2-3B. Retake by seconds or connect an ABC score to edit bars. The
  original audio is saved with the song. Thanks to
  [Mikhail Sirotkin (@mnsir)](https://github.com/mnsir) for the proposal,
  measurements and MERT implementation notes in
  [#20](https://github.com/pytraveler/YuE2-ComfyUI/issues/20).
- **Smart Replace** in Edit Track narrows a lyric change to the words
  replaced in a line. Manual selections and previously saved edits keep
  their original ranges.
- **Template 13 - Import and edit a recording** connects Refined + HeadBeats,
  automatic lyric recognition, Import Audio and Edit Track. Choose a file,
  run once, then click a lyric line in the track editor.
- A Retake uses the selected bar lines if both ends would otherwise snap
  to the same vocal pickup.

## 0.21.0 - 2026-12-15

- Select `rs_256_v1` in **YuE2 Options** to decode a performance through
  Ruach Studio's U1 + D256 in FP32. Both files (39 + 813 MB, CC BY-NC 4.0)
  download on demand with SHA-256 checks. `standard` remains the default.
- Compare the same performance with **Decode Latents**. Local edits with
  this decoder use the full song for context and may take longer.
- Verified FTW 4.6B v2 BF16 and INT8 ConvRot in **Generate Song**.
  **Generation Info** reports the FTW version in `model_title` and the text
  report when available. Keep v1 and v2 in separate checkpoint folders.
  [Issue #21](https://github.com/pytraveler/YuE2-ComfyUI/issues/21)

## 0.20.0 - 2026-12-15

### Added

- **YuE2 Transcribe** now offers SheetSage2 Refined and Refined + HeadBeats.
  Try HeadBeats for changing time signatures. Existing workflows use SheetSage2.
  Refined downloads about 2.76 GiB on first use. Update the requirements for
  HeadBeats (Numba). The weights are CC BY-NC 4.0.
- **Model list** in Write Song and Transcribe now has **Use it**, favorites,
  search, availability filters, model folders, optional nested search and
  **Rescan folders**. A split GGUF needs all its parts on disk.

## 0.19.2 - 2026-12-12

### Fixed

- **Long style descriptions in `YuE2 Edit Track`.** `Style...` accepts up to
  4,000 characters, up from 1,000. You can keep the original tags when
  re-singing the whole track with `Same notes` and `An octave down`. The
  editor checks the length before adding the edit to the list.

### Compatibility

- Restart ComfyUI and refresh the browser after updating. A workflow with
  more than 1,000 characters in a `Style...` edit requires 0.19.2 or later.

## 0.19.1 - 2026-12-10

### Added

- **YuE2-VAE-RS x3 v3.1 and v3.2** from Ruach Studio and Viktor Zhuromskyy.
  Choose `rs_x3_v3.1` or `rs_x3_v3.2` in the `vae` field of `YuE2 Options`.
  In Ruach Studio's tests, v3.1 reduced high-frequency artifacts with nearly
  the same reconstruction fidelity as v1. v3.2 reduced them further at the
  cost of fidelity. [#19](https://github.com/pytraveler/YuE2-ComfyUI/issues/19)
- Each decoder needs its own 803 MB FP32 file. If downloads are enabled, the
  pack fetches the selected file and checks its SHA-256. With
  `YuE2 Decode Latents`, you can hear the same performance through either decoder.
  [Decoder files](https://huggingface.co/goldhub/YuE2-RS-Finetunes/tree/main/VAE-RS)

### Compatibility

- `standard` is the default. Restart ComfyUI and refresh the browser after
  updating. Workflows that select either new decoder require 0.19.1 or later.

## 0.19.0 - 2026-12-09

### Added

- **Audio edits in `YuE2 Edit Track`.** Select a span on the waveform and
  open `Audio...` to adjust gain, mute, fade in or out, or normalize the
  peak to -1 dBFS. `Render` applies these edits to the recording on the CPU.
- Turn off `Snap to grid` to select by time.
- `Loop selected` repeats the selection and continues playing when you
  switch takes or choose `As it was`.
- `Export selected` downloads the selected part of the current preview
  as a 16-bit PCM WAV. If the first selected bar starts before the recording,
  the export and audio edits start at its first sample.

### Compatibility

- Restart ComfyUI and refresh the browser after updating.
- Workflows with the new audio edits require 0.19.0 or later. Versions of
  songs with these edits use more disk space in `Saved songs`, which stores
  the edited samples alongside the latents.

## 0.18.0 - 2026-12-03

### Added

- **YuE2-RS-FTW-4.6B BF16 support.** Put Ruach Studio's
  `yue2_rs_ftw_4.6b_bf16.safetensors` in `models/checkpoints` and select it
  under `checkpoint` in `YuE2 Options`. The loader reads the layer count
  from the checkpoint and loads all 38 layers in both stages.
  [Model files](https://huggingface.co/goldhub/YuE2-RS-FTW-4.6B/tree/main/comfyui)

### Compatibility

- Disable LoRA for FTW. The original 3B layers have different indices in
  this model, and the pack refuses to apply its 3B adapters at those indices.
- On an RTX 5090, FTW generated 24 seconds of stereo audio with the bundled
  `standard` VAE, with `low_vram` both on and off. A reference YuE2-3B run
  produced identical audio and score before and after the change.

## 0.17.0 - 2026-11-13

### Added

- **A separate LoRA for a Style edit.** In `YuE2 Edit Track`, select bars,
  open `Style...` and use `Choose for this edit` to pick adapters with their
  own AR/NAR strengths. `As in the original song` inherits the song's
  adapters; `Without LoRA` disables them for this edit. Each edit's choice
  is saved in the workflow and the saved song.
- Put any required trigger words into the style yourself. The effect depends
  on the adapter and the melody mode: `Same notes` keeps the original tune,
  while `New melody` lets the model write another tune for whole sections.

### Fixed

- Replacing or removing an RS x3 VAE file now invalidates ComfyUI's cached
  result, including with `checkpoint=auto`. An incompatible replacement is
  checked on the next run instead of returning the old audio
  ([#16](https://github.com/pytraveler/YuE2-ComfyUI/issues/16)).
- The `+ Add LoRA` label stays centred in the Style panel.

### Compatibility

- LoRA overrides use the existing `edits` field; node widgets and sockets
  keep their positions. Edits without an override, including ordinary
  `Retake`, use the original song's adapters.
- Restart ComfyUI and refresh the browser after updating.

## 0.16.0 - 2026-11-12

### Added

- **YuE2-VAE-RS x3 v1 and v2**, from Ruach Studio and Viktor Zhuromskyy
  ([#16](https://github.com/pytraveler/YuE2-ComfyUI/issues/16)). Select
  `rs_x3_v1` or `rs_x3_v2` in the existing `vae` field of `YuE2 Options`,
  independently of `checkpoint`. `YuE2 Decode Latents` lets you compare
  decoders on one performance without singing it again.
- Each optional decoder is an 803 MB FP32 file. Local copies are found in
  configured model folders; missing files are downloaded only when allowed,
  from a pinned revision and checked against the published SHA-256.

### Fixed

- After switching VAE in `YuE2 Decode Latents`, a saved song now remembers
  the decoder actually used for later edits. It keeps the original singing
  settings and backbone.

### Compatibility

- `standard` remains the default. Existing widget positions and output
  connections are preserved. RS x3 uses a separate adapter with a 60-frame
  decode context, FP32 and TF32 off; `low_vram` reduces the tile size.
- On an RTX 5090 with ComfyUI 0.45.2, 24 GPU regression cases and three
  complete generations through `standard`, `legacy` and `low_vram` matched
  the previous version bit for bit. Both RS decoders passed the publisher's
  reference checks, including tile seams.

## 0.15.0 - 2026-11-01

### Added

- **Choose the YuE2 checkpoint.** The last widget in `YuE2 Options`,
  `checkpoint`, lists local YuE2 weights, including
  [RS-FW fine-tunes](https://huggingface.co/goldhub/YuE2-RS-Finetunes).
  It recognises ComfyUI BF16/INT8 ConvRot and original m-a-p files. An explicit
  file takes priority over `quantization`; `auto` keeps the previous search
  and download behaviour. INT8 repacks are restored to BF16 by this loader.
- **Save a generation's parameters.** `Generate Song`, `Render Plan` and
  `Decode Latents` have a `generation_info` output: JSON with the lyrics,
  used seed, style, loaded checkpoint name, acoustic steps, settings and score.
  The new `YuE2 Generation Info` node under `YuE2/Advanced` reads it into
  separate fields and a readable `text` output for saving.
- **A metronome in the score editor.** A switch beside the playback controls
  enables clicks at the current tempo and meter, with an accent on each bar's
  first beat and a separate volume slider. Turn off the parts to hear only
  clicks. Stop and closing the window stop the metronome too; it never enters
  the generated song.

### Changed

- Plans and saved songs remember their resolved checkpoint files. Render
  options at `auto` preserve the plan's model, and edits use the song's own
  model. Missing or changed files stop the run instead of selecting other weights.
- New sockets and the checkpoint widget are appended after existing ones,
  preserving the connections and widget values in older workflows.

### Fixed

- Decoding existing latents keeps the original singing settings in the saved
  song and exported parameters, even when the decode node has different options.

## 0.14.2 - 2026-10-25

### Security

The Comfy Registry's review flags the versions since 0.8.0 for reading files
through ComfyUI's API, and the earlier ones for telling too much about the
machine. ComfyUI's routes and the workflows sent to it carry no login, so
anyone who can reach a server started with `--listen` can use them. This
release closes what the review points at.

- **A LoRA is read only from ComfyUI's `loras` folders.** `YuE2 LoRA` hands
  its rows on as plain data, path included, and a workflow sent to the API
  could hand in rows of its own -- through the `lora` input, `YuE2 Options`
  or a plan -- and have any file on the machine opened as an adapter. The
  nodes that sing now read only the files the LoRA list itself finds in those
  folders. Anything else stops the run before anything loads, with the
  message a file moved since it was chosen gets, and is never looked at.
- **What changes what the pack keeps answers this machine only.** Editing the
  model list, `Check it`, the two `Open` buttons, deleting a song, a note on
  one and the sounds switch answer a browser on the machine ComfyUI runs on,
  opened as `127.0.0.1` or `localhost`. Anywhere else they are refused, and
  the windows turn those buttons off and say why; the lists, opening a song,
  the editors and the players work as before, and so does every node. On a
  remote server an SSH tunnel counts as that machine:
  `ssh -L 8188:127.0.0.1:8188 <server>`, then `http://127.0.0.1:8188`.
  `YUE2_ALLOW_REMOTE_EDITS=1` opens them to the network on a server whose
  users are trusted -- the rule ComfyUI-Manager keeps for its own risky
  features.
- **No route hands out a whole path or an exception's own words.** A browser
  on another machine sees the model list's paths from ComfyUI's folder down,
  or a file's name alone. A failure nobody expected goes to the console, and
  the window says to look there. `YuE2 Load MIDI` does the same with a file
  that cannot be read: its path stays in the console.
- **A MIDI name that is a path is refused before the disk is asked.** `YuE2
  Load MIDI` already read only its input folder, but a name such as
  `\\host\share\x.mid` was refused only after Windows had resolved it, and
  resolving it already reaches out to that host.
- The package sent to the Comfy Registry leaves out `tests/`, `tools/` and
  `.github/` (`.comfyignore`). The release archive on GitHub keeps its tests.

## 0.14.1 - 2026-10-22

### Fixed

- **`YuE2 Edit Track` sang a long list of edits again on every Render**
  ([#13](https://github.com/pytraveler/YuE2-ComfyUI/issues/13)). The node
  keeps the takes it has sung in memory, up to 1 GB, and every take is the
  whole song: about 90 MB for four minutes. A run goes through its list from
  the first edit, and once a list's takes passed that gigabyte the node
  dropped the first edit to make room for the last; the next run sang the
  first again and dropped the second for it, and so on down the list, so
  every Render sang every edit and looked like a render of the whole song.
  On a four-minute song that began around the sixth edit with two takes
  each, and at the third or fourth with four. An edit on the list is now
  never dropped to make room. The takes of edits that are no longer on the
  list go first, then every edit but the last keeps only the take that was
  kept, and past that the list stays in memory over the gigabyte. On a song
  of 3:51 with four takes an edit, on an RTX 5090: three edits took 142
  seconds, a fourth 58, and Render again on all four took 3 seconds and sang
  nothing. An undo that makes a trimmed edit the last again shows its other
  takes as `Sing it`. See [The track window](README.md#the-track-window).

## 0.14.0 - 2026-10-22

### Added

- **Part of a song in another style.** `Style...` in the track window of
  `YuE2 Edit Track` sings the selected bars in another style -- other
  instruments, another singer, another manner of singing -- with the same
  words, and leaves the rest of the song as it was to the sample. A panel in
  the words column holds the style, filled in with the song's own to be
  changed, and three choices:
  - `Same notes`, the song's tune, on any bars; or `New melody`, a tune the
    model writes for the new style over whole sections -- a rapper's
    recitative, say;
  - the voice where it is, `An octave down` or `An octave up`, since a voice
    sits where the notes are whatever the style says: for a man in a woman's
    song, an octave down;
  - when the selected section's name comes again, a tick that sings the other
    choruses too, from the same take, so one singer sings them all.

  Every take sings the song again in the new style as far as the selection
  and lays its bars in, the bar before each seam sung again as a move does,
  so a take costs about as long as singing the song that far: two takes of
  both choruses of a ballad, rapped to a new melody, took 199 seconds on an
  RTX 5090. With Qwen3-ASR already on the machine the take that sings the most
  of the words is kept. A new melody finds the words of its sections by their
  names, so where the model sang its sections in another order than the
  lyrics give them, the sections from there on are refused, with the bar
  named. The list writes the edit as `{"op": "restyle", "style": ...,
  "melody": "same" or "new", "octave": -1, 0 or 1, "also": [...]}`, and
  `Saved songs...` marks a song made by it as `style`. See
  [What an edit can do](README.md#what-an-edit-can-do).
- **Measured before it was built,** on the second verse of three songs,
  English and Russian, and both choruses of a Russian ballad. A retake told
  the new style in its prompt kept the old one: an audio tagger put it 0.24
  of the way from the song to a song sung in the new style, where a plain
  retake is 0.14, and a stronger text guide made it a lottery. The song sung
  again in the new style and laid in reached 0.77, which is as close as two
  songs sung in that style come to each other. Its words were sung 87 to 91
  times in 100, against 90 for a retake, and the beat after the seams was 0
  to 26 ms off. "Male vocal" in the style left a woman's song in her register
  in 6 songs of 6, and the notes moved an octave toward the new voice moved
  the voice in all 6; to the ear, the singer changed and no seam was heard.

### Changed

- The tooltip of `edits` on `YuE2 Edit Track` describes `restyle`, and
  `break`, which it had left out.

## 0.13.3 - 2026-10-18

### Fixed

- **Switching `audio` off on `YuE2 Edit Track` opened another song.** The
  square beside `audio` switches the input off, and the node then edits the
  song named in its hidden `song_key` field. Only `Saved songs...` wrote that
  field, so a user who edited a song from `Load Audio`, unticked the square
  and pressed Render was handed whatever song had been picked there before,
  with their edits laid on it: in their log a song of 186 seconds was edited,
  and the next run opened one of 282. Every run on a song joined to `audio`
  now writes that song into the field, so with the square unticked the node
  goes on with the song it was editing; a song opened with `Saved songs...`
  since then still comes first. See [YuE2 Edit Track](README.md#yue2-edit-track).
- **A list of edits made on one song is no longer laid on another.** The edits
  are bars, seconds and lines of the song they were made on, and on another
  song they cut and sang whatever stood in those places, without a word. The
  track window now writes the list together with the song it was made on, and
  the node refuses it on any other song. The refusal names both songs by
  length, the time each was made and the start of its style, and says to
  press `Reset track` or to join the first song again. A list written by
  0.13.2 or earlier names no song and is read as before.

### Changed

- **`Saved songs...` opens a song while one is joined to `audio`.** Its button
  was greyed out then, and the window explained that the square on the node
  had to be unticked first. The button now reads `Switch 'audio' off and open`
  and does both; ticking the square again goes back to the joined song.
  Choosing the song the node is already on only unticks the square and keeps
  its edits. See [Saved songs](README.md#saved-songs).
- **`Break...` names both sections, and a selected section gets the break
  after it.** The list named only the section the break went before, and a
  section selected on the strip got the break in front of it, where a user
  who selects a chorus means after it; the break seemed to land at random. A
  selection now gets the break at its end, or at the section line nearest its
  end; with nothing selected it still goes before the first chorus. Each entry
  of the list names the section before the break and the one after it, with
  the time, and the line under the list says it in words: `Plays 4 bars after
  the chorus, before the verse`. See
  [What an edit can do](README.md#what-an-edit-can-do).

## 0.13.2 - 2026-10-14

### Added

- **Taller rows in the score editor.** The roll's `-` and `+` zoomed in time
  only, and on a large screen the note names and the words under the notes
  stayed small. A second pair beside them, marked with an up-down arrow,
  makes the rows taller or lower, from 8 to 48 pixels in eleven steps, and
  Alt+wheel does the same with the note under the pointer kept in place. The
  note names, the words and the names on the keyboard grow with the rows;
  rows lower than the old ones leave the note names to the keyboard. The
  browser remembers the height for every score window. At the old height the
  roll is drawn exactly as before. See
  [The score editor](README.md#the-score-editor).

### Changed

- **The grid list on the roll's toolbar keeps its width.** On a score written
  in sixteenth notes it offers `Thirty-second notes (rewrites the score)`, and
  the closed list grew to that length, about 100 pixels more than the grids
  themselves need. It is now as wide as its longest grid and opens in full,
  so the toolbar with the new buttons takes no more room than it did.

## 0.13.1 - 2026-10-12

### Fixed

- **`YuE2 Edit Track` lost its place in a long song.** To light the words in
  the track window, and to find the stretch a change of words is sung over,
  the node asks Qwen3-ForcedAligner when each word is sung. It gave the
  aligner the whole song as mixed in one pass, and in a song of more than
  about two minutes the aligner lost lines and spread their words evenly over
  the gap. In a song of 312 seconds a line of the second verse stood 15
  seconds early, on an interlude -- a change of its words was sung there and
  the line itself left as it was -- and the four lines of the outro stood on
  one instant. The song is now heard a section at a time: each section of the
  lyrics on the seconds its section of the score is sung in, on the separated
  voice. A section whose answer comes back out of order is heard again with
  the section before it: the model sometimes sings a verse's first line on a
  phrase left over at the end of the chorus. Measured on 28 songs of 38 to
  312 seconds. Of 323 lines with a note for every syllable, 304 now start
  within half a second of their phrase in the score, where 219 did. With no
  score in it, Qwen3-ASR hearing each line where its times put it, 1915 of
  the songs' 2300 words are heard, where 1731 were. Through the node, that
  line of the second verse was rewritten where it is sung, and both takes
  came back with all five new words. A song of under two minutes was right
  before and is right now; a song with no score, or with lyrics that cannot
  be paired with the sections of its score, is heard in one pass as before.
  [More](README.md#what-it-runs)
- **Word times kept beside a song are measured again** the first time it is
  opened, when they were kept by 0.13.0 or earlier and the song can be heard
  by sections: 12 seconds for the song of 312, once. Opening a song for the
  first time costs what it did, since the voice the bars are placed by is the
  one its words are timed on. After an edit only the sections it reached are
  heard, 2 to 3 seconds a take.

## 0.13.0 - 2026-10-12

### Added

- **Words under the notes.** A score has notes and no words: which syllable
  lands on which note the model decides as it sings, and the score editor
  could not show it. A `words` box on the roll's toolbar, on at first and
  remembered in the browser, draws the lyrics under the voice's notes in
  order, a syllable a note -- the sections of the lyrics on the sections of
  the score, a section's lines cut where the tune rests. A syllable stands on
  the row under its note, or a row lower while the one before it is still
  running; the first syllable of a line is bold, and a word that goes on to
  another note ends in a hyphen. A line with more or fewer syllables than
  notes is drawn in amber, its left-over syllables together under its last
  note and a dash under each note left without one, and the facts above the
  roll count the lines: `words fit`, or `23 of 33 lines fit` with the others
  named in the tooltip. The words are laid again after every edit of the
  notes, after a run and when the lyrics on the node change, so a line can be
  fitted to its phrase, or a phrase to its line, before anything is sung.
  They are drawn in the windows of `YuE2 Generate Song`, `YuE2 Render Plan`
  and `YuE2 Transcribe` and in `Notes...` of `YuE2 Edit Track`. Lyrics that
  arrive through a wire are shown after one run. A score that names no
  section, as `YuE2 Load MIDI` hands one on, is left without words: its
  lyrics are laid along the tune only when it is sung. Nothing sung changes:
  the words are a picture of the score and the lyrics, and every seed sings
  as before. See [The score editor](README.md#the-score-editor).
- **Measured before it was built,** on 28 songs, English and Russian, with
  Qwen3-ForcedAligner hearing the separated voice a section at a time and a
  word counted only when a second hearing put it on the same note. YuE2 writes
  a note for every syllable: under its own words 154 lines of 184 had exactly
  as many notes as syllables. On such lines the word was sung on the note it
  is drawn under 92 times in 100 in the songs sung for the measurement, 84 in
  songs the pack had kept and 91 under other words of the same length, and
  within one note 99 in all three. On lines with syllables left over it was
  65, and on lines with notes left over 57: there the model sings its own
  way, which is why those lines are marked and not guessed at. Words drawn
  from what was heard would not be better -- two hearings of one song agreed
  on the note for 71 to 78 words in 100.
- **Syllables cut for the drawing** (`yue2_comfy/syllables.py`): a word is
  split into the pieces of its own letters that are sung -- Russian by its
  vowels, English by rules for the silent e, `-ed` and `-es`, contractions
  and the words songs shorten. 448 English song words counted by hand all
  come out right. The count that lays lyrics along a MIDI tune is another one
  and was left as it is.

## 0.12.1 - 2026-10-09

### Added

- **Text on the node.** A user who rewrites lyrics dozens of times asked to
  type them on the node, as on any other. A `Text on node` switch beside
  `Edit song...` and `Edit lyrics...` shows text boxes instead of the summary:
  ComfyUI's own `style` and `lyrics` boxes on `YuE2 Generate Song`,
  `YuE2 Plan` and `YuE2 Plan Batch`, the lyrics growing with the node; on
  `YuE2 Transcribe` and `YuE2 Load MIDI` a lyrics box that keeps what is
  typed as Apply does, for the recording or file it was typed on, under a
  line saying whether the node sends on its own lyrics or the edit. A box
  whose input is wired stays hidden. The switch is off at first and kept in
  the node's properties, not in a widget, so saved workflows do not change
  and the widget values keep their places. Delete, Backspace and Ctrl+Z in a
  box stay with the box.
- **Windows that size and fill the tab.** The song editor, the score editor
  and the track window are dragged larger or smaller from any edge or
  corner, and a square button at the top right fills the browser tab. The
  size is remembered for each kind of window, and no window shrinks below
  what its content needs.
- **The song editor opens as it was left.** `Edit as text` is remembered, so
  lyrics edited again and again are one click away, and the text box takes
  the window's whole height instead of sixteen lines. The style folds into
  one line to give the lyrics more.
- **The track window gives its height to the wave** once it has a height of
  its own, and the words column beside it has a splitter that remembers its
  width.

### Fixed

- **A token count that arrived after `Edit as text` was pressed** drew the
  text box anew under the person typing: the caret jumped to the start, and
  what was typed next landed there. The answer now repaints the count alone.
- **The piano roll ran over the status line in a short browser window.** The
  roll had a floor of its own while the part of the window holding it could
  shrink to nothing, so the roll and its scroll bar covered "No changes...".
  The floor now sits on the part that holds the roll.

## 0.12.0 - 2026-10-07

### Added

- **The language a song is sung in, on `YuE2 Transcribe`** (`language`,
  `auto` at first): a name or a code, and several with commas. Left to tell
  the language itself, Qwen3-ASR wrote a Russian duet the pack sang down as an
  English translation ("Look out the window, there's a rich light..."); told
  the language, it cannot. A song in several languages is told the first one
  the speech model knows that is not English: told English, it translated the
  rest, while told Russian it left the English lines English, on three songs
  the pack sang in both. A name that is no language is refused before the run;
  one the speech model does not know, such as Ukrainian, is left for it to
  tell, with a notice; and the node says when the language the speech model
  names and the letters of its words disagree. The caption ends on the
  language the words were heard in.
- **A second hearing** (`second_hearing`, off at first): Whisper large-v3
  turbo hears the words again, and the language model in `model` writes the
  lyrics from both hearings, taking each word from whichever makes sense.
  Measured on the node with Qwen3.6-27B Q5, the share of words wrong went from
  0.152 to 0.094 on four real Russian songs and from 0.478 to 0.040 on three
  Russian songs the pack sang -- one of them the speech model had written down
  in English -- while English songs stayed about where they were, 0.091 and
  0.086, and songs in two languages did not change. The answer is checked
  before it is used and set aside, with the reason, when it runs much longer
  or shorter than the hearings or brings in words neither has; the caption
  says how many words came from Whisper. With `language` at `auto`, Whisper
  also names the language from the whole song, and Qwen3-ASR hears the song
  again when its words are not in it. It costs a 1.62 GB download (MIT) once
  and 10 to 17 seconds a run on an RTX 5090, and the language model is loaded
  once for both the choice and the layout. See
  [YuE2 Transcribe](README.md#yue2-transcribe).
- **Whisper, the pack's own implementation** (`yue2_comfy/whisper/`), in plain
  torch, its decoding step replayed from a CUDA graph and checked against the
  plain step as Qwen3-ASR's is. Checked against transformers 5.8: every thirty
  seconds both decoded greedily from the same point gave the same tokens, 78
  of 78, and fourteen songs took 8.9 s against 41.8. Unload Models releases
  it, and with `low_vram` it takes turns with the speech model on the card.

### Changed

- **Template 8, *Cover a song*, hears the words twice:** `second_hearing` is
  on, and its note says what that costs and where to turn it off.

### Fixed

- **The last stage on RTX 20 and GTX 16 cards** runs in FP16 now. In BF16,
  which neither of torch's streaming attention kernels takes below Ampere,
  its attention fell to one that builds the whole matrix: 15 minutes of a
  99-second song on an RTX 2060 SUPER in one user's log, and a longer song
  that never finished. In FP16 the streaming kernel takes it, and the card's
  tensor cores do the multiplies. Measured on an RTX 5090 with the stage
  forced down the same path, on five songs of 38 to 312 seconds, each against
  the same stage in FP32: FP16 lay 40 to 45 dB from it, and the BF16 every
  newer card sings 15 to 33 dB, so the older card now renders the more exact
  of the two. `low_vram` works there too. Newer cards sing every seed as
  before, to the bit. The speed on an RTX 20 card is not measured: there is
  none here.
- **A song cancelled as it started could bring ComfyUI down on the next
  run.** Cancelled while its step was being recorded as a CUDA graph, about
  a second into *Composing*, the next run stopped with "address returned by
  cudaMallocAsync already exists in ptr_info", and ComfyUI died after it.
  Under the cudaMallocAsync allocator, ComfyUI's default with CUDA 13, a
  graph let go of before it has ever run gives its memory back while torch
  still counts it as taken. Every graph the pack records -- YuE2's, Qwen3-ASR's
  and Whisper's -- now runs once as soon as it is recorded. A stand that
  cancelled at that moment failed the same way every time and now runs clean;
  songs and recognised words come out the same to the bit.

## 0.11.0 - 2026-09-29

### Added

- **Chords as notes in the piano roll.** A `Chords` part joins
  `Voice | Instrument | Both`: every chord symbol stands on the roll as the
  notes it is made of, held until the next chord, laid out as
  `Save as MIDI...` writes it. A click on an empty place starts a chord of the
  kind the key gives that row; dragging the root moves the chord whole --
  up or down to another root, sideways to another moment -- and dragging its
  right end moves the next one. Dragging any other note, or Ctrl+click on a
  row, changes the chord note by note, and the chord is renamed from its
  notes by the rule `YuE2 Load MIDI` reads a Chords track with, checked equal
  on 5,340 sets of notes in 30 keys; a set of notes the score has no name for
  is refused. **repeats too** makes each edit in the other sections of the same
  name that still have this section's chords as well. It was measured before it
  was built: with eight bars of chords changed in three songs at two seeds,
  SheetSage2 heard the new chord on 171 and 161 of the 192 changed beats and
  the old one on 8 and 16, and the voice kept its melody. See
  [The score editor](README.md#the-score-editor).
- **The key as a list.** Beside the tempo in the score window, the twelve keys
  of the song's mode, each with the semitones it lies away. Picking one moves
  the whole score there -- both parts, every chord and the key -- as
  `transpose` does, and Ctrl+Z moves it back. Typing another `K:` into the ABC
  text never did this: the letters are read again in the new key, so an
  F-sharp in F-sharp minor became an F in A minor.
- **A strings sound for the chords,** now what they play in the window unless
  you picked another: three detuned voices, a slow attack and a vibrato that
  comes in late, held the way a string section holds a chord. Like every sound
  in the window it is for your ear only; YuE2 never hears it.
- **Copy, Cut, Paste and Duplicate in the piano roll** (issue #9): buttons after
  Undo and Redo, and Ctrl+C, Ctrl+X, Ctrl+V, and Ctrl+D or Ctrl+B. Paste puts
  the copy into the bar the playhead is in, at the same places in the bar, and
  replaces the notes under it; Duplicate puts it right after the selection, and
  again after that, which is the quick way to make a tune longer. A paste past
  the end of the song adds the bars it needs. What is copied follows the part --
  one part's notes, both parts with their chords, or the chords as blocks --
  and the copy is kept for every score window on the page.
- **Keep for new words** (issue #10), beside Apply: an edit kept so is sung
  when the lyrics or the style change, instead of a new score being written
  for the new words, and the node says in yellow that the words changed.
  Ticked with nothing edited, it keeps the model's own tune while only the
  words are rewritten. Measured on three songs at two seeds, by the lyrics
  Qwen3-ASR heard in order: words changed within their lines, 0.95, as over a
  new score written for them; every line new, 0.92 against 0.95; a line added
  to each verse, 0.85 against 0.96, because the song keeps the edit's length
  and the chorus after it loses its last line.
- **Template 12, *An instrumental*: music with no voice in it.** YuE2 sings
  whatever the style says, and "instrumental" or "no vocals" there does not
  stop it. The template puts Mothersuperior's instrumental adapter in front of
  the song node, set up as the adapter's card says: AR at 1, `cot` at `full`,
  the lyrics `[instrumental]`. Set up that way it gave 17 songs of 17 with no
  voice, 100 to 180 seconds long; `cot` at `melody`, words in the lyrics or an
  AR strength of 0.5 brought the voice back. The adapter is not downloaded by
  the pack: its note says where to get it. See
  [Music with no voice](README.md#yue2-lora).

### Changed

- **`YuE2 Load MIDI` reads a track named Chords chord by chord.** With `mode`
  at `full` the chords were guessed half a bar at a time from every track, the
  Chords track of a `Save as MIDI...` file among them, so chords set right by
  ear in a DAW came back as a guess. Such a track is now read where each chord
  begins and named exactly from its notes, and it is neither sung nor played
  as the instrument line. On twelve scores saved and read back, the chords agreed
  beat for beat, 6,314 of 6,314, where the guess agreed on 92.8 percent.
  Files without a Chords track are read as before. See
  [YuE2 Load MIDI](README.md#yue2-load-midi).
- **An edit typed in the ABC tab stays tied to its words.** Any change typed
  there took the mark of the words off, so such an edit was sung with any
  words while one made on the roll was not.
- **A LoRA row that names a bare file finds it in any folder.** A row named
  its file by the path under a `loras` folder, so a template naming a file
  could not know where each person keeps it. A name with no folder in it is
  now also the file of that name in any folder, as long as only one file has
  it; two such files are refused with both paths.

### Fixed

- **Keys pressed in the pack's windows no longer reach the graph behind them.**
  Ctrl+C, Ctrl+X and Ctrl+V in the score window copied, cut and pasted the
  graph's selected nodes under it, and Ctrl+Z in any of the pack's windows
  undid the last change to the graph as well as the edit. The windows now tell
  ComfyUI they are modal, and the score window keeps the clipboard keys to
  itself; checked against the ComfyUI frontend itself, where Ctrl+Z inside the
  window had taken a node off the graph.
- **Ctrl+Z, Ctrl+Y and Ctrl+A work with a Cyrillic keyboard layout.** The
  browser reports those keys by the letter of the layout, and the score window
  knew them only by the Latin one.
- **Chord names no longer run into each other on the chord lane.** Two chords
  close together were written over each other, and a click could pick the one
  behind; a name now stops where the next chord begins.

## 0.10.0 - 2026-09-26

### Added

- **A list of language models to write with, and a window to keep it.**
  `YuE2 Write Song` and `YuE2 Transcribe` offered only the GGUFs already on the
  machine -- on most machines the one 4B the pack downloads for itself, which a
  video review of the pack took for all it could use. The `model` list now
  also offers eight models from the pack's own list, from Qwen3.5-9B to
  Gemma 4 26B-A4B and Qwen3.8-27B, each marked `on disk` or with its download
  size, and with the card it needs; one that is not here downloads on the first
  run that picks it. **Model list...** on both nodes opens the list: add a model
  from Hugging Face or a file on this machine, edit, delete, bring back the
  pack's entries, and **Check it** before saving -- a file on this machine is
  read, a file on Hugging Face is looked up and its size filled in, and a
  repository alone lists its models to pick from. The list is kept in
  `ComfyUI/user/yue2_comfy/writers.json` and outlives updates; an update adds
  the pack's new entries without bringing back ones you deleted. A workflow
  saved with any label an entry has had keeps running, and an open graph
  follows every edit. See [The model list](README.md#the-model-list).

### Changed

- **A GGUF copied into a model folder appears without restarting ComfyUI.**
  The folders were read once per process; they are read again whenever the
  list is more than two seconds old, which costs about 4 ms.
- **What cannot write is no longer offered as a writer:** embedding models and
  the draft heads some repositories ship to speed a model up, told apart by
  their headers rather than their names.
- **A model that is gone is refused when the workflow is queued,** with the
  reason, instead of ComfyUI's "Value not in list".

### Fixed

- **Models split into parts are offered even when their first part holds no
  tensors.** Three such models sat in one real model folder and had never
  appeared: the check for a cut-off download took the header-only first part
  for one. A split model is listed once, with the size of all its parts, and
  one picked from the list downloads every part.

## 0.9.4 - 2026-09-26

### Fixed

- **Songs sing again on torch 2.13 and newer.** The guard 0.9.2 put on every
  graph recording answered only the two arguments torch 2.11 and 2.12 pass
  when a recording starts. torch 2.13 added a third, `check_input_liveness`,
  and on it `YuE2 Generate Song` and `YuE2 Edit Track` stopped at their first
  recording with "TypeError: ... capture_begin() got an unexpected keyword
  argument 'check_input_liveness'" (issue #8). The guard now passes on
  whatever torch gives it and still sets the recording mode itself. Checked
  on an RTX 5090 with torch 2.14: the 0.9.3 code failed with the reported
  error, the new one sang a song with `sdpa` and with `fast` and Qwen3-ASR
  heard its words; the tests pass on torch 2.11 and 2.14 alike.

## 0.9.3 - 2026-09-26

### Fixed

- **`YuE2 Transcribe` names keys and chords from the key they sound in.**
  SheetSage2's vocabulary has only sharps, so a song in B-flat minor was
  written as `K:A#m` -- seven sharps for five flats -- with `"A#m"`, `"D#m"`
  and `"F#"` over it, names YuE2 does not use in its own scores, which have
  `Bbmaj7` and `Ebmaj7` in B-flat. A key now takes the name with fewer
  accidentals, and a chord the root that keeps its tones closest to the key
  around it, as m-a-p's own SheetSage2 has named them since 2026-09-21, with
  their fix of 2026-09-24: `K:Bbm` with `"Bbm"`, `"Ebm"` and `"Gb"`. Only the
  names change; every note, bar, chord and key sounds as before, checked
  against ComfyUI master's scores for the pack's own songs.

  The names matter to the singing. Notes are written against the key's
  signature, so under `K:A#m` every F is a bare E, meaning E-sharp, and every
  C a bare B, meaning B-sharp -- and YuE2 sings those letters without the
  sharp. Measured on one song in B-flat minor, four seeds a score: from the
  old score not one of its 71 F and C notes was sung on pitch, 94 percent
  came a semitone low; from the new one 94 percent were on pitch. The tune of
  that part went from 61 to 94 percent, and the cover's resemblance to the
  recording from 0.42 to 0.51, while the words (141 and 144 of 160) and the
  chords stayed where they were. F-sharp major and D-sharp minor keep an
  E-sharp in their signature under this rule, as in m-a-p's, and were not
  measured. A score edited on the node before 0.9.3 keeps its old names:
  `Reset score` and run again to have the recording written anew.
- **`transpose` moves a song that changes key.** The whole score used to move
  by the letter names its first key needed, which cannot serve keys on both
  sides of the circle: a song going from B-flat minor up to B minor, moved up
  a semitone, would have put its second half in B-sharp minor, which no score
  can be written in. Every key now moves by its own letter names. On that
  song, named the new way, the old code refused 12 of the 24 moves and the
  new one none; with the old sharp names it had refused 4, and turned `A#`
  into `B#` a tone up.

## 0.9.2 - 2026-09-25

### Fixed

- **ComfyUI no longer restarts when another pack asks about the card during
  a song.** The pack records its token loops as CUDA graphs, and by torch's
  default some CUDA calls from any other thread spoil a graph while it is
  being recorded. Under ComfyUI's cudaMallocAsync allocator
  `torch.cuda.memory_stats` is one of them, and ComfyUI-MemoryVisualization
  makes it from the server thread whenever its page polls the card. A poll
  that landed in a recording ended the process with "Fatal Python error:
  Aborted" -- about one song in five for the user who reported it -- while
  core's YuE2 nodes, which record no graphs, never did. Every recording -- the
  score, the performance, each Edit Track edit and Qwen3-ASR's step -- now
  guards only its own thread. On an RTX 5090, with another thread asking
  every 2 ms, the old code died at its first recording; the new one sang three
  songs and heard them, the same bytes and the same words as with nobody
  asking.

## 0.9.1 - 2026-09-25

### Fixed

- **`fast` on RTX 20 and GTX 16 cards.** torch's efficient kernel has no
  BF16 build below Ampere, so `fast` would stop at the song's first step with
  "cutlassF: no kernel found to launch!". The node now stops before singing
  and says to choose `sdpa`, and the note about `flash` on such a card no
  longer points to `fast`. Read from torch's source after a 20-series user's
  log; there is no such card here to run it on.
- **The GPU requirement says what an older card does.** It said "BF16
  support", and a 20-series card answers yes to that by emulation. The row
  now says RTX 30 or newer, and that older cards sing with a much slower last
  stage.

## 0.9.0 - 2026-09-24

### Added

- **`YuE2 Edit Track`: change part of a finished song and keep the rest of
  it.** A new node that goes between the song node and `Save Audio`. Its
  `Edit track...` button opens the song as a track -- the waveform, the bars
  and sections of its score, and its words beside them -- where a stretch is
  sung again, cut out, given new words or new notes, or moved, and where the
  song can go on past its end or take an instrumental break. The node hands
  back the whole song, and everything outside the edit is the old recording
  to the sample. Edits stack, each made on the song the one before it left,
  and `Undo last edit` takes one off without singing anything. Upstream YuE2
  has no local editing, and neither ComfyUI core nor any other YuE2 pack has
  it either.

  It edits songs this install has sung, and finds them by their sound: since
  0.8.0 the pack has kept every song's score, tokens and latents beside it, a
  change that went unmentioned then. A FLAC or WAV from `Save Audio`, loaded
  back with `Load Audio`, is found; an MP3 changes nearly every sample, and
  the node says that this is why the song cannot be found. A recording the
  pack never sang cannot be edited yet.

  Measured through the node on an RTX 5090, on a four-minute song: a retake
  of a few bars in about 10 seconds, a cut in 7, a move in 19, a new ending in
  11 -- against about a hundred seconds to sing it again. An edit peaks no
  higher on the card than singing the song did, in every `offload` mode.
- **Seven kinds of edit**, each a button or a gesture in the window:
  - **Retake** sings the selected bars again, as many takes as `takes` asks
    for -- two by default, up to four -- each from its own seed. The model
    sings on from the bar before, and the join is put where the old song's
    next three seconds are likeliest, within two seconds either way; it lands
    on the bar line by itself. 9 retakes of 9 came back clean over three songs
    and three seeds. When Qwen3-ASR is already on the machine, the take that
    sings the most of the words there is kept, and otherwise the one whose
    join the model likes best; on a rap verse the words kept a take that sang
    41 words of 42 where the join would have kept one that sang 37. A
    take whose join sits well below the song's own at that point is marked
    "may be heard", and the window offers more takes or a wider selection.
  - **Cut** takes the selected bars out and draws the two sides together, and
    a section cut by more than half leaves the lyrics too. The seam follows
    the phrases of the score, so a pickup into the next section stays with it:
    cut on the downbeat, as first built, a rap lost the "we rise" that opens
    its chorus, and a retake after the cut sang 81 percent of the words; with
    the pickup kept, 85 to 100. A cut at either end of the song gets a fade,
    0.2 s in and 1.5 s out by default, which moves without singing anything.
  - **New words.** A click on a line in the words panel opens it for typing,
    and Shift takes a second line of the same section. The stretch opens on
    the last word of the line before, which the model sings again and runs
    on from into the new line. Where the words fall comes from
    Qwen3-ForcedAligner, and the take heard singing the most of the new words
    is kept. A pop line came back whole in both takes, a rap line with 8 and 9
    words of 10: the best of several is what takes are for.
  - **Notes...** opens the score editor on the song. The bars whose notes
    changed are sung again, and changes far apart become edits of their own;
    the tempo, the bars, the key and the sections are fixed there. Four bars
    of new notes were sung 49 times in 50 in a pop song, 61 in 81 in a rap
    and 17 in 24 in a Russian ballad, while the old score over the same bars
    sang none of them: the model follows most changed notes, not every one.
  - **Go on...** carries the song on past its last line, with new lines or
    with a new ending alone. The model writes the score of the new part
    itself, from the song's score up to that point -- the old score alone left
    silence after the end in 7 takes of 9 -- and ends the song by itself: 45
    takes of 45 did, at 0.87 to 1.05 of the length they had written. A new
    four-line bridge was heard at 86 to 100 percent of its words.
    `The last section again` fills in the last section's words, and the
    model, writing the notes itself, repeated the chorus's tune to within one
    to three notes in 5 scores of 6.
  - **Move.** A section dragged along the strip above the track goes where
    another section starts, or to the end. The pieces are cut at the same
    distance from their bar lines, where the separated voice is quietest,
    because a singer often comes in before the score does; then the bar
    before each seam is sung again so that the beat holds. On a real song the
    beat was 2 to 24 ms off at the seams, where the pieces joined as they were
    left it 76 to 146 ms off, and that was heard.
  - **Break...** puts an instrumental break of 1 to 16 bars, four by default,
    before a section. The model writes those bars itself with nothing for the
    voice, and the take with the least voice in them is kept. Over four songs
    7 breaks of 12 came out free of the voice, and a rap was sung over in all
    21 takes, so the node says when a voice is left. Arrows move the break by
    beats, for a phrase that runs across the bar line. An instrumental LoRA
    made no difference, 7 of 12 again, and taking
    the voice out with the separator left artefacts, so neither is used.

  A song sung with `cot` at `off` has no score and so no bars: it is edited by
  seconds, and the edits that need a score -- notes, going on, a move and a
  break -- say so.
- **The track window.** The waveform is drawn under the score's bars and
  sections, laid onto the sound by the separated voice: the chroma of the mix
  alone put a rock song's bars 14 seconds off where the model had sung its
  intro nine bars short, and the voice placed all seven songs tried, bar lines
  within 18 to 114 ms of the voice's pitch where that could be read. A drag
  selects whole bars, Alt selects beats, and a click on the section strip
  selects a section. Space plays from the selection and `Play selected`
  stops at its end. Takes switch in place while the song plays, at the same
  second, beside `As it was`, and `More takes` sings another. The words sit
  beside the track and light up as they are sung, by the aligner's word times
  when it is on the machine. `Seed`, `Variety` and `Guide` set one edit's
  seed, temperature and guidance. Nothing is sung by a click: `Render` runs
  this node alone, and a blue box over the takes says what the next run will
  do, with a button that does it. The window shows the node's progress and a
  Cancel, and holds the list of edits still while the node runs.

  The window plays its sounds through a route of the pack's own. On Windows,
  ComfyUI's file responses let one held audio request stall every other file
  on the machine, which showed as silence after a take was switched.
- **Saved songs.** `Saved songs...`, on the node and in the window, lists what
  this install has sung, newest first: the date, the style, the first lines,
  where it came from, its length and its seed. The edits made of a song fold
  under it, each with a strip of the song and the edited stretch marked. A
  song is found by its style, words, seed or a note of up to 80 characters
  written on it; a double click opens it, and the bin deletes a song with its
  edits, or one edit alone. Opening one sings nothing: the song is decoded
  from its latents, 1.1 to 1.7 seconds for four minutes, and the bars measured
  on it are kept beside it, so opening it again takes about two seconds
  instead of ten. With `Keep each song's sound beside it` on, the sound is
  kept too, as FLAC -- 53 percent of the samples' size, read back in 0.2 s,
  sample for sample. Songs and sounds get 4 GiB each in
  `ComfyUI/user/yue2_comfy/songs`, and the one used longest ago goes first.
  The folder can be deleted; a song sung again with the same seed is found
  again.
- **A switch on the `audio` input.** The square beside it on the node turns
  the input off: the song chosen in `Saved songs...` is edited instead, and
  the node wired in is not run for it. On a live ComfyUI, with the switch off
  nothing above ran at all -- so a workflow opened after a restart does not
  sing its song again to edit one bar of it.
- **Template 11, *Edit a song***: a song, the edit node after it, and the file
  it saves.
- **The score editor moves both parts at once.** `Voice | Instrument | Both`
  replaces the part list. In `Both` a box, a click, the arrows and Delete take
  the notes of both parts and the chords together. `-oct -1 +1 +oct` move what
  is selected, as the arrow keys do, and the status line warns when the middle
  of the voice line leaves C4 to A#5, where YuE2's own scores keep it. A moved
  stretch is sung at its new pitch without touching `K:`: the first chorus of
  a pop song and of a Russian ballad, moved down a tone, came back a tone
  down, the verse before it stayed where it was, and the words held.
- **A right-click in the song editor.** The browser's own menu -- copy, paste,
  select all -- in its text fields and on selected lyrics; on a line or a tag
  with nothing selected the right button still opens the editor's menu.
  Lyric rows copied from the window are the lyrics as the model reads them,
  with a section's tag when its chip is selected. They used to carry the row
  buttons and the token count of every line, which is how a lyric sent in to
  us came to have "26 tok" in it.

### Changed

- **The acoustic stage runs on cuDNN's attention**, which takes YuE2's grouped
  heads as they are instead of copying them out. On an RTX 5090 the stage went
  from 5.7 to 4.1 s for a 100-second song and from 21.2 to 12.9 s for a
  four-minute one, and a retake from 11.1 to 8.7 s. It repeats to the bit.
  The score and the performance are the ones 0.8.4 wrote; the sound of a seed
  differs from 0.8.4's by 20 to 40 dB below the song, the distance there is
  between any two attention kernels. A shape cuDNN refuses goes the old way.
- **`attention_backend` offers `sdpa`, `fast` and `flash`.** `fast` is the
  pack's own split attention on torch's efficient kernel and needs no package;
  `flash` is flash-attn's KV-cache kernel and needs flash-attn installed, which
  the pack does not do for you. Tokens a second of the performance on an RTX
  5090: `sdpa` 103, `fast` 130, `flash` 152; in the ComfyUI of a user, `fast`
  114.5 against 75.1, and a song in 68 seconds instead of 95. Each repeats a
  seed to the bit, within a process and between processes, and each sings a
  given seed its own way. `sdpa` stays the default and writes the same scores
  and performances as before. `cudnn` is gone: its token loop raced -- two to
  four steps in four hundred came out differently -- so no seed ever came
  back. A workflow saved with it runs as `fast`, and a song sung with it is
  edited with `fast`. Sage attention was measured and left out: SageAttention
  2 multiplies in INT8 and FP8, fifteen times further from float32 than the
  kernels here, and SageAttention 3 faulted the GPU on every call on the
  machine it was tried on.
- **Speech recognition takes less memory, and `low_vram` now reaches it.**
  Attention runs 512 queries at a time: on a four-minute song the speech model
  peaks at 5.5 GiB instead of 5.96 and the word aligner at 3.5 instead of 3.9,
  and 11 recordings of 12 gave the same words -- the twelfth parted at a near
  tie. With `low_vram` the speech model's 28 text layers are held in INT8 and
  both models' convolutions run 40 seconds at a time: 3.5 and 2.2 GiB, a fifth
  slower. `YuE2 Transcribe` and `YuE2 Edit Track` both follow it.
- **The pack asks its own questions.** Deleting, resetting and throwing edits
  away asked through the browser's `confirm`, whose "don't ask again" box turns
  every later question into a silent no. All twelve questions and both alerts
  now come up in the pack's own window, where Escape, a click outside and
  Cancel mean no and only the button means yes.

### Fixed

- **The score editor opens a score the model did not finish.** A score that
  runs out of tokens stops in the middle of a line, and the whole of it was
  refused -- "music line must end with a plain barline" -- leaving the roll
  empty; a user sent in a 173-bar score that did this. It now opens up to its
  last whole group of bars and says the end was cut, and an edit is written
  without the unfinished tail.
- **The arrow keys stay in the score editor.** A click on an empty part of
  the window gave the focus to the page, and the arrows went to whatever else
  listened: with ComfyUI-Easy-Use installed they jumped between nodes and
  moved the canvas instead of the notes.
- **The pack's own files live in ComfyUI's user folder, as the README says,
  since 0.8.0** -- a fix that was not written down then. Before it the
  llama.cpp runtime, `llama_bin.txt` and the fallback vocabulary were written
  inside the pack's folder, which ComfyUI Manager replaces on update. Anything
  0.7 left there can be deleted.

## 0.8.4 - 2026-09-21

### Added

- **Each part of the score editor picks its own sound.** The window played one
  sampled piano for everything, which is no way to hear whether a drum line
  works: on a piano a kit is a row of tuned thuds. Beside each of the `voice`,
  `instrument` and `chords` boxes there is now a small list -- piano, synth,
  bass, pluck, pad, and `drums` for the instrument part. Everything but the
  piano is made in the browser, so the pack downloads nothing new. With `drums`
  chosen and the instrument part being edited, the keyboard stops naming notes
  and names the kit instead -- Kick, Snare, Hat, three toms, Clap, Stick,
  Crash, Ride, Shaker -- one kit to an octave, repeating, so a pattern can be
  aimed at a row rather than counted out. The choice is remembered in the
  browser and is not part of the score: nothing is written to the node, and a
  saved workflow does not change by a byte.

  Worth saying plainly, because the window could imply otherwise: **the sound
  is for your ear here only.** YuE2 is handed the score and the style line and
  is never told an instrument, so writing a drum line on the instrument part
  and hearing drums does not make the song play drums. The style line is what
  picks the arrangement. The tooltip on each list says the same.
- **A double click plays the song.** The Play button is in the corner of the
  window and the work is in the middle of it, so two left clicks now start and
  stop the sound, as Space already did. On the bar strip the song starts from
  the bar clicked. On the roll the first click of the pair has already drawn a
  note, and that note is taken back before the sound starts: the score is left
  exactly as it was, Undo stays grey, and a Redo that was waiting survives.
  Held with Shift, Ctrl or Alt the clicks mean what they meant before.
- **A run on the processor says so as it starts.** `device` = `cpu` works and
  takes about an hour for a song, which the tooltip has always said, but `auto`
  resolves to the processor as well on a machine whose CUDA is missing or
  broken, and that said nothing at all: the run simply crawled. Every node that
  sings now puts a notice on the node and a line in the log. None of them
  refuses the run -- upstream supports the processor, and a mode somebody chose
  on purpose should run.
- **`YuE2 Render Plan` logs what the performance cost**, the way
  `YuE2 Generate Song` has since 0.7.0: the semantic tokens and their rate, the
  execution mode, the attention backend, and underneath them where the time
  went stage by stage with the loading counted apart. A report from a workflow
  built out of `YuE2 Plan` and `YuE2 Render Plan` used to arrive without the
  three numbers that say whether it was the card, the graph or the kernel.

### Fixed

- **A beat lost where one window hands over to the next no longer breaks the
  bars around it.** A window that spends its tokens stops before the end of the
  span it answers for and the next one takes over from there, and the beat
  neither of them placed was simply gone. Every bar of this dialect has to be
  exactly as long as its meter says, so the bar that lost it could only be
  written as a meter change there and another one back -- four `M:` lines
  around one hole, in both voices. The beat is now put back at the time it
  would have had, and only when the clock and the numbering agree that it is
  missing: the gap holds room for whole beats at the local period, and the
  numbering steps over exactly that many. Measured on the eight recordings
  `listen` was measured on, heard a minute at a time: seven holes, and with
  them filled two scores come out with no meter change left at all (9 to 1 and
  5 to 1) while four more lose the pair each hole cost (49 to 45, 45 to 41, 29
  to 25, 19 to 15). Not one beat is added to any of the same recordings heard
  whole, whose seams are a hundred seconds apart, so a score that comes out
  well today comes out byte for byte the same.

  The one-beat bars that are left are not seams and are not a fault: the model
  re-counts the bar inside a window and starts the count again. Measured
  against the harmony the same pass wrote, those downbeats are right -- 87 to
  99 percent of the chord changes of a recording with a tune land on them,
  against 48 to 76 percent when one bar phase is forced on the whole song --
  so they stay where the model put them.
- The editor's line under the roll counted one rewritten bar as "Bars 2"; it
  says "Bar 2" now.

## 0.8.3 - 2026-09-21

### Added

- **`YuE2 Transcribe` can listen a minute at a time.** The transcriber is
  handed 300 seconds at once, decides that window's beat, and writes every
  note against it -- so a pulse it settles on wrongly early in a window is
  carried to the end of it, and the rhythm of the score is fiction however
  right its notes look. The new `listen` widget offers `a minute at a time`
  instead: a minute of music per window, each one hearing the beat afresh.
  Measured on eight recordings against the pulse each one really has, read
  from its own onsets without a model. **All three with a singer came out
  better**: a five-minute pop song at a steady 130.1 BPM was written at 147
  BPM whole and at 130 a minute at a time, and two songs the pack sang itself
  went from 100 to 100 against 100.0 and from 148 to 140 against 140.0, while
  the share of their sung notes landing on the recording's own beat rose from
  23, 27 and 28 per cent to 40, 47 and 45. The five instrumentals were mixed,
  and their bar counts suffered: a window seam is where the bars can slip, and
  a minute at a time has one every twenty seconds instead of one every
  hundred. So `the whole song` stays the default, the warning about a beat
  that is not the recording's now names the switch, and the two scores are
  there to be compared. The time is about the same either way, because a
  shorter window decodes less.
- **A notice when `YuE2 Transcribe` is asked for the melody alone.** With
  `mode` at `melody` the chords the recording is heard in are left out of the
  score, and a cover sung from it takes its harmony from the style line
  instead. That is what the mode is for, and worth saying out loud when a
  cover was the point.
- **A warning when a score with chords is sung under `cot` at `melody`.** The
  score reaches the model word for word whatever `cot` says, so this is an
  instruction that contradicts it -- the mirror of the warning a chordless
  score under `cot` at `full` has had since 0.5.0. Both name which of the two
  to change, and neither stops the song. The older warning now offers
  transcribing at `full` as the other way out of it.

### Changed

- **The warning about a beat that is not the recording's fires sooner**, at
  two and a half per cent apart instead of five. Calibrated on the same eight
  recordings, not chosen: under two per cent apart, listening a minute at a
  time changed nothing worth having, and between three and five it wrote the
  recording's own tempo instead -- which is to say the old threshold stayed
  silent on songs it could have helped. Halves and doubles still count as
  agreement, because every tempo estimate ever written confuses them.
- **`mode` on `YuE2 Transcribe` is `full` by default**, and `8 - Cover a song`
  transcribes and sings at `full` throughout. `full` writes down the chords
  heard under the tune as well as the tune itself, and costs no listening,
  because both modes are written from the same transcription. Measured against
  one recording: its melody-only score held 0.235 of it, and the same
  transcription with the chords held 0.358 -- the chords are the whole of the
  difference. `cot` in `YuE2 Options` was already `full`, so out of the box
  the two settings now agree rather than warn about each other.

### Fixed

- **A note too short for the grid no longer throws the whole score away.** A
  transcription is written on a grid of sixteenths, and a note shorter than one
  of them cannot be written on it at all; until now that refused the score.
  One 130-millisecond note at a window seam was enough to lose a five-minute
  transcription that was otherwise the best of the eight measured for that
  recording. Such a note is now dropped, exactly as a note past the end of the
  grid already was, and so is a chord or a section shorter than a subbeat.
- **An edit made in one of the pack's windows survives a reload of the page.**
  ComfyUI keeps a draft of the open workflow and restores it when the browser
  comes back, but only as far as its change tracker has seen -- and it does not
  see a widget written a second after the click that opened the window, which
  is when an editor's Apply lands. So a score drawn from nothing, an edited
  melody, rewritten lyrics, a tempo and a chosen MIDI file were all in the
  workflow saved to a file and all missing from the one the browser brought
  back. Measured on a live ComfyUI, before and after: the score box used to
  come back empty while every widget beside it came back filled, and now it
  comes back as it was left. The LoRA rows already recorded their own changes,
  and that is now the one helper every editor uses.

## 0.8.2 - 2026-09-20

### Added

- **The sections of a score can be edited.** The coloured strip along the top
  of the piano roll was a picture of the `[intro]`, `[verse]` and `[chorus]`
  the score names; now it is the control for them. Drag a boundary to move it,
  click a name to change it or to empty the box and join that section to the
  one before, and click anywhere else on the strip to start a new section at
  that bar. The list offers the names the transcriber itself writes, and a name
  of your own is accepted. A boundary lands on any bar: the format only allows
  a section to begin between groups of bars, so the group is cut in two where
  it has to be, and not a note moves -- which is checked by reading the score
  back after every edit. Asked for in issue #4.
- **A warning when the style and the score disagree about the tempo.** The
  model follows the style line, so a score written at 147 BPM sung with
  `127 BPM` in the style has every phrase stretched, loses its instrumental
  stretches first, and drifts away from its words. Measured on a real cover:
  the sung sections came out 6 to 16 per cent longer than written, a 36-second
  interlude vanished, and the run stopped at 54 per cent of the score. Nothing
  said a word about it before.
- **A warning when a song ends before its score does**, with the two lengths,
  and whether it was the model that stopped or `max_seconds`.
- **A score can be started from nothing.** An editor with no score to draw now
  offers "Make an empty score": sixteen bars of four four at 120 BPM, silent in
  both parts, which the node sings in place of whatever else it would have.
  Asked for by people who wanted a grid to draw on rather than a page telling
  them to run the workflow first.
- **A song can be made longer from the roll.** "Add bars" on the piano roll's
  toolbar adds 1 to 32 empty bars at the end. Nothing already written moves:
  the added groups only carry a voice line each, so the meter, the key and the
  last section run on into them.
- **Right-click removes a chord.** Clicking a chord in the lane still opens it
  for editing; the right button drops it in one go, and Ctrl+Z brings it back.
- **Right-click on the section strip moves the play cursor**, the way the bar
  strip below it always has. The left button still renames a section, so the
  strip does both without a modifier.
- **A warning when a transcription's beat is not the recording's.** YuE2
  Transcribe now measures the pulse of the recording itself -- onsets and their
  autocorrelation, no model, a second of work -- and compares it with the tempo
  it wrote. Measured on a five-minute song whose beat is a steady 130 BPM: the
  transcription was written at 147, and its notes, laid against the real beat,
  fall on it at chance. The melody, the chords and the sections of such a
  transcription are still worth having; its rhythm is not, and nothing
  downstream can recover it. A minute or two at a time is heard far more
  accurately than a whole long song.

### Changed

- **The piano roll can be put on thirty-second notes.** The grid step is one
  note length of the score and the format has no fractional lengths, so a score
  written on sixteenths could not hold a thirty-second note at all -- and a
  transcription of a song in 4/4 is always written on sixteenths. The snap list
  now offers "Thirty-second notes (rewrites the score)" for such a score, and
  choosing it writes the whole score again on thirty-seconds. The song is not
  touched: every time and every length is the same number of quarter notes, and
  the two texts are read back and compared before either is kept. Asked for in
  issue #4.
- **The bar strip of the piano roll is half again as tall**, 30 pixels instead
  of 20, because it is what you click to move the play cursor and it was easy
  to miss.

## 0.8.1 - 2026-09-20

### Added

- **A progress bar in the console, beside the one on the node.** ComfyUI draws
  a node's bar in the browser only, so the terminal the server was started from
  said nothing at all for the minutes a song takes. Every node of this pack now
  draws the same fraction and the same caption there as well --
  `YuE2 Generate Song: Composing |######----|  58% [01:12]` -- through tqdm,
  which every ComfyUI has, and through a line of its own where it is missing.
  The line closes when the node is done, so nothing ComfyUI prints next lands
  in the middle of it. There is no ETA on purpose: the stages do not take the
  shares of the bar they are given, so a remaining time worked out from the
  percentage would be a number this pack cannot stand behind. A download knows
  its own and writes it into the caption, as it always did.
  `YUE2_CONSOLE_PROGRESS=0` leaves a console that is really a log file alone.
- **A tempo for the score, in the score editor.** A slider and a box beside the
  play controls set the tempo the score is written at -- `Q:1/4` in the ABC --
  from 40 to 200 BPM, or from the score's own tempo when it came in outside
  that. Nothing is renotated: the notes keep their lengths in bars, and the
  whole song is sung faster or slower. The length on the facts line moves as
  the slider does, and so does the dashed line where the singing stops. The
  tempo is part of the edit like a moved note, with its own undo, and it
  reaches the node on Apply. It earns its keep most on `YuE2 Transcribe`, where
  the tempo was heard from a recording rather than chosen.
- **Example styles in the lyrics editor, taken from YuE2's own pages.** The
  style line is the hardest box in this pack to fill: nothing on the screen
  said whether the model wanted `sad piano` or five clauses about the room the
  drums were recorded in. `Examples` now offers twenty-eight lines that were
  really run -- ten written by the model's authors for their cover and editing
  demos, eighteen sent in for the genre gallery, in English, Chinese, Japanese
  and Russian. Picking one fills the style line, and an arrow puts the old one
  back. They are copied word for word, which is the point of them: one that
  never named its language leaves the `Language` box empty rather than being
  tidied up on the way in. The gallery's seventy genre names now complete in
  the sound box as well, and the voices and sounds it suggests are the demos'
  own vocabulary -- `no guitars`, `brushed drums`, `honking sax section`,
  `warm natural jazz-club recording` -- rather than phrases invented here. The
  list is written from a downloaded copy of the site by a tool that refuses any
  line it cannot reproduce exactly.

### Changed

- **Play sounds a real piano instead of a synth.** The roll played square and
  triangle waves, which say where a note is but not what it is: an edit that
  ruined a phrase sounded much like one that saved it. It now plays a grand
  piano, thirty recordings from Salamander Grand Piano (Alexander Holm,
  CC-BY 3.0), one every three semitones from A0 to C8, so no note is stretched
  by more than a semitone and every key of the roll has its own sound. They
  ship with the pack -- half a megabyte, loaded when the editor opens, nothing
  fetched from the internet -- and if they cannot be loaded at all, Play falls
  back to the old synth and says so rather than going silent.
- **The piano roll names C and the row under the pointer, not every white
  key.** Seven names an octave on rows fourteen pixels apart were a wall of
  text beside the notes. C stays, in bold; whichever row the mouse is on says
  what it is, black keys included, which had no name at all before -- theirs is
  written in white, on the key itself.

## 0.8.0 - 2026-09-20

### Added

- **LoRA adapters, on a node of their own.** `YuE2 LoRA` holds them as rows:
  one row is one file with a strength for each half of YuE2 -- AR, which
  writes the score and sings the performance, and NAR, which turns it into
  sound. ComfyUI's own `LoraLoader` calls the same two numbers `strength_clip`
  and `strength_model` for this model. The rows reach `YuE2 Generate Song`,
  `YuE2 Plan`, `YuE2 Plan Batch` and `YuE2 Render Plan` through a new `lora`
  input, last on each node so no saved workflow shifts, and one `YuE2 LoRA`
  node chains into another. The list offers only files that are for YuE2, from
  the LoRA folders ComfyUI already knows, and under each row says what the
  file changes, its rank, its trigger word -- shown, never written into the
  style for you -- the `cot` it was trained for, and the acoustic adapter it
  was trained beside. Files in m-a-p's layout are read as well as files in
  ComfyUI's, which matters: handed an m-a-p file ComfyUI's own loader patches
  nothing and only says so in the console, and of the eight YuE2 adapters this
  was measured against, three were in a layout it could apply.
- Adapters are folded into the weights as a half arrives on the card, 0.12 to
  0.47 seconds a half on an RTX 5090 with the file read, so a song with them
  runs at the speed of one without. With `low_vram` the rows are packed to
  INT8 and cannot be folded into, so the adapters ride beside them as factors
  instead, at 6 to 11 percent of the token speed. The fold is exact: on a file
  in ComfyUI's layout it equals core's `calculate_weight` to the bit, one seed
  gives one song in every `offload` mode, and the weights go back to the
  checkpoint bit for bit when the adapters come off. A plan carries the set it
  was made with, `YuE2 Render Plan` can replace it, and the song memory writes
  each adapter's name, file and strengths down beside the song.
- **Template 10, *A song with LoRA***: the same song node with the adapter
  node in front of it, its list empty and ready for a file of your own.

### Fixed

- **YuE2 Transcribe refused a score when the model numbered a bar's beats
  out of order** (issue [#3]). SheetSage2 sometimes repeats or skips a beat
  number inside a bar -- `[1, 2, 2]` in the report, 177 bars into a song -- and
  the node stopped with "counts its beats ..., not in order", blaming a missing
  beat or key. A bar is now as long as the beats between its downbeats, as
  ComfyUI's own SheetSage2 writes it: such a bar comes out as 5/4 or 3/4, and
  the score is the same to the byte as ComfyUI's.
- **A long, busy recording lost seconds at every seam, and that refused the
  score too.** A recording over 300 seconds is heard in parts, each answering
  for 200 seconds of it. A part that spends the decoder's 5120 tokens stops
  before the end of what it answers for -- 1.7 to 4 seconds early on the drum
  and bass track this was measured on -- and the next part dropped everything
  before the planned boundary, so those seconds fell out of the song: beats
  went missing, the grid around them stretched, and a short note in the gap
  refused the score with "shorter than a subbeat of the grid". The next part
  now takes over where the one before it really stopped, and a part that stops
  short says so in the log. Recordings whose parts reach their end, which is
  all five tracks measured here but one, are transcribed the same to the byte.

[#3]: https://github.com/pytraveler/YuE2-ComfyUI/issues/3

## 0.7.2 - 2026-09-19

### Changed

- **Moving a half of the model is faster.** The weights stay in the checkpoint
  file after they are loaded, so moving a half onto the card was really a read
  from disk through page faults, and moving it off was a copy into RAM. Onto the
  card now goes through two pinned buffers -- from 1.6 GB/s to 4.7 for a file
  not yet in the system's cache, from 4.2 to 7.6 for one that is -- and off the
  card is free: the weights are still in the file. On the reporting RTX 3070 Ti
  the moves had taken 12 s of a 60 s run.
- **The log says where a song's time went.** A second line after the summary
  gives the seconds of the score, the performance, the acoustic stage and the
  decode, and what loading added.

### Fixed

- **The decode ran an 8 GB card into its ceiling.** In `offload` `auto` the
  decode kept the NAR half (2.63 GB) on the card whenever 3.5 GB was free, which
  is what the decode allocates. What it holds is more: 4.0-4.5 GB in the pool
  ComfyUI uses on CUDA 13, 8 GB under the native allocator. An RTX 3070 Ti
  reached 7.1-7.8 GB of the 6.8 it had, and on Windows that is a card spilling
  into system memory, not an error. The decode now asks for the room it holds,
  so a card like that moves the NAR half off first -- with no copy, see above --
  and peaks at 4.5-5.4 GB. It also gives the allocator's cache back after every
  tile (8 GB down to 5 under the native allocator) and no longer leaves 0.25 GB
  of the decoder's weights on the card after it finishes. Songs are the same to
  the byte.
- **The legacy decoder downloaded the whole model again beside Comfy-Org's
  checkpoint.** With `vae` at `legacy`, a machine that had
  `yue2_3b_bf16.safetensors` fetched m-a-p's 6.76 GB backbone to get a 0.49 GB
  decoder, and with `download` at `comfy-org` it fetched nothing and refused.
  The checkpoint's backbone and vocabulary are m-a-p's, byte for byte, so a
  legacy run now takes them from the checkpoint and fetches the decoder alone;
  a song from either sounds the same to the byte. The INT8 checkpoint stands in
  only with `quantization` at `int8`. The same goes the other way: a machine with
  m-a-p's backbone that lacks only the standard decoder fetches that decoder,
  not the checkpoint.
- **ACE-Step 1.5's VAE could still be taken for YuE2's decoder, and 0.7.1 got
  issue [#1] wrong.** The file in #1 was not a video VAE but ACE-Step 1.5's
  diffusion model, which calls itself `decoder`; 0.7.1's tensor names stopped
  it. ACE-Step's own VAE in `models/vae` has those names too, with the same
  shapes, so a `standard` run with only m-a-p's backbone on the machine could
  still pick it up. A decoder is now also recognised by its output convolution,
  which only YuE2's six-block decoder has.
- **With `YUE2_MODELS_ROOT` set inside ComfyUI, downloads went elsewhere.** The
  search looked only in the override while the files were written to
  `ComfyUI/models`, so a download succeeded and the next run found nothing.
  Downloads now go into the override. If you had set it, the speech model and
  the vocal separator will be fetched once more, into the override; the old
  copies in `ComfyUI/models/YuE2` can be deleted.
- **A broken `qwen.tiktoken` said "not enough values to unpack" and nothing
  else.** The search takes a vocabulary beside the backbone by its name, so a
  damaged or stray one stopped the run in the parser's own words. It is now
  refused by its path and size, with what to do: put m-a-p's file back, move
  the folder out, or, for the pack's own copy of the checkpoint's vocabulary,
  delete it.

[#1]: https://github.com/pytraveler/YuE2-ComfyUI/issues/1

## 0.7.1 - 2026-09-18

### Fixed

- **A video VAE was taken for YuE2's decoder ([#1]).** The file search accepts
  a file as the decoder when it has tensors whose names start with `decoder.`
  and no `lm_head.weight` -- which is true of every video and image VAE ever
  published, and `models/vae` is one of the folders it sweeps. It only got the
  chance on an install that has the released backbone without the standard
  decoder beside it, which is exactly what template 6 leaves behind: it asks
  for the legacy decoder, Comfy-Org does not publish one, so the released files
  are fetched, and the next `standard` run finds the backbone, finds no decoder
  to match, goes looking, and comes back with somebody's video VAE. A decoder
  is now recognised by three tensor names only the released one has --
  `decoder.layers.0.weight_g`, its `weight_v` and the first SnakeBeta slope --
  so a stranger is not a candidate at all.
- **The refusal named a dtype and not a file.** Loading a decoder that is not
  FP32 said which tensors were narrow and left out the one thing worth knowing,
  which file they were in. It names the file now, and says what to do when that
  file is not YuE2's.

[#1]: https://github.com/pytraveler/YuE2-ComfyUI/issues/1

## 0.7.0 - 2026-09-17

### Added

- **`low_vram`: a song on a card of about 4 GB.** A new last switch in
  `YuE2 Options`, off by default. With it on, the 28 layers are kept on the card
  as INT8 rows rather than BF16 -- half their memory -- and each matrix becomes
  BF16 again only for the multiply that needs it, while the last stage decodes
  in 256-frame tiles instead of 1024. Measured on an RTX 5090 with `offload` at
  `on`: a 40-second song peaked at 3.11 GiB instead of 4.43 and a four-minute
  one at 3.14 instead of 4.50, and both sang with the card capped at 3.5 GiB,
  where the 40-second song had needed 4.75. The four-minute song took 110
  seconds instead of 104: the token loop is about twice as slow per step, and
  the acoustic stage is faster because there is half as much to carry.

  It is the one switch in this node that changes the song. An INT8 round trip
  is lossy -- measured on all 392 matrices of the released checkpoint, a cosine
  of 0.99990 or better and about one percent of relative error -- so the same
  seed writes the same score and a new performance of it. Both takes were read
  back by the pack's own speech recognition: the four-minute one sang the lyric
  through, and 98.6 percent of the words heard were words of the lyrics, which
  is exactly what the BF16 take scored.

### Changed

- **Half the video memory a song needs, and a quarter off its time.** The
  acoustic stage asked PyTorch for grouped-query attention, which the
  memory-efficient kernel refuses outright; with flash not compiled into the
  Windows wheels, every call fell back to the kernel that builds the whole
  attention matrix. Repeating the key heads and dropping the argument lets the
  fused kernel take the call: measured on an RTX 5090 with `offload` at `on`,
  a four-minute song peaked at 5.66 GiB instead of 10.72 and took 98 seconds
  instead of 122, and a 40-second one 4.67 GiB instead of 4.91, in 21.4 seconds
  instead of 28.6. It is the same attention -- repeating the key heads is what
  the refused argument does internally -- and it is what ComfyUI's own code
  does for its models.
- **Only the rows of the vocabulary the running phase can use.** YuE2 writes
  its score out of the text vocabulary and its song out of the codec one, and
  masks every other row away before it samples, so the rest of the two big
  tables never had to be on the card. They stay in system RAM now, with one
  window of them on the card: while the song is written that is 32770 of 184704
  rows, 0.125 GiB each instead of 0.705. Measured with `offload` at `on`: a
  40-second song peaked at 4.43 GiB instead of 4.67 and a four-minute one at
  4.50 instead of 5.66, both a second or two faster, and both the same song to
  the last byte, with or without CFG. `off` still keeps everything on the card.

- **Songs made before this version do not come back byte for byte.** The score
  and the sung notes are the same: the same seed writes the same score and the
  same performance, to the byte. Only the last stage, which turns them into
  sound, renders a little differently -- about 30 dB below the song's own level,
  which the author of this pack could not hear in a blind listen. The same seed
  still gives the same song from this version on.

## 0.6.1 - 2026-09-16

### Added

- **`vocals_only`: a song with nothing but the voice.** A new last switch in
  `YuE2 Options`, off by default. With it on, `YuE2 Generate Song`,
  `YuE2 Render Plan` and `YuE2 Decode Latents` make the song as always and then
  separate its voice from the band: `audio` carries the voice alone, at the
  song's length and rate, and the same seed still gives the same song with the
  switch off. YuE2 writes one stream for the whole mix and has no voice-only
  output of its own. Asked for "a cappella" in the style, it still left a soft
  held pad under the voice in 61 of 72 songs measured, and "no instruments"
  changed nothing -- so the voice is taken from the finished mix, and "a
  cappella" in the style keeps it free of the silences an ordinary song's intro
  and breaks leave.
- **`YuE2 Vocals Only`: the voice of any recording.** The same separation as a
  node of its own: audio from anywhere in, its voice out, in the shape and at
  the rate it came in.
- **Mel-Band RoFormer, run by this pack's own code.** Kimberley Jensen's vocal
  model (MIT, 0.85 GB) is downloaded on first use into `models/YuE2`, pinned to
  the revision the pack was checked against; a copy already on the machine,
  kijai's conversions included, is used instead. The network matches the
  reference code the model was trained with to the last bit in float32, a
  three-minute song takes about 7 seconds on an RTX 5090, and the words come
  through: 91 percent of the lyrics were heard in order both in the separated
  voices and in the full songs, over 72.
- **Template 9.** `9 - An a cappella song` sets the switch up with an a cappella
  style.

### Fixed

- **The bar under a song node stood full while the song was sung.** The stages
  reported percentages to a bar whose total is one, so it filled at the first
  percent past one and stayed full to the end. It fills with the stages now.
- **A song whose lyrics put a whole verse on one line was cut off at a minute.**
  With `max_seconds` at 0 the length ceiling counts sung lines, and it counted
  such a verse as one line; a line that began and ended with a direction, like
  `[Only bass] I don't need a map ... [Guitar stab]`, was taken for a section
  marker and not counted at all. One such song of about sixteen sung lines got
  four and a ceiling of 60 seconds. Directions in brackets are now taken out of
  a line before its words are counted, and a long line counts one line for
  every eight words, so that song gets 264 seconds. Lines of up to eleven words
  count as before, and the dashed line on the piano roll moves with it.
- **`YuE2 Transcribe` could hear nothing but "Ooh" in a song that opens with
  one.** On a song that begins with vocalising, the speech model could start
  writing "Ooh, ooh" and keep on to its token limit, and the node then gave
  almost no words. Such a loop begins where the model all but ties between two
  picks -- in bfloat16 they tie outright now and then -- so an answer that says
  the same few tokens twenty times over is now taken back to the narrowest
  choice where the repeating began, and the other pick is taken there. Measured
  on 20 loops, three songs heard at several volumes: every one came back with
  all the words the same song gave without the loop, in about a second rather
  than five, and over 150 recordings nothing else changed.

## 0.6.0 - 2026-09-16

### Added

- **`YuE2 Load MIDI`: a song from a MIDI file.** A new node reads a `.mid`,
  `.midi`, `.kar` or `.rmi` file from ComfyUI's `input` folder -- uploaded with
  its `Choose MIDI file...` button or dropped on the node -- and writes it as a
  score YuE2 sings from: the vocal line from one track and the instrumental line
  from another, chosen by number or left to the node, which lists every track
  and the one each line takes before anything runs. Wired into
  `YuE2 Generate Song` with `cot` at `melody`, the tune is sung in whatever style
  the style line describes; sung from two files and heard back, the songs kept
  76 to 100 percent of the melody's notes in order. With `mode` at `full`, chord
  symbols are guessed from what the file's tracks play together. A karaoke
  file's words become the `lyrics` output under section tags, a paragraph sung
  twice taken for the chorus. The score and lyrics editors sit on the node as
  they do on `YuE2 Transcribe`, and nothing is downloaded.
- **Words laid along a bare tune.** `YuE2 Generate Song` and `YuE2 Render Plan`
  lay the lyrics along a score that names no section -- which is how
  `YuE2 Load MIDI` hands one on, unless its `without_sections` switch is off --
  before singing it: each line on a phrase with about as many notes as it has
  syllables, riffs passed over, the tune repeated when the words outlast it, a
  chorus sung twice on the same bars, and the song stopped shortly after the
  tune ends. Sung over a MIDI tune as it stood, the template's words were lost,
  0 of 46 heard over the Pirates of the Caribbean theme; laid along the GTA San
  Andreas intro they were heard 97 percent in order on average over eight seeds,
  as clearly as over a score the model writes itself.
  The node says which bars each section is sung on, and warns when a tune has
  far more notes than the words have syllables.
- **Save as MIDI.** The score editor saves the score as it stands in the window,
  edits included, as a MIDI file: the voice, the instrument line and the chords
  on tracks of their own, with the tempo, meters, keys and sections. Loaded back
  into `YuE2 Load MIDI`, it gives the same notes in the same bars.
- **Two templates.** `7 - Sing a MIDI file` sings a MIDI file, and
  `8 - Cover a song` covers a recording with its own words, recognised.

### Changed

- **Brighter notes on the piano roll, and every white key named.** The notes
  are drawn brighter, with a dark outline and their names in bold, so they
  stand out from the grid. The keyboard names every white key -- C4, D4, E4 and
  on -- where it named only the Cs, which stay in bold.

### Fixed

- **The piano roll was drawn blurred.** It was drawn two pixels wider and taller
  than the space it sits in and shrunk back by the browser, which smeared every
  line and letter over the pixels next to it and drew notes near the right and
  bottom edges up to two pixels from where a click finds them. It is drawn pixel
  for pixel now.
- **A click on the chord lane opened no box to type a chord in.** The box opened
  and closed within the same click: as the mouse button went down, the browser
  moved the focus to the roll, and the box, left empty, closed. It stays open
  now.

## 0.5.1 - 2026-09-16

### Fixed

- **The tests failed on machines without torch or a language model**, such as
  GitHub's. They pass there again.

## 0.5.0 - 2026-09-15

### Added

- **`YuE2 Transcribe`: a cover from a recording.** A new node listens to a
  recording and writes what it hears as a score YuE2 sings from -- the vocal
  and instrumental lines, beats, key and sections, and with `mode` at `full`
  the chords too. Wired into `YuE2 Generate Song` with `cot` at `melody`, the
  tune is kept and the style, voice and instruments are whatever the style
  line says; on three real tracks, 95-97 percent of the melody's pitch order
  survived the cover. The transcription is this pack's own implementation of
  SheetSage2, checked against ComfyUI master's: master's tokens for the pack's
  own songs give the same ABC to the byte. Its weights (1.29 GB, CC BY-NC 4.0,
  like YuE2's) are downloaded into `models/audio_encoders` on first use. The
  `lyrics` output is the section tags; with `lyrics_auto_recognition` on, the
  sung words are recognised by Qwen3-ASR-1.7B (3.8 GB, Apache-2.0, downloaded
  into `models/YuE2`), cut into the sections and laid out in lines by the
  writer's language model, under a guard that keeps the words as heard. The
  score and lyrics editors sit on the node as they do on the song node, and an
  edit belongs to the recording it was made on. Transcription and recognition
  are kept per recording, so a new seed only lays the words out again. Inside
  ComfyUI the recognition's decoding step runs as a CUDA graph -- six seconds
  for a three-minute song where the plain loop took twenty-six -- and every
  sixty-fourth token of the replayed step is checked against the plain one,
  cache and all, with the plain step taking over if they ever disagree.
- **A warning when a score without chords is sung under `cot` `full`.** A
  melody-only score -- a transcription made for a cover looks like that -- says
  nothing about harmony, while `full` tells the model the score carries the
  harmony too. `YuE2 Generate Song` and `YuE2 Render Plan` still sing it, and
  say to set `cot` to `melody` so the accompaniment can follow the style.

### Fixed

- **Unload Models now frees the models this pack keeps.** With
  `keep_model_loaded` on, the YuE2 model and the writer's model sat in the
  pack's own cache, where ComfyUI's Unload Models button never reached them:
  the card stayed full until ComfyUI was restarted. The button releases them
  too now -- measured on the card, from 9.9 GB back down to 2.5 GB.
- **Lyrics typed in the song editor's text view were lost.** 'Edit as text'
  read the box only when switching back to sections, so Apply pressed straight
  from the text view wrote the lyrics as they were before, and Cancel closed
  without asking. Both see what was typed now.

## 0.4.1 - 2026-09-14

### Added

- **The score editor shows where the song ends.** The model writes a score for
  the whole song, but the singing stops at `max_seconds` -- at `0`, at the
  ceiling worked out from the lyrics -- so bars past that point were never
  heard, and nothing on screen said so: a 60-second ceiling under a score of
  1:45 left eight edited bars of a chorus silent. Now a dashed yellow line on
  the piano roll marks the ceiling and dims the bars after it, the facts above
  the roll say how much is sung, and both the window and the node's summary
  name edited bars that fall after the line. The editor reads `max_seconds`
  off the options node the singing node uses -- for `YuE2 Render Plan`, its own
  options or else the plan node's -- and counts the lyrics itself; lyrics that
  arrive through a wire are counted by the node that receives them, which hands
  the ceiling to the browser as `yue2_auto_seconds`. The rule lives in
  `constants.length_ceiling`: the singing stage stops by it, and a test holds
  the browser code to it.
- **The habits people bring from FL Studio and other desktop piano rolls.**
  Ctrl selects like Shift, with a click or a drag; Alt draws, moves and
  stretches a note off the grid, in steps of the shortest note the score is
  written in; Ctrl with the up and down arrows moves the selection by an
  octave, as Shift already did. The right Alt of a keyboard with AltGr works as
  Alt too: Windows reports it as Ctrl and Alt together, and read as Ctrl it
  selected instead. Every key that was there still works.
- **A chord drawn as stacked notes gets an answer.** A part sings one note at a
  time, so a note drawn on top of another is still refused, but the window now
  says why and where chords go, with a button that puts the chord the two notes
  suggest -- `C` for C and E, `Am` for A and C -- on the chord lane at that
  spot in one click. A click on the chord there changes or removes it.

### Changed

- **The piano roll takes the familiar dark look.** Light green notes with their
  names on them, selected notes in red, a blue-grey grid with strong bar lines,
  a keyboard of real keys and an orange play marker. The part being edited is
  green and the other part a faint grey behind it, where before each part had
  its own colour. The line where `max_seconds` ends the song is yellow and
  dashed, since red means selected.
- **A note stretched into the next one moves the boundary between them.** The
  stretch used to stop dead without a word, so in a bar where the notes touch,
  as they often do in the model's scores, no note could be made longer. Now the
  next note starts later and keeps its end, never squeezed out, and the
  stretched end lands on a grid line even when the note starts between two. A
  click in a gap shorter than the last note drawn draws a note that fills the
  gap, where it was refused.

### Fixed

- **A chord typed on the chord lane could vanish.** With the chord box open, a
  click on the grid set the chord for an instant, and the edit that click made
  then dropped it. The box now settles before the click does anything else, Esc
  closes it without a change, and it keeps its own width however other styles
  on the page size text boxes.

## 0.4.0 - 2026-09-14

### Added

- **A score editor on `YuE2 Render Plan`.** An `Edit score...` button and a
  summary of the score the node will sing stand where the bare `score_abc` box
  used to be. The button opens a window over the canvas with three views of one
  score, and nothing is written to the node until Apply; Cancel and Escape ask
  before throwing edits away. The summary says whether the node sings the
  model's score or an edited one, which bars were rewritten, and when the plan
  has written a new score since the edit was made.

  - **Piano roll.** The voice part and the instrument part, one edited at a
    time with the other drawn faintly behind it, the sections along the top and
    a chord lane under the bar numbers. A click draws a note, a drag moves it,
    its right edge stretches it, a right-click or Delete removes it; Shift
    selects several, the arrow keys move them by the grid, a semitone or an
    octave. Snap from whole notes down to the score's own unit, zoom, undo and
    redo. Play sounds the parts, and the chords if asked, through a plain synth
    in the browser that downloads nothing.
  - **Notes.** The score as sheet music, drawn by abcjs, with the bars the edit
    rewrites in red.
  - **ABC.** The text the model reads; a score pasted here loads into the other
    two views.
  - **Write the score** runs only the plan node feeding the render node, so a
    score can be edited before anything has been sung.

- **The same editor on `YuE2 Generate Song`.** After a run, `Edit score...` on
  the song node opens the score it wrote, and the next run sings the edit
  instead of writing a score, so a phrase can be fixed without rebuilding the
  workflow around `YuE2 Plan`. The edit is kept in a new optional `score_abc`
  input, the node's last widget, so a workflow saved before it existed loads
  unchanged; empty, the node works exactly as before. The score reaches the
  window through the node's `ui`, and the node stays an ordinary node, since
  running it on its own would mean singing the whole song.

  Checked on the card, sample for sample: with the box empty the node gives
  the same song as before; one edit through this node and through
  `YuE2 Render Plan` gives the same song, and the same as that edit rendered
  without a mark before marks existed; an edit marked for other words leaves
  each node its own song.

- **An edit belongs to the words it was made for.** On Apply the editor marks
  an edit with the style, lyrics and `cot` it was made for -- a comment line
  that every node takes off before comparing or singing, so the model never
  reads it -- and both singing nodes check the mark. A new seed with the same
  words sings the same edit as a new take, which is how a bar that did not take
  is tried again; for a new tune, a **Reset score** button, shown on the node
  while an edit is kept, throws the edit away. Other words leave the edit
  unsung: `YuE2 Generate Song`
  writes a new score for them and `YuE2 Render Plan` sings the plan's own,
  each with a warning, and the edit comes back with the words. A score pasted
  or wired in carries no mark and is sung whatever the words. The rule lives in
  `yue2_comfy/edits.py`.

- **Only the bars that change are written again.** `yue2_comfy/notation.py`
  reads a score into bars, notes and chords for the window and writes an edit
  back into the text, rewriting the changed bars and any bar tied to one of them
  and leaving every other byte where the model put it. A rewritten bar is spelled
  the way the model spells one: an accidental only where the key needs it,
  repeated in another octave of the same letter so that a person and abcjs read
  it as the parser does, and a whole bar of rest as `Z`. The result is read back
  with upstream's own parser and compared with the notes that were asked for,
  and an edit that does not survive that is refused rather than sung. A score
  opened and applied without a change is handed on as the model's own, so it
  still sings the song `YuE2 Generate Song` makes from the same seed.

  Tested on the eleven model scores in `tests/data/model_scores.json`: each one
  reads and writes back unchanged to the byte, and forty random edits of each
  read back note for note and touch only their own lines. The bars, meter, tempo
  and key are fixed in this version, and a bar with a key change inside it can be
  edited only as ABC text.

- **What the model does with an edit, measured before the window was built.**
  Four bars with every note changed, in three rap songs: where the new and the
  old line are two or more semitones apart, the new note was sung 16 times in 18
  and 11 in 18 and the old one never, while in the third song the old line won,
  21 to 14; the rest of each song stayed on its score. The lengths inside those
  bars reversed were followed in all three. A phrase twice as fast with a
  half-bar rest was not: the voice filled the rest with the words. A mark on
  every note, the way another pack writes scores, cost nothing measurable. After
  the window was built, one note in each of three phrases of a short piano pop
  song raised from D to A left the old D all three times, twice landing within a
  semitone of the A. The window says that an edit usually takes and not always,
  and what to do when it does not.

- **abcjs 6.7.0, vendored.** `web/js/vendor/abcjs-basic-min.cjs` is the npm
  package's `dist/abcjs-basic-min.js`, unmodified, MIT, with its licence beside
  it. It ends in `.cjs` because ComfyUI imports every `.js` file of a pack as a
  module, and this build is not one; `web/js/vendor/README.md` says so too.

### Changed

- **`YuE2 Plan` and `YuE2 Select Plan` are output nodes.** They hand their score
  to the browser, and ComfyUI runs a node on its own only when it is an output
  node. One consequence: a plan node with nothing connected to it now runs when
  the workflow does, where before it was skipped.
- **The `score_abc` box on `YuE2 Render Plan` is behind the editor.** A saved
  workflow is written exactly as before, a score pasted into the box in an
  earlier version opens in the editor as an edited score, and a score wired into
  the socket is still sung, with the summary naming the node it comes from.
- **Templates 1, 2 and 4 and the README describe the editor**, and template 4
  no longer copies the score out of a preview box to paste it back.

### Fixed

- **Warnings and refusals from the nodes reach the screen.** The nodes have
  always sent them as toasts -- why a run stopped, that `cot` set on a render
  node was ignored, that an index was past the end of a batch -- but nothing in
  the browser listened for them, and the frontend dropped each one into its
  console as an unhandled message. `web/js/yue2_notices.js` listens now and
  shows them as toasts, which is also where the warning about an edit made for
  other words appears.

## 0.3.0 - 2026-09-14

### Added

- **`transpose` in YuE2 Options: the same tune in another key.** A number of
  semitones, from -12 to 12. YuE2 has no key control of its own. A key named in
  the style line is ignored -- measured on two styles and three seeds, 'A
  minor', 'in the key of A minor' and 'E major' changed the key the model wrote
  0 times in 18 -- and editing the `K:` line of a score does not move a song
  either, because the notes are read relative to it: `K:C` to `K:G` sings every
  F as F-sharp and leaves the rest where it was.

  What the model does follow is its score. Over twelve songs the pitches of each
  score's notes and chords lined up with the chroma of its audio at a shift of
  zero, every one of them. So `transpose` moves the score: every note by the same
  number of semitones, every chord symbol and key field with it, just before the
  score is sung. `YuE2 Generate Song` moves the score it has just written and
  hands the moved one out as `score_abc`; `YuE2 Render Plan` moves the plan's
  score, or the one pasted into it. The same move through either node gives the
  same song to the byte.

  Measured on a pop song and a Russian rap, sung with the same seed at -6, -5,
  -3, +2, +5, +6 and +12: the chroma of all 14 renders sat exactly the requested
  distance from the original score, and the vocal, separated with MelBandRoFormer
  and pitch-tracked, moved by the requested amount to within 1.3 semitones in the
  pop song and 0.1 in the rap -- an octave up included. A moved song is a new
  take of the same tune rather than the old recording pitched, because the model
  sings the moved score from its first note. At 0 nothing changes: the check
  song is the same to the byte as before.

  The moved score is read back with upstream's own parser and compared with the
  original note by note before anything is sung. A score that parser cannot read
  is refused rather than guessed at, with the two ways out -- a move of 0 or
  another seed -- and so is a move with `cot` set to `off`, which writes no score
  at all; both refusals come before the model loads. None of the 52 scores the
  model wrote in testing, in eight styles and both `cot` modes that write one,
  was refused, and every move of each from -12 to 12 checked out.

- **Upstream's ABC reader, vendored.** `yue2_comfy/vendor/yue2_music/abc_tools.py`
  is `skills/yue2-music/scripts/abc_tools.py` from the YuE repository, unchanged,
  under the same Apache-2.0 licence as the rest of the vendored code.

### Changed

- **What editing `K:` does is described correctly.** Template 4 and the README
  said that changing `K:C` to `K:G` gives a different song. That is true, and it
  suggested the song moves to G, which it does not. Both now say what happens
  and point at `transpose`. Template 3 lists `ode_steps`, `offload` and
  `transpose` with the rest of the options.

## 0.2.0 - 2026-09-13

### Added

- **A song editor on the nodes that take style and lyrics.**
  `YuE2 Generate Song`, `YuE2 Plan` and `YuE2 Plan Batch` show an `Edit song...`
  button and a summary of the song where the two bare text boxes used to be. The
  button opens a window over the canvas, as tall as the screen: the style on top,
  the lyrics under it. Nothing is written to the node until Apply. Cancel and
  Escape ask before throwing edits away, and a click on the dimmed backdrop does
  not close the window at all.

  Writing for YuE2 means getting a format right -- a style line of
  comma-separated parts, section tags in square brackets -- and what a capital
  letter changes, where the tokenizer cuts a word, cannot be seen in a text box.
  The window is in English only; the Russian locale does not reach it yet.

- **The style line is built from parts.** A language from the ten the writer
  offers. A tempo on a 40-200 BPM slider, with a dot that blinks at the chosen
  tempo and a tick to leave the tempo out and let the model pick one; the dot
  stays still when the system asks for reduced motion. The voices. And every
  other part -- "staccato phrasing", "string section" -- in a list to add to,
  edit, reorder and trim, with suggestions as you type. The line the model will
  read is shown under all of it and can be edited directly: four rows that can be
  dragged taller, where Enter does not break the line and text pasted over
  several lines is joined with commas.

  A line the editor has not touched is not rewritten. Parts are joined again only
  after a change, because a different string is a different song even when it
  reads the same.

- **Several voices, and what naming them does not do.** Each voice is a row of
  its own, and together they go into the style line as one part joined with
  "and": "male rap vocals and female melodic vocals". A part is split back into
  voices only when every piece names a voice by itself, so "male and female duet"
  stays one voice and a genre such as "rap" is not mistaken for one.

  Naming two voices asks for both. It does not decide who sings where, and there
  is no per-section voice control because nothing that was tried made that work.
  Checked on twelve songs -- three seeds, each with four variants of the same two
  verses and two choruses -- with all four variants of one seed listened to. On
  that seed, with plain section tags the male voice never came in; with
  `[Verse - breathy female voice]` and `[Chorus - male rap vocal]`, with
  meaningless tags of the same length, and with the roles written into the style
  instead, it sang the second verse every time -- the same place whether the text
  asked for that, asked for the opposite, or said nothing at all. What moved the
  voice was the text changing, not what the text asked for. The hint under the
  list says as much.

- **Lyrics section by section.** Every section header is a coloured chip. One
  click steps it through Verse, Pre-Chorus, Chorus, Bridge, Outro and Intro, so
  the most common change -- verse to chorus and back -- is a click; a right-click
  lists all ten tags the writer uses. Lines and sections are added, duplicated,
  moved and deleted, and stanzas duplicated and deleted, from buttons on each row
  and from a right-click menu. A line moved past the edge of its section lands in
  the next one. Double-click a line to type into it, Enter starts the next;
  `Edit as text` switches to the plain text the model reads, and back.

- **Click a letter to flip its case, and see where the tokenizer really cuts.**
  A second click flips it back. The thin marks under the letters come from the
  real YuE2 tokenizer, run over the whole prompt the model reads rather than over
  the lyrics alone: Qwen's pre-tokenizer glues a closing bracket or a comma to the
  newline after it, so a line cut on its own disagrees with the same line in
  context at exactly its edges. Every line shows its token count, and the header
  shows the total.

  The window calls this what it is. A capital inside a word splits the word where
  you clicked, which changes what the model reads; it is not a stress mark, and
  like any change to the words it gives a different song on the same seed. See
  [Stress, and what capital letters really do](README.md#stress-and-what-capital-letters-really-do).

  Nothing is downloaded for it: the vocabulary is part of the YuE2 weights, and
  either the Comfy-Org checkpoint or the released files will do. Until the weights
  are on disk the editor works without the marks and says why, and it says so too
  when the lyrics hold characters the tokenizer normalises first (NFC), rather
  than drawing the marks under the wrong letters. Measured on the real
  vocabulary, no letter was cut in two in Russian, Chinese, Japanese, Korean or
  accented Latin samples; an emoji was, and is drawn with a dotted underline. The
  marks come from a new route, `POST /yue2/tokens`, so ComfyUI needs a restart
  after the pack is installed or updated before they appear.

- **The summary on the node.** Language, tempo and voice on the first row, the
  rest of the style under them, the sections as coloured tags with their line
  counts, and then the lyrics themselves, as many lines as the node has room for
  -- the summary grows with the node when it is resized. A click opens the
  editor. A style or lyrics arriving through a wire, from `YuE2 Write Song` for
  instance, is shown by the name of the node it comes from and is not edited
  here: the window says it is written there, and with both wired the button is
  switched off. While the node runs, ComfyUI's progress caption keeps to one line
  under the summary instead of taking half the node.

- Screenshots in both READMEs: `YuE2 Generate Song` with the editor's button
  and summary at the top, with the time the run took beside it; the editor
  window, in a new section that describes the editor; and `YuE2 Options` with
  every setting in view.

- **`offload` in YuE2 Options: only the half of the model a stage needs on the
  card, and the same song to the last byte.** YuE2-3B keeps two sets of weights
  in every layer -- one writes the score and the performance, the other turns
  them into audio -- and no stage uses both: 4.03 GiB for the first half, 2.63
  GiB for the second. `on` keeps only the half the running stage needs, and
  neither during the decode. `off` keeps both, as the pack always did. `auto`,
  the default, moves a half off only when the next stage would not fit beside
  it, judged from the free memory before each stage, so a card with room ends
  up holding the whole model and moving nothing.

  Measured on an RTX 5090: with the whole model on the card a 40-second song
  needed 7.55 GiB up to its decode, and with `on` 4.94 GiB for the whole run; a
  240-second song needed 14.96 GiB against 11.54 GiB, and the decode, which uses
  none of the backbone, 3.2 GiB. The moves cost a second or two a run. Under an
  8 GiB memory cap `auto` sang the 40-second song and `off` ran out of memory
  within a second; under 13 GiB `auto` sang the 240-second one. In every mode
  and under every cap the audio was identical to the last byte, because the
  weights are the same tensors wherever they are kept.

  The call is made before each stage rather than by running out of memory and
  trying again: on Windows the NVIDIA driver can put what does not fit into
  shared system memory, and a run then crawls instead of stopping. Where the
  driver does raise, `auto` runs the stage once more with only the needed half
  on the card -- a stage starts from its seed, so the result is the same -- and
  `off` names the setting to change. The weights waiting their turn sit in
  system RAM, up to 6.7 GiB of them.

### Changed

- **Style and lyrics are no longer two text boxes on those three nodes, and the
  workflow did not change with them.** The boxes are hidden and their sockets are
  drawn as ordinary inputs under `options`, so `YuE2 Write Song` is wired in as
  before and a wire still wins over the text. A workflow stores the same two
  strings in the same places. The button and the summary are never saved, and
  they sit after every other widget because ComfyUI matches saved values to
  widgets by position: anything placed before `style` would move every value
  after it. The example workflows and anything saved with 0.1.1 open unchanged,
  and a workflow saved with the editor opens on a machine without it.

- **The backbone loads with its halves on the CPU, and the decode leaves it off
  the card.** Loading used to put all 6.8 GiB on the card at once, before any
  stage could decide anything; now only the 0.10 GiB the stages share goes
  there, and each half follows when a stage asks for it. The decode used to move
  the backbone off only when memory was short and then copy it straight back;
  now whatever it moves stays off until a stage needs it, so a run that unloads
  the model afterwards never pays for the trip back.

- **The VRAM figures in the README were measured again, per mode**, replacing
  7.1 GiB for a short song and 11 GiB for three and a half minutes.

## 0.1.1 - 2026-09-13

First public release.

- **`YuE2 Generate Song`**: a style line, tagged lyrics and a seed in; 48 kHz
  stereo audio and the ABC score the model wrote on the way out. No model picker
  and no paths -- the weights are found wherever the machine already keeps them.
  Progress is shown per stage on the node, and Cancel stops a run in under a
  second.
- **The weights are fetched on first use**, resumably, into ComfyUI's own model
  folders: Comfy-Org's single 7.26 GB checkpoint by default -- the file ComfyUI's
  own YuE2 nodes read -- or the three files m-a-p released, checked against the
  checksums published with them. `quantization` set to `int8` fetches the 3.69 GB
  build, which saves the download and not the VRAM. `download` set to `off`
  fetches nothing and names every missing file with its link and its folder.
- **Files already on the machine are used where they lie**, from every model
  folder ComfyUI knows and from the Hugging Face cache, and are recognised by what
  is inside them rather than by their names.
- **The same seed with the same settings gives the same song, byte for byte.**
  The `cudnn` attention kernel is about 17 percent faster and not reproducible,
  so it is an opt-in.
- **`YuE2 Options`** for everything the main node does not ask about: `cot`,
  `cfg_scale`, the length ceiling `max_seconds` -- worked out from the lyrics when
  left at 0 -- the `standard` or `legacy` decoder, the device,
  `keep_model_loaded`, where the weights come from, and sampling for both stages.
- **`YuE2 Write Song`**: one line about the song in, a style line and tagged
  lyrics out, in one to six seconds on a 4B model. It runs a GGUF the machine
  already has -- in ComfyUI's model folders, the Hugging Face cache or Ollama's
  store -- and downloads a 2.55 GB one only when there is none, through
  `llama-cpp-python` when that is installed and through about 32 MB of official
  llama.cpp binaries when it is not. `length` asks for 8, 16, 24 or 32 sung
  lines.
- **Staged nodes under `YuE2/Advanced`**: `YuE2 Plan`, `YuE2 Render Plan`,
  `YuE2 Decode Latents`, `YuE2 Plan Batch` and `YuE2 Select Plan`. The score can
  be read and edited before anything is sung. An untouched plan renders the song
  `YuE2 Generate Song` makes, byte for byte, and four scores cost 8.8 s against
  35.7 s for four songs on an RTX 5090.
- **Six example workflows** in ComfyUI's template browser, each with a card and a
  Read me first note.
- **A Russian locale** for the node descriptions and input tooltips.
