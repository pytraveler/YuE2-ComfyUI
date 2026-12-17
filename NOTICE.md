# Licenses and provenance

This pack carries eleven kinds of material under their own terms.

## The pack's own code

Apache-2.0. See LICENSE.

`yue2_comfy/gguf_meta.py`, `yue2_comfy/chat_template.py`,
`yue2_comfy/progress.py`, `yue2_comfy/llamacpp.py`, `yue2_comfy/child.py` and
`yue2_comfy/cli.py` were written for
[MiniMax-H3-Prompt-Rewriter-ComfyUI](https://github.com/pytraveler/MiniMax-H3-Prompt-Rewriter-ComfyUI)
by the same author and carried over. Same licence, same terms.

`yue2_comfy/sheetsage/` and `yue2_comfy/asr/` are this pack's own
implementations of SheetSage2 and Qwen3-ASR, under the same terms. ComfyUI's
SheetSage2 code is GPL-3.0 and m-a-p's reference code carries no licence, so
neither is copied here; the transcriptions are checked against ComfyUI master's
instead, and match it to the byte on the pack's own songs apart from the names
of keys and chords. Those follow the key the way m-a-p's SheetSage2 has named
them since 2026-09-21, a rule written here from its description and checked
against the names their tests expect, not copied. The speech model's
log-mel front end follows the arithmetic of OpenAI's Whisper (MIT) and of
Hugging Face's feature extractor (Apache-2.0), as Qwen3-ASR's own release does.

`yue2_comfy/whisper/` is this pack's own implementation of Whisper large-v3
turbo, under the same terms. Its long-form decoding -- thirty seconds at a
time, the timestamp rules, the fall back to higher temperatures -- follows
OpenAI's Whisper (MIT) and the Whisper generation of Hugging Face transformers
(Apache-2.0) as they behave, and was checked against transformers 5.8: every
window both decoded greedily from the same point gave the same tokens. It is
written here, not copied from either.

`yue2_comfy/vocals/` is this pack's own implementation of Mel-Band RoFormer
(Wang, Lu and Won, 2023), under the same terms. Its shapes and arithmetic follow
[lucidrains/BS-RoFormer](https://github.com/lucidrains/BS-RoFormer) at commit
`93a07dd` (Copyright (c) 2023 Phil Wang, MIT), the implementation the vocal
model was trained with, and its output was checked against that code to the
last bit in float32; nothing of it is copied. The mel band plan follows the
arithmetic of librosa's `filters.mel` (ISC), the rotary positions that of
rotary-embedding-torch (MIT), and the chunking the settings published with the
model: eight-second windows overlapping by half.

## SheetSage2-Refined

The inference code in `yue2_comfy/vendor/sheetsage2_refined` is adapted from
[anime-song/SheetSage2-Refined](https://github.com/anime-song/SheetSage2-Refined)
0.5.2, copyright (c) 2026 anime-song, MIT. The license is in that directory.
The [optional weights](https://huggingface.co/anime-song/SheetSage2-Refined)
are CC BY-NC 4.0, downloaded separately.

## Vendored YuE2 code

`yue2_comfy/vendor/yue2/` is a verbatim copy of part of
[multimodal-art-projection/YuE](https://github.com/multimodal-art-projection/YuE),
Apache-2.0, from `src/yue2/`. It is not modified. See
`yue2_comfy/vendor/README.md` for the file list and the reason each omitted file
was left out.

`yue2_comfy/vendor/yue2_music/abc_tools.py` is a verbatim copy of
`skills/yue2-music/scripts/abc_tools.py` from the same repository, which ships
that skill with its own copy of the same Apache-2.0 licence. It reads the ABC
scores that `transpose` moves, and it is not modified either.

`yue2_comfy/notation.py`, the score editor's reader and writer, uses the same
file as the judge of what every token of a score means.

The VAE implementation inside that code is itself derived from
stable-audio-tools (Copyright (c) 2023 Stability AI, MIT) and from BigVGAN's
SnakeBeta (Copyright (c) 2022 NVIDIA CORPORATION, MIT). Those notices travel
with the model repository and are reproduced in the upstream
`THIRD_PARTY_NOTICES.md`.

## Vendored VAE-RS code

`yue2_comfy/vendor/vae_rs/yue2_vae_rs.py` is carried verbatim from
[goldhub/YuE2-RS-Finetunes](https://huggingface.co/goldhub/YuE2-RS-Finetunes),
revision `51df2593317e9b132161f3e5a5c7fa62674c22ce`, `VAE-RS/kit/`.
Copyright 2026 Ruach Studio and Viktor Zhuromskyy. The code is Apache-2.0;
its LICENSE and NOTICE are included beside it. SnakeBeta and Oobleck follow
stable-audio-tools (Stability AI, MIT) and BigVGAN (NVIDIA, MIT), whose notices
are included in `yue2_comfy/vendor/vae_rs/licenses/`.

The U1 + D256 loader in the same folder, `yue2_vae_rs256.py`, comes from
[Ruach Studio](https://huggingface.co/goldhub/YuE2-VAE-RS-x3/tree/bbe142eb29d7de26b1a9a713dfa723822fdfc6c4/VAE-RS/kit)
under Apache-2.0. This pack changes the x3 import to a relative import.
The optional x3, U1 and D256 weights are CC BY-NC 4.0. They are downloaded
separately and are not redistributed here.

## The example style lines

**No licence.** YuE2's demo site carries none, as its reference code does not.

`web/js/yue2_styles.js` holds twenty-eight style prompts and seventy genre
names copied from [YuE2's demo site](https://map-yue2.github.io/): ten of the
prompts from its Cover & Editing pages, eighteen from its Genre Explorer, each
one the line that was really sent to the model for the song on that page, and
the genre names the gallery's own. They are short factual descriptions of a
sound, copied word for word rather than paraphrased, so that this pack's editor
can show what the model was actually asked for. Nothing else from the site is
carried here: no audio, no scores, no lyrics. The file is written from a local
copy of the site by a tool that refuses any line it cannot reproduce exactly.

## The preview piano

**CC-BY 3.0.**
[Salamander Grand Piano V3](https://freepats.zenvoid.org/Piano/acoustic-grand-piano.html),
by Alexander Holm: a Yamaha C5 recorded in sixteen velocity layers and
published by FreePats under the Creative Commons Attribution 3.0 license.

`web/js/piano/` holds thirty of those recordings -- the loudest of the sixteen
layers, one sound every three semitones from A0 to C8 -- each cut to three
seconds, mixed down to one channel and re-encoded as Ogg Vorbis, which is what
the score editor plays when Play is pressed. Nothing else from the package is
carried here: no other velocity layer, no hammer noise, no string resonance.
The copies are made by a tool from the original FreePats release rather than
from a mirror.

## abcjs

**MIT.** Copyright (c) 2009-2026 Paul Rosen and Gregory Dyke.

`web/js/vendor/abcjs-basic-min.cjs` is `dist/abcjs-basic-min.js` from the npm
package [abcjs](https://github.com/paulrosen/abcjs) 6.7.0, unmodified, with its
licence beside it in `web/js/vendor/abcjs-LICENSE.md`. The score editor uses it
to draw a score as sheet music. Why the file does not end in `.js` is written
in `web/js/vendor/README.md`.

## The model weights

**Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0).**

The YuE2-3B, YuE2-Vae and YuE2-Vae-legacy checkpoints are non-commercial. This
pack downloads them but does not redistribute them, and it does not relicense
them. If you intend to use the output commercially, read the model license at
https://huggingface.co/m-a-p/YuE2-3B before you do.

SheetSage2's weights are under the same CC BY-NC 4.0. `YuE2 Transcribe`
downloads them as `sheetsage2_bf16.safetensors` from
[Comfy-Org/YuE2](https://huggingface.co/Comfy-Org/YuE2), a single-file repack of
[m-a-p/SheetSage2](https://huggingface.co/m-a-p/SheetSage2), and likewise does
not redistribute them.

`qwen.tiktoken` is deliberately not shipped inside this pack for the same
reason: it comes from the same non-commercially licensed repository, and the
pack stays permissively licensed.

## The writer's language model

**Apache-2.0**, and nothing to do with the terms above.

`YuE2 Write Song` runs a separate instruction-following model to write the
style line and the lyrics. It uses whichever GGUF is already in your ComfyUI
model folders; when there is none it downloads `Qwen3.5-4B-Q4_K_M.gguf` from
[unsloth/Qwen3.5-4B-GGUF](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF), a
quantisation of Alibaba's Qwen3.5-4B. As with the YuE2 weights, this pack
downloads it and does not redistribute it.

A model you supply yourself carries whatever licence it came with, which this
pack neither reads nor enforces.

## The speech model

**Apache-2.0.**

With `lyrics_auto_recognition` on, `YuE2 Transcribe` recognises the sung words
with Qwen3-ASR-1.7B from
[Qwen/Qwen3-ASR-1.7B-hf](https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf), which
it downloads on first use and does not redistribute. The pack runs it with its
own code rather than with Qwen's package or transformers.

`YuE2 Edit Track` uses the same model to hear the takes it sings, and finds
where each line of a song is sung with Qwen3-ForcedAligner-0.6B from
[Qwen/Qwen3-ForcedAligner-0.6B](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B),
also Apache-2.0, downloaded on first use and not redistributed. It runs on the
same code of the pack's own, `yue2_comfy/asr/aligner.py`, and reads words with
the speech model's tokenizer, which is the same one.

## The second hearing

**MIT.**

With `second_hearing` on, `YuE2 Transcribe` hears the words a second time with
OpenAI's Whisper large-v3 turbo from
[openai/whisper-large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo):
the weights, `tokenizer.json` and `generation_config.json`, downloaded on first
use and not redistributed. A copy already on the machine is used where it lies.
The pack runs it with its own code, `yue2_comfy/whisper/`, rather than with
OpenAI's package or transformers.

## The voice separator

**MIT.**

With `vocals_only` on, and in `YuE2 Vocals Only`, the voice is separated with
Kimberley Jensen's Mel-Band RoFormer vocal model from
[KimberleyJSN/melbandroformer](https://huggingface.co/KimberleyJSN/melbandroformer),
which the pack downloads on first use, pinned to one revision, and does not
redistribute. A conversion of the same weights already on the machine, such as
kijai's `MelBandRoformer_fp16.safetensors`, is used in its place; that file is
the user's own and carries whatever terms it came with.

## Import Audio

The [MERT-v2-FullSong](https://huggingface.co/m-a-p/MERT-v2-FullSong) weights
by m-a-p and the [v9 tokenizer head and NAR adapter](https://huggingface.co/Mothersuperior/yue2-mothersuperior-realaudio-tokenizer-v4)
by Mothersuperior are licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
They are downloaded separately on first use. Neither the weights nor the
upstream training scripts are included in this package.

## The llama.cpp binaries

**MIT.** Copyright (c) 2023-2024 The ggml authors.

When `llama-cpp-python` is not installed, `YuE2 Write Song` downloads an
official release archive of [llama.cpp](https://github.com/ggml-org/llama.cpp)
and runs the writer model through it. Nothing from that archive is redistributed
here: the pack fetches it from the upstream release page at run time, pinned to
one tag, and unpacks it into ComfyUI's user folder. An llama.cpp you built or
installed yourself is used as it is and nothing is downloaded at all.
