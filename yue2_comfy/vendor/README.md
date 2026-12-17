# Vendored upstream code

## sheetsage2_refined/

Inference modules from https://github.com/anime-song/SheetSage2-Refined
at edb9e7562be134aac92d1eadf5bfe868453d9386, version 0.5.2 (MIT, see
sheetsage2_refined/LICENSE). Local changes to transcribe.py add a cancellation
callback and a configurable window length for the one-minute option.
bar_tracker.py keeps the Numba kernel in memory because the import name
of a custom node changes between standalone Python and ComfyUI.

## yue2/

`yue2/` is a verbatim copy of `src/yue2/` from
https://github.com/multimodal-art-projection/YuE (Apache-2.0), version 0.1.6.

Keeping it unmodified is the point: updating means copying the new files over,
and every diff stays about what upstream changed.

## What is here

    protocol.py          prompting, sampling defaults, token layout
    modeling_yue2.py     the AR/NAR mixture-of-transformers backbone
    modeling_vae.py      the Oobleck VAE that turns latents into audio
    tokenization_yue2.py the text and score BPE
    sampling.py          the autoregressive decode loop
    nar.py               acoustic flow matching
    cuda_graph.py        pure-PyTorch CUDA graph decode

## What is not, and why

    cli.py          command line entry point; not used, and its example lyrics
                    are the only other file with non-ASCII content
    fast.py         the vLLM backend; fcntl, os.killpg and SIGKILL are POSIX
                    only and this pack does not offer that backend
    pipeline.py     YuE2Pipeline; it sets six torch globals process-wide, which
                    inside ComfyUI would degrade every other model until
                    restart. This pack orchestrates the four stages itself and
                    scopes those flags.
    storage.py      HF resolution and artifact hashing; this pack does its own
    progress.py     stderr progress; replaced by the ComfyUI node progress
    quantization.py opt-in FP8; not offered

`tokenization_yue2.py` imports `storage` inside `from_pretrained`, which this
pack never calls.

## yue2_music/

`yue2_music/abc_tools.py` is a verbatim copy of
`skills/yue2-music/scripts/abc_tools.py` from the same repository and version,
which ships the skill with its own copy of the same Apache-2.0 licence. It is
upstream's reader for the two-voice ABC dialect the model writes, and
`yue2_comfy/transpose.py` leans on it twice: to read a score before moving it,
and to read the moved score back and compare it with the original note by note.
Taking upstream's reader rather than writing a second one leaves the dialect's
conventions -- an accidental carrying to every octave of its letter until the
barline, among them -- for upstream to get right. Its command line entry point
is never called.

`yue2_music/__init__.py` is this pack's own and only makes the folder a package.

## vae_rs/

`vae_rs/yue2_vae_rs.py`, LICENSE and NOTICE are copied verbatim from
`goldhub/YuE2-RS-Finetunes`, revision
`51df2593317e9b132161f3e5a5c7fa62674c22ce`, `VAE-RS/kit/` on Hugging Face.
The module's SHA256 is
`b7fd8baeddbe1f8c5dd9940cc071d9e4dd4a0f137ef695cb8f301396ecfb21a1`.
Copyright 2026 Ruach Studio and Viktor Zhuromskyy; Apache-2.0.
Only the explicitly selected VAE-RS variants import it.
The two MIT notices in `vae_rs/licenses/` are copied from
`m-a-p/YuE2-Vae/licenses/`.

The 256 chain loader in `vae_rs/yue2_vae_rs256.py` is version 1.0.0 from
`goldhub/YuE2-VAE-RS-x3`, revision
`bbe142eb29d7de26b1a9a713dfa723822fdfc6c4`, `VAE-RS/kit/`, Apache-2.0.
Upstream SHA256 is
`d02b6a1d8e224ef7d17b521ddaf6b163de4753eaa09e23157e8a47636bfa3545`.
Only the import of `yue2_vae_rs` is package-relative here. The x3 module
in this kit matches the one above byte for byte.

## The ASCII rule does not apply here

This project's own source is ASCII only. `modeling_yue2.py` contains 833
characters above U+007E -- section banners drawn with U+2500 and U+2550, a few
dashes and arrows, all in comments -- and `abc_tools.py` one, an en dash in an
error message. Scrubbing them would mean maintaining a fork and making every
future upstream diff noisy, for no runtime benefit. The ASCII check skips this
directory.
