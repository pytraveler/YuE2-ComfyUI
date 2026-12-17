"""Bring an existing recording into song memory without running the YuE2 backbone."""

from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple

from . import checkpoints, devices, edits, paths, songs
from .constants import CATEGORY, OPTIONS_TYPE, SAMPLE_RATE
from .progress import Band, NodeProgress, interrupted, refuse, translate_interrupt
from .staged import resolve

ORIGIN = "YuE2 Import Audio"
PAIR_REPO = "Mothersuperior/yue2-mothersuperior-realaudio-tokenizer-v4"
PAIR_REV = "e2e63d859f3af879baf1b4d4e9f22d1eeda6fde5"


class Weight(NamedTuple):
    repo: str
    revision: str
    folder: str
    name: str
    size: int
    sha256: str


MERT = Weight("m-a-p/MERT-v2-FullSong", "ef3b0e441d17b9f6ecd3b031d8d6d2d8f25fc683",
              "MERT-v2-FullSong", "model.safetensors", 2529812848,
              "e6dd2ab187d6dd62b6521cd7d8f932e237acf0c5757745a7232082e28391350d")
HEAD = Weight(PAIR_REPO, PAIR_REV, "YuE2-RealAudio", "tokenizer_head_joint_v9.safetensors", 171278808,
              "06440f25605c6c12c4e517ef033d7b70b8d9e961b3b06aa3848b1f8028fd7eb8")
ADAPTER = Weight(PAIR_REPO, PAIR_REV, "YuE2", "nar_lora_joint_v9_comfyui.safetensors", 107518800,
                 "cd2bf0d3ce4bf68697daa016671da7d70e34e2f5545617ab9094c96b14a581db")


def _weight(spec, roots, destination, settings, progress):
    """Reuse a verified file. Never replace an unrelated file with the same name."""
    from . import download
    from .lora import catalogue

    target = Path(destination) / spec.folder / spec.name
    candidates = [Path(root) / spec.folder / spec.name for root in roots]
    candidates += [Path(root) / spec.name for root in roots]
    for path in candidates + [target]:
        if path.is_file() and path.stat().st_size == spec.size and catalogue.identity(str(path)) == spec.sha256:
            return path
    if target.exists():
        raise ValueError("Incorrect size or SHA-256 for {}. Move it aside or install the original file.".format(target))
    if settings.get("download") == "off":
        raise FileNotFoundError("Place https://huggingface.co/{}/resolve/{}/{} at {} or enable downloads "
                                "in YuE2 Options.".format(spec.repo, spec.revision, spec.name, target))
    download.fetch(spec.repo, {spec.name: str(target)}, "Downloading " + spec.name, progress,
                   revision=spec.revision, sizes={spec.name: spec.size})
    if target.stat().st_size != spec.size or catalogue.identity(str(target)) != spec.sha256:
        raise ValueError("The downloaded file failed SHA-256 verification: " + str(target))
    return target


def weights(settings, progress):
    """Keep the matched NAR adapter in the normal ComfyUI LoRA catalogue."""
    from .lora import catalogue, node

    roots = paths.sheetsage_roots()
    mert = _weight(MERT, roots + [Path(root) / "audio_encoders" for root in roots],
                   paths.audio_encoders_root(), settings, Band(progress, 0, .85))
    head = _weight(HEAD, paths.search_roots(), paths.models_root(), settings, Band(progress, .85, .95))
    existing = next((entry for entry in catalogue.entries() if Path(entry.name).name == ADAPTER.name
                     and catalogue.identity(entry.path) == ADAPTER.sha256), None)
    if existing is None:
        _weight(ADAPTER, [], paths.lora_download_root(), settings, Band(progress, .95, 1))
    name = existing.name if existing else ADAPTER.folder + "/" + ADAPTER.name
    rows = node.picked(json.dumps([{"name": name, "ar": 0, "nar": 1}]))
    if not rows or rows[0]["sha256"] != ADAPTER.sha256 or rows[0]["nar"] != 1:
        raise ValueError("The LoRA catalogue has a different adapter named " + name)
    settings["loras"] = rows
    settings["import_adapter"] = ADAPTER.sha256
    return mert, head


def encoder_source(files, settings, progress):
    """RS weights only decode. Read the matching YuE2 encoder separately when needed."""
    from . import discovery, download, loader, placement, repack
    from .constants import RS_DECODERS

    if files.repack:
        header = loader.read_header(files.repack)
        layers = repack.layer_count(header)
        if layers != placement.LAYERS:
            raise ValueError("Import Audio uses the v9 NAR adapter for YuE2-3B (28 layers). "
                             "This checkpoint has {} layers. Select YuE2-3B in YuE2 Options.".format(layers))
        if any(key.startswith("vae.encoder.") for key in header):
            return files.repack, "vae.encoder."
    elif settings["vae"] not in RS_DECODERS and files.vae:
        if any(key.startswith("encoder.") for key in loader.read_header(files.vae)):
            return files.vae, "encoder."
    roots = paths.search_roots()
    found = discovery._layout_pass(roots, "standard")
    if not found["vae"]:
        discovery._sweep(roots, found, "standard")
    if not found["vae"] and settings["download"] != "off":
        download.fetch_decoder("standard", progress)
        found = discovery._layout_pass(paths.search_roots(), "standard")
    if not found["vae"] or not any(k.startswith("encoder.") for k in loader.read_header(found["vae"])):
        raise ValueError("Import Audio needs the encoder in the full m-a-p/YuE2-Vae or a YuE2-3B repack.")
    return found["vae"], "encoder."


def prompts(files, style, lyrics, score, settings, frames):
    from . import loader, repack
    from .vendor.yue2.protocol import CONTEXT, SongRequest, negative_prefix, token_prefixes

    tokenizer = loader.load_tokenizer(repack.merges_for(files.repack) if files.repack else files.merges)
    request = SongRequest(style=style, lyrics=lyrics, cot=settings["cot"], seed=0,
                          cfg_scale=float(settings["cfg_scale"]) or None)
    ids = tokenizer.encode(score) if score else None
    prefix = token_prefixes(request, tokenizer, ids)
    negative = negative_prefix(request, tokenizer, ids) if request.guidance != 1 else None
    if max(len(prefix), len(negative or [])) + frames + 3 > CONTEXT:
        raise ValueError("This score, text and recording exceed YuE2's context. Import a shorter section.")
    return prefix, negative


def _previous(wave, style, lyrics, score, settings):
    """A PCM key can belong to a generated song, an existing edit or an alias."""
    song = songs.recall(wave, SAMPLE_RATE)
    if song is None:
        return None
    if (song.origin == ORIGIN and song.style == style and song.lyrics == lyrics and song.score == score
            and all(song.settings.get(k) == settings[k] for k in
                    ("checkpoint", "vae", "quantization", "cfg_scale", "ode_steps", "temperature",
                     "top_p", "top_k", "repetition_penalty"))):
        return song
    raise ValueError("This audio already belongs to a song in Saved songs. The existing song was kept. "
                     "Open it in Edit Track or remove the old import before importing different settings.")


class YuE2ImportAudio:
    DESCRIPTION = (
        "Prepare one 1-360 second recording for Edit Track with YuE2-3B. The output keeps the original "
        "audio at 48 kHz stereo. Retake by seconds or connect a YuE2 Transcribe score to edit bars. "
        "Downloads MERT and the v9 tokenizer and NAR adapter on first use (2.8 GB, CC BY-NC 4.0)."
    )
    CATEGORY = CATEGORY
    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    FUNCTION = "import_audio"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"audio": ("AUDIO", {"tooltip": "One mono or stereo recording from Load Audio."})},
            "optional": {
                "options": (OPTIONS_TYPE, {"tooltip": "Choose a 28-layer YuE2-3B checkpoint and decoder."}),
                "score_abc": ("STRING", {"forceInput": True, "tooltip": "Optional score from YuE2 Transcribe."}),
                "style": ("STRING", {"multiline": True, "default": "", "placeholder": "Style (optional)",
                                    "tooltip": "Describe the original sound."}),
                "lyrics": ("STRING", {"multiline": True, "default": "", "placeholder": "Lyrics (optional)",
                                     "tooltip": "Original words, if known."}),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    def import_audio(self, audio, options=None, score_abc="", style="", lyrics="", unique_id=None):
        import torch
        from . import download

        progress = NodeProgress(unique_id, title=ORIGIN)
        try:
            with torch.inference_mode():
                result = self._run(audio, resolve(options), edits.read(score_abc).score,
                                   style.strip(), lyrics.strip(), progress)
        except InterruptedError:
            translate_interrupt()
            raise
        except (ValueError, FileNotFoundError, download.DownloadError) as error:
            refuse(unique_id, str(error))
        progress.finish("Recording ready for Edit Track")
        return (result,)

    def _run(self, audio, settings, score, style, lyrics, progress):
        from . import audio_encoding as encode, download, loader, notation, phrasing
        from .sheetsage import runtime

        wave = encode.recording(audio)
        frames = (wave.shape[-1] + encode.SHORTFALL) // encode.HOP
        if score:
            laid = phrasing.lay(score, lyrics)
            score = laid.score if laid is not None else score
            notation.read(score)
        settings["cot"] = ("melody" if edits.chordless(score) else "full") if score else "off"
        settings.update(vocals_only=False, transpose=0)
        output = {"waveform": wave, "sample_rate": SAMPLE_RATE}
        previous = _previous(wave, style, lyrics, score, settings)
        if previous is not None:
            from .lora import catalogue

            checkpoints.pinned(previous.settings)
            for row in previous.settings.get("loras", ()):
                if not catalogue.is_held(row["path"]) or catalogue.identity(row["path"]) != ADAPTER.sha256:
                    raise ValueError("Restore the v9 NAR adapter for this import in " + row["path"])
            return output
        try:
            settings["device"] = devices.validate(settings["device"])
        except RuntimeError as error:
            raise ValueError(str(error)) from error
        device = devices.resolve(settings["device"])
        files = download.ensure(settings, Band(progress, 0, .08))
        checkpoints.remember(settings, files)
        path, prefix = encoder_source(files, settings, Band(progress, .08, .1))
        positive, negative = prompts(files, style, lyrics, score, settings, frames)
        mert, head = weights(settings, Band(progress, .1, .2))
        room = 3 * 1024 ** 3
        if device.type == "cuda" and runtime._free_bytes(device) < room:
            runtime.unload()
            if devices.shares_comfy_device(settings["device"]):
                runtime._make_room(device, room)
            elif runtime._free_bytes(device) < room:
                loader.unload()
        try:
            x = encode.features(mert, wave, frames, device, Band(progress, .2, .5))
            codes = encode.tokens(head, x, device, Band(progress, .5, .65))
            latents = encode.latents(path, prefix, wave, frames, device, settings["low_vram"],
                                     Band(progress, .65, .98))
        finally:
            if device.type == "cuda":
                loader._empty_cache()
        if interrupted():
            raise InterruptedError("Audio import cancelled")
        peaks, body = songs.strip(wave)
        song = songs.made(ORIGIN, style, lyrics, 0, settings, score, positive, negative, codes,
                          [[0, 0, frames]], latents, SAMPLE_RATE, 2, wave.shape[-1], peaks=peaks, body=body)
        songs.remember(wave, SAMPLE_RATE, song, mixed=True, only_new=True)
        return output
