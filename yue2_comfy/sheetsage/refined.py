"""SheetSage2-Refined 0.5.2 and its optional independent bar tracker."""

from __future__ import annotations

import bisect
import hashlib
from contextlib import nullcontext
from pathlib import Path

from .. import download, paths
from . import abc_rebuild, events, runtime

MODELS = ("SheetSage2", "SheetSage2 Refined", "SheetSage2 Refined + HeadBeats")
REPO = "anime-song/SheetSage2-Refined"
REVISION = "5e9c494941b8c0bb322d9f17f365a6f886d5e562"
DIRECTORY = "sheetsage2_refined"
CONFIG_HASH = "76ea34f7fd5d12e74a2d0ecb9dc1042afbdc8ecca0988dcd9314c92067620bed"
BEAT_HEAD = "heads/beat-v7u.safetensors"
FILES = {
    "config.json": 2260,
    "sheetsage2/model.safetensors": 2708194940,
    "decoder.safetensors": 178121648,
    "bar_features.safetensors": 90280,
    "heads/bar-v5-f0.safetensors": 7965112,
    "heads/bar-v5-f1.safetensors": 7965112,
    "heads/chord-detail-c3.safetensors": 34995676,
    "heads/chord-v1.safetensors": 7858404,
    "heads/multi-v2.safetensors": 7901828,
}


def complete(folder, files):
    """Check all components, including the config that names files to open."""
    try:
        for name, size in files.items():
            path = folder / name
            if name == "config.json":
                if path.stat().st_size > 8192:
                    return False
                if hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != CONFIG_HASH:
                    return False
            elif not path.is_file() or path.stat().st_size != size:
                return False
    except OSError:
        return False
    return True


def weights(hybrid, settings, progress):
    """Use a complete local release or fetch only the parts this mode needs."""
    files = dict(FILES)
    if hybrid:
        files[BEAT_HEAD] = 7974664
    for root in paths.sheetsage_roots():
        for base in (Path(root), Path(root) / "audio_encoders"):
            folder = base / DIRECTORY
            if complete(folder, files):
                return folder, tuple(runtime.stamp(folder / name) for name in files)
    folder = Path(paths.audio_encoders_root()) / DIRECTORY
    if settings.get("download") == "off":
        raise FileNotFoundError("Copy the files from https://huggingface.co/{}/tree/{} into {} "
                                "or enable downloads in YuE2 Options.".format(REPO, REVISION, folder))
    download.fetch(REPO, {name: str(folder / name) for name in files}, "Downloading SheetSage2 Refined",
                   progress, revision=REVISION, sizes=files)
    if not complete(folder, files):
        raise download.DownloadError("Incomplete SheetSage2 Refined 0.5.2 or incompatible config in " + str(folder))
    return folder, tuple(runtime.stamp(folder / name) for name in files)


def apply_grid(song, grid):
    """Replace only the rhythm, retaining the decoder's original note times."""
    times = grid["beats"]
    if len(times) < 2 or not grid["bars"]:
        raise ValueError("HeadBeats could not locate a bar in this recording")
    for event in song:
        event["values"].pop("rhythm", None)
    for bar in grid["bars"]:
        first = bisect.bisect_left(times, bar["start"] - 0.00005)
        count, unit = bar["beats"], bar["unit"]
        for index, moment in enumerate(times[first:first + count]):
            rhythm = {"meter": [count, unit], "eighth_position": index * 8 / unit}
            song.append({"time": moment, "values": {"rhythm": rhythm}})
    song.sort(key=lambda event: event["time"])


def adapt(song):
    """Fit detailed chords and a misnumbered pickup to the YuE2 score dialect."""
    simplified = 0
    for event in song:
        values = event["values"]
        chord = values.get("chord", "N")
        if ":" not in chord:
            continue
        root, descriptor = chord.split(":", 1)
        quality, slash, bass = descriptor.partition("/")
        if quality not in abc_rebuild.QUALITY_TEXT:
            base = quality.partition("(")[0]
            if base == "5":
                base = "maj"
            values["chord"] = root + ":" + base + slash + bass
            simplified += 1
    try:
        events.beats(song)
    except ValueError:
        rhythms = [e["values"]["rhythm"] for e in song if "rhythm" in e["values"]]
        first = next((i for i, r in enumerate(rhythms) if r.get("eighth_position") == 0), None)
        count, unit = rhythms[0].get("meter", (0, 0))
        if not first or first != count or unit not in (2, 4, 8):
            raise
        for index, rhythm in enumerate(rhythms[:first]):
            rhythm["eighth_position"] = index * 8 / unit
        events.beats(song)
    return simplified


def load(folder, device, hybrid):
    """Share one encoder between the decoder and the beat head."""
    from ..vendor.sheetsage2_refined import SheetSage2Refined

    if hybrid:
        try:
            from ..vendor.sheetsage2_refined.beats import HeadBeats
        except ImportError as error:
            raise ValueError("HeadBeats needs Numba. Install this pack's requirements in ComfyUI's Python "
                             "and restart ComfyUI ({})".format(error)) from error
    pipeline = SheetSage2Refined.load(folder, device=device)
    tracker = None
    if hybrid:
        from ..vendor.sheetsage2_refined.heads import load_head

        tracker = HeadBeats(pipeline.model.encoder, load_head(folder / BEAT_HEAD, device), device)
    return pipeline, tracker


def transcribe(track, recording, settings, device, selection, length, progress, cancelled):
    """Run the decoder outside Comfy's inference context so parameters have version counters."""
    import torch
    from .model import mono_24k

    if track["seconds"] <= 0:
        raise ValueError("The recording is empty")
    hybrid = selection == MODELS[2]
    folder, stamp = weights(hybrid, settings, progress)
    key = (selection, recording, stamp, length)
    cached = runtime.remembered(key)
    if cached is not None:
        progress.text("Reusing " + selection, force=True)
        return cached
    context = torch.cuda.device(device) if device.type == "cuda" else nullcontext()
    with runtime.model_lock, context, torch.inference_mode(False), torch.no_grad():
        identity = (selection, stamp, str(device))
        pipeline, tracker = runtime.acquire_model(identity, device, selection, progress,
                                                  lambda: load(folder, device, hybrid), 6 * 1024 ** 3)
        wave = mono_24k(track["samples"], track["rate"])
        if len(wave) < 24000:
            wave = torch.nn.functional.pad(wave, (0, 24000 - len(wave)))
        progress.text("Transcribing with SheetSage2 Refined", force=True)
        try:
            song = pipeline.transcribe([wave], batch_size=1, window_seconds=length, cancelled=cancelled)[0]
        except Exception:
            pipeline.model._batch_decoder = None
            raise
        if tracker is not None:
            progress.text("Finding bars with HeadBeats", force=True)
            grid = tracker.track_probabilities(tracker.probabilities(wave))
            apply_grid(song, grid)
        if cancelled():
            raise InterruptedError()
        result = {"events": song, "seconds": track["seconds"], "simplified": adapt(song)}
        runtime.remember(key, result)
        return result
