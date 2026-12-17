"""Optional Ruach Studio decoders, outside the standard and legacy paths.

The vendored module keeps its architecture config as a dict. An adapter adds
the small runtime config the pack's existing decode and edit code reads;
neither the old decoder nor its boundary calculations need to change.
"""

from __future__ import annotations

import functools
import hashlib
import os
from types import SimpleNamespace

from . import paths
from .constants import (
    RS_CHAIN, VAE_RS_DIRNAME, VAE_RS_REPO, VAE_RS_REVISION, VAE_RS_VARIANTS,
)

U1 = "YuE2-VAE-RS-U1_v1_165K.safetensors"
D256 = "YuE2-VAE-RS-D256_v1_60K.safetensors"
CHAIN_FILES = {
    U1: (39327328, "fd84d3124839382df02ff4c6c84624b9db35e1e52a5c6e95ebe3166ffdfce841"),
    D256: (813032752, "34ce31a4873d67a11454f9cb6e2f383572c6087a90d1aa81b2db3877544b1420"),
}


def companion(path):
    """The saved decoder path is D256. Its U1 must be in the same folder."""
    return os.path.join(os.path.dirname(path), U1)


def stamp(path, variant, identity):
    """Keep the one-file stamp stable and pin both members of a chain."""
    if variant != RS_CHAIN:
        return identity(path)
    return [identity(path), identity(companion(path))]


SIGNATURES = {
    "conv1.parametrizations.weight.original1": [2048, 64, 7],
    "pre.2.conv1.parametrizations.weight.original1": [2048, 2048, 7],
    "blocks.5.units.5.conv1.parametrizations.weight.original1": [64, 64, 7],
    "conv2.parametrizations.weight.original1": [2, 64, 7],
}


def _header(path: str) -> dict:
    from .loader import read_header

    return read_header(path)


def variant_of(header: dict) -> str:
    """The published training branch, with architecture markers as a guard."""
    if not all((header.get(key) or {}).get("shape") == shape
               for key, shape in SIGNATURES.items()):
        return ""
    metadata = header.get("__metadata__") or {}
    if metadata.get("variant", "x3") != "x3":
        return ""
    step = str(metadata.get("step", ""))
    return next((name for name, (_file, expected, _sha) in VAE_RS_VARIANTS.items()
                 if step == expected), "")


def validate(path: str, variant: str) -> None:
    """A named file must be this release, never another VAE under its name."""
    header = _header(path)
    if variant_of(header) != variant:
        raise ValueError("The selected file is not the " + variant + " YuE2 VAE-RS release: "
                         + os.path.basename(path))
    tensors = [value for key, value in header.items() if key != "__metadata__"]
    if len(tensors) != 427 or any(value.get("dtype") != "F32" for value in tensors):
        raise ValueError("YuE2 VAE-RS needs the released 427-tensor FP32 file: "
                         + os.path.basename(path))


def find(roots: list, variant: str) -> str:
    """Find a published pair in one folder, or an x3 file even if renamed."""
    from .discovery import _homes

    homes = [home for root in roots for home in _homes(root)]
    if variant == RS_CHAIN:
        for home in homes:
            decoder = os.path.join(home, D256)
            if os.path.isfile(decoder) and os.path.isfile(companion(decoder)):
                for name, (size, _) in CHAIN_FILES.items():
                    if os.path.getsize(os.path.join(home, name)) != size:
                        raise ValueError("Wrong size for " + name + ". Replace the incomplete RS 256 file.")
                return decoder
        return ""
    filename = VAE_RS_VARIANTS[variant][0]
    for home in homes:
        candidate = os.path.join(home, filename)
        if os.path.isfile(candidate):
            validate(candidate, variant)
            return candidate
    for home in homes:
        try:
            entries = sorted(os.listdir(home))
        except OSError:
            continue
        for entry in entries:
            if not entry.lower().endswith(".safetensors"):
                continue
            candidate = os.path.join(home, entry)
            try:
                found = variant_of(_header(candidate))
            except (OSError, ValueError):
                continue
            if found == variant:
                validate(candidate, variant)
                return candidate
    return ""


def layout(roots: list, variant: str) -> dict:
    from . import discovery

    found = discovery._layout_pass(roots, "standard")
    found["vae"] = find(roots, variant)
    return found


def sweep(roots: list, found: dict, variant: str) -> None:
    """Ask the ordinary sweep only for the backbone and vocabulary."""
    from . import discovery

    backbone = dict(found, vae="not needed")
    discovery._sweep(roots, backbone, "standard")
    found.update(lm=backbone["lm"], merges=backbone["merges"])
    if not found["vae"]:
        found["vae"] = find(roots, variant)


def remote_name(name):
    return VAE_RS_DIRNAME + "/" + name


def wanted(variant: str) -> dict:
    names = CHAIN_FILES if variant == RS_CHAIN else [VAE_RS_VARIANTS[variant][0]]
    return {remote_name(name): os.path.join(paths.models_root(), VAE_RS_DIRNAME, name)
            for name in names}


def locate(variant: str, quantization: str):
    """A normal YuE2 backbone beside an explicitly selected external decoder."""
    from . import discovery

    roots = paths.search_roots()
    found = layout(roots, variant)
    sweep(roots, found, variant)
    if quantization != "int8" and all(found.values()):
        return discovery.Files(**found)
    repacked = discovery.find_repack(roots, quantization)
    prefer_int8 = (quantization == "int8" and repacked
                   and discovery.identify(repacked) == "repack_int8")
    if found["vae"]:
        if prefer_int8:
            return discovery.Files(repack=repacked, vae=found["vae"])
        if all(found.values()):
            return discovery.Files(**found)
        if repacked:
            return discovery.Files(repack=repacked, vae=found["vae"])
    lines = ["The selected YuE2 decoder (" + variant + ") or its supporting files are missing."]
    if not found["vae"]:
        for remote, local in wanted(variant).items():
            lines += ["https://huggingface.co/" + VAE_RS_REPO + "/resolve/"
                      + VAE_RS_REVISION + "/" + remote, "  -> " + local]
    if not repacked and not (found["lm"] and found["merges"]):
        lines.append("A YuE2 backbone and its vocabulary are also needed. Select a local "
                     "checkpoint or enable downloads in YuE2 Options.")
    raise discovery.Missing("\n".join(lines), found, repacked)


def check_download(path: str, variant: str, cancelled=None) -> None:
    """Verify the published digest once, after a download of this release."""
    _verify(path, VAE_RS_VARIANTS[variant][2], cancelled)
    validate(path, variant)


def _verify(path, expected, cancelled):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            if cancelled is not None and cancelled():
                raise InterruptedError("Cancelled while checking the VAE-RS download")
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError("The YuE2 VAE-RS download does not match its published SHA256: "
                         + os.path.basename(path))


@functools.lru_cache(maxsize=8)
def _verified_part(path, size, modified, expected):
    """Hash each installed part once per file identity, even after a manual install."""
    from .download import _interrupted

    _verify(path, expected, _interrupted)


def verify_chain(path):
    if os.path.basename(path) != D256:
        raise ValueError("RS 256 requires " + D256 + " beside " + U1)
    for name, (size, digest) in CHAIN_FILES.items():
        part = os.path.join(os.path.dirname(path), name)
        info = os.stat(part)
        if info.st_size != size:
            raise ValueError("Wrong size for the RS 256 file " + name)
        _verified_part(part, size, info.st_mtime_ns, digest)


def load(path: str, variant: str):
    """Load only the optional decoder and adapt its runtime configuration."""
    import torch

    from .vendor.vae_rs.yue2_vae_rs import load_decoder

    chain = variant == RS_CHAIN
    if chain:
        from .vendor.vae_rs.yue2_vae_rs256 import load_chain

        verify_chain(path)
        decoder = load_chain(companion(path), path, device="cpu")
    else:
        validate(path, variant)
        decoder = load_decoder(path, device="cpu", allow_standard=False)

    class Decoder(torch.nn.Module):
        """The upstream arithmetic and a config compatible with the pack."""

        def __init__(self, inner):
            super().__init__()
            self.decoder = inner
            self.config = SimpleNamespace(
                decode_core_frames=1024,
                decode_halo_frames=max(16, *(self.required_halo(core)
                                            for core in (64, 256, 512, 750, 1024))),
                downsampling_ratio=1920,
                release_variant=variant,
                whole_song_context=chain,
                peak_limit=0.989 if chain else None,
            )

        def required_halo(self, core_frames=None):
            if chain:
                return self.decoder.d256.body_halo(core_frames or 1024)
            return self.decoder.required_halo(core_frames)

        def natural_output_length(self, frames):
            if chain:
                return self.decoder.d256.natural_output_length(2 * frames)
            return self.decoder.natural_output_length(frames)

        def decode(self, latent):
            return self.decoder.decode(latent)

        def decode_tiled(self, latent, core_frames=1024, halo_frames=None,
                         output_device="cpu", on_progress=None):
            required = self.required_halo(core_frames)
            halo = required if halo_frames is None else max(required, int(halo_frames))
            return self.decoder.decode_tiled(latent, core_frames=core_frames, halo_frames=halo,
                                             output_device=output_device, on_progress=on_progress)

    return Decoder(decoder).eval().requires_grad_(False)
