"""Audio to YuE2's 25 Hz semantic codes and acoustic latents.

The real-audio v9 head reads MERT-v2-FullSong hidden_states[20]. SheetSage
uses the same blocks but different weights and a mix of layers. Keep both
the weights and the rotary rounding local to this path.
"""

from __future__ import annotations

from math import gcd

import torch
from torch import nn
from torch.nn import functional as F

from . import loader
from .constants import MAX_SECONDS, SAMPLE_RATE
from .progress import interrupted
from .sheetsage import network

HOP = 1920
SHORTFALL = 64
WINDOW = 512
BLOCK = 20


def recording(audio):
    """Keep every input sample, padding only to the next standard decoder boundary."""
    if not isinstance(audio, dict) or not torch.is_tensor(audio.get("waveform")):
        raise ValueError("Connect one recording to YuE2 Import Audio.")
    wave = audio["waveform"]
    if wave.ndim == 2:
        wave = wave.unsqueeze(0)
    if wave.ndim != 3 or wave.shape[0] != 1 or wave.shape[1] not in (1, 2):
        raise ValueError("Import one mono or stereo recording at a time.")
    rate = audio.get("sample_rate")
    if not isinstance(rate, int) or rate <= 0:
        raise ValueError("The recording needs a valid sample rate.")
    if not rate <= wave.shape[-1] <= MAX_SECONDS * rate:
        raise ValueError("Import between 1 and {:g} seconds of audio.".format(MAX_SECONDS))
    wave = wave.detach().float().cpu()
    if not torch.isfinite(wave).all():
        raise ValueError("The recording contains non-finite samples.")
    if rate != SAMPLE_RATE:
        if max(rate, SAMPLE_RATE) // gcd(rate, SAMPLE_RATE) > 4096:
            raise ValueError("Convert this unusual sample rate to 48 kHz before importing.")
        from torchaudio.functional import resample

        wave = resample(wave, rate, SAMPLE_RATE)
    if wave.shape[1] == 1:
        wave = wave.expand(-1, 2, -1)
    padding = -(wave.shape[-1] + SHORTFALL) % HOP
    return F.pad(wave, (0, padding)) if padding else wave.contiguous()


def _step(progress, fraction, text):
    if interrupted():
        raise InterruptedError("Audio import cancelled")
    progress.ratio(fraction, text)


def _mert(path, device):
    """Load only the blocks needed for layer index 20. The mel transform stays FP32."""
    from .sheetsage.model import FRONTEND_KEYS

    with torch.device("meta"):
        encoder = network.Encoder()
        encoder.layers = encoder.layers[:BLOCK + 1]
    state = loader._read_state(str(path))
    frontend = network.Frontend()
    for source, dest in FRONTEND_KEYS.items():
        setattr(frontend, dest.split(".")[1], state[source.removeprefix("encoder.")])
    encoder.load_state_dict({k: state[k] for k in encoder.state_dict()}, assign=True)
    return frontend.to(device), encoder.eval().requires_grad_(False).to(device)


def _features(frontend, encoder, audio, bf16):
    x = frontend(audio)
    with torch.autocast(audio.device.type, dtype=torch.bfloat16, enabled=bf16):
        for stage in encoder.subsampling_module:
            x = stage(x)
        width = network.WIDTH // network.HEADS
        inverse = 10000 ** -(torch.arange(0, width, 2, dtype=torch.float32) / width)
        positions = torch.arange(x.shape[1], dtype=torch.float32, device=x.device)
        angles = torch.outer(positions, inverse.to(x.device))
        if bf16:
            angles = angles.bfloat16()
        angles = angles.repeat(1, 2)[None, :, None, :]
        cos, sin = angles.cos().float(), angles.sin().float()
        for layer in encoder.layers:
            x = layer(x, cos, sin)
    return x[0].float().cpu()


def features(path, wave, frames, device, progress):
    """MERT in 30 s chunks, instance normalisation once over the full track."""
    from .sheetsage.model import mono_24k

    frontend, encoder = _mert(path, device)
    mono = mono_24k(wave[0], SAMPLE_RATE)
    chunk = 30 * network.SAMPLE_RATE
    hop = HOP * network.SAMPLE_RATE // SAMPLE_RATE
    parts = []
    bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8
    for start in range(0, mono.numel(), chunk):
        _step(progress, start / mono.numel(), "Reading the recording with MERT")
        piece = mono[start:start + chunk]
        if piece.numel() < network.SAMPLE_RATE:
            piece = F.pad(piece, (0, network.SAMPLE_RATE - piece.numel()))
        count = min(chunk // hop, frames - start // hop)
        parts.append(_features(frontend, encoder, piece[None].to(device), bf16)[:count])
    x = torch.cat(parts)
    if len(x) != frames:
        x = F.interpolate(x.T[None], size=frames, mode="linear", align_corners=False)[0].T
    return (x - x.mean(0)) / (x.std(0, unbiased=False) + 1e-5)


class TokenHead(nn.Module):
    """Mothersuperior's 8-layer, pre-norm real-audio classifier."""

    def __init__(self):
        super().__init__()
        self.inp = nn.Linear(network.WIDTH, 512)
        self.pos = nn.Parameter(torch.empty(1, WINDOW, 512))
        layer = nn.TransformerEncoderLayer(512, 8, 2048, batch_first=True, norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, 8, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(512)
        self.head = nn.Linear(512, 32768)

    def forward(self, x):
        return self.head(self.norm(self.enc(self.inp(x) + self.pos)))


def windows(frames):
    """Half-overlapping windows with the last one flush against the end."""
    last = max(0, frames - WINDOW)
    starts = list(range(0, last, WINDOW // 2)) + [last]
    for start in starts:
        end = min(start + WINDOW, frames)
        yield start, end, start + (WINDOW // 4 if start else 0), end - (WINDOW // 4 if end < frames else 0)


def tokens(path, x, device, progress):
    with torch.device("meta"):
        head = TokenHead()
    head.load_state_dict(loader._read_state(str(path)), assign=True)
    head.eval().requires_grad_(False).to(device)
    result = torch.empty(len(x), dtype=torch.long)
    for start, end, low, high in windows(len(x)):
        _step(progress, start / len(x), "Reading YuE2 semantic codes")
        block = F.pad(x[start:end], (0, 0, 0, WINDOW - (end - start)))
        predicted = head(block[None].to(device))[0].argmax(-1)
        result[low:high] = predicted[low - start:high - start].cpu()
    return result.tolist()


def latents(path, prefix, wave, frames, device, low_vram, progress):
    """Tile the FP32 posterior mean with enough context for every encoder convolution."""
    from .vendor.yue2.modeling_vae import OobleckEncoder, YuE2VAEConfig

    encoder = OobleckEncoder(**YuE2VAEConfig().encoder_config)
    state = loader._read_state(str(path), prefix)
    encoder.load_state_dict({k[len(prefix):]: v for k, v in state.items()})
    encoder.eval().requires_grad_(False).to(device)
    core = 128 if low_vram else 512
    halo = 16
    result = []
    for start in range(0, frames, core):
        _step(progress, start / frames, "Encoding the original audio")
        stop = min(start + core, frames)
        left = max(0, start - halo)
        audio = wave[..., left * HOP:(stop + halo) * HOP]
        mean, _ = encoder(audio.to(device)).chunk(2, dim=1)
        result.append(mean[0, :, start - left:stop - left].T.contiguous().cpu())
    z = torch.cat(result)
    if z.shape != (frames, 64) or not torch.isfinite(z).all():
        raise ValueError("The YuE2 encoder did not produce valid latents for this recording.")
    return z
