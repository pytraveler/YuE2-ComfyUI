"""YuE2-VAE-RS 256: the chain that reads YuE2's 64-number latents through a wider latent. A standalone PyTorch module beside yue2_vae_rs.py.

Ruach Studio (https://github.com/igrbible/Ruach_Studio). Every YuE2 model sings into m-a-p's 64-channel latent at 25 frames a second. That
latent is too narrow for what the model means: our ears and our measures find its marks in every decoder that reads it (frame hum, sand in
the highs, a harsh cut on the kick, dips between harmonics). The chain reads the same 64 numbers into a latent four times as rich
(128 channels at 50 frames a second, 256 numbers per 40 ms) and decodes that:

    YuE2 latents [B, 64, T] at 25 Hz → U1, the latent upscaler → [B, 128, 2T] at 50 Hz → D256, the 256 decoder → audio [B, 2, 1920·T], 48 kHz

The encoder that defines the 256 latent is not part of the release and is not needed to decode: U1 was taught to land on it, D256 to read it.

Only PyTorch, safetensors and yue2_vae_rs.py (the x3 kit, same folder) are needed. Float32 only, as the x3 kit.

    from yue2_vae_rs256 import load_chain
    chain = load_chain("YuE2-VAE-RS-U1_v1_165K.safetensors", "YuE2-VAE-RS-D256_v1_60K.safetensors", device="cuda")
    audio = chain.decode_tiled(latents)        # latents [B, 64, T] -> audio [B, 2, 1920*T], float32, unclipped
"""
import torch
from torch import nn
import torch.nn.functional as F

from . import yue2_vae_rs as K

__version__ = "1.0.0"

SAMPLE_RATE, HOP, LATENT_DIM = K.SAMPLE_RATE, K.HOP, K.LATENT_DIM
WIDE_DIM = 128                      # the 256 latent: 128 mean channels at 50 Hz (two frames per 1920-sample hop)
U1_PAD = 4                          # 25 Hz frames of edge context U1 is given at a latent's ends (replicated), as the kitchen decodes


class Res(nn.Module):
    def __init__(self, c, d):
        super().__init__()
        self.n = nn.GroupNorm(8, c)
        self.c1 = nn.Conv1d(c, c, 5, padding=2 * d, dilation=d)
        self.c2 = nn.Conv1d(c, c, 1)

    def forward(self, x):
        return x + self.c2(F.silu(self.c1(F.silu(self.n(x)))))


class U1(nn.Module):
    """the latent upscaler: [B, 64, T] at 25 Hz → [B, 128, 2T] at 50 Hz (six dilated residual units at 25 Hz, ×2 nearest + conv, four at 50 Hz;
    a 1×1 map of the input doubled in time beside it)"""

    def __init__(self, cin=LATENT_DIM, h=384, cout=WIDE_DIM):
        super().__init__()
        self.inp = nn.Conv1d(cin, h, 3, padding=1)
        self.a = nn.Sequential(*[Res(h, d) for d in (1, 2, 4, 8, 1, 2)])
        self.up = nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv1d(h, h, 5, padding=2))
        self.b = nn.Sequential(*[Res(h, d) for d in (1, 2, 4, 1)])
        self.out = nn.Conv1d(h, cout, 3, padding=1)
        self.skip = nn.Conv1d(cin, cout, 1)
        self.requires_grad_(False)
        self.eval()

    def forward(self, x):
        return self.skip(x.repeat_interleave(2, -1)) + self.out(self.b(self.up(self.a(self.inp(x)))))


class D256Decoder(K.YuE2VAERSDecoder):
    """the x3 decoder's body (the same tensors as yue2_vae_rs's x3) behind a stride-2 input conv that reads the 256 latent at 50 Hz"""

    def __init__(self):
        super().__init__(K.CONFIGS["x3"])
        self.conv1 = nn.Conv1d(WIDE_DIM, K.WIDTHS[0], 13, stride=2, padding=6)
        self.requires_grad_(False)
        self.eval()

    def _latent(self, latent):
        latent = torch.as_tensor(latent)
        if latent.ndim == 2:
            latent = latent[None]
        if latent.ndim != 3 or latent.shape[1] != WIDE_DIM or latent.shape[-1] < 2:
            raise ValueError(f"expected the 256 latent [B, {WIDE_DIM}, 2T], got {tuple(latent.shape)}")
        if not torch.isfinite(latent).all():
            raise ValueError("the latent contains non-finite values")
        if self.conv1.weight.dtype != torch.float32:
            raise K.DecoderError("the decoder's weights must stay float32")
        return latent

    def natural_output_length(self, frames50):
        return HOP * ((int(frames50) + 1) // 2)

    def body_halo(self, core_frames=K.KITCHEN_CORE):
        """25 Hz frames of context each side for an exact tiled decode: the x3 body's walk, never under the kitchen's 16"""
        with torch.device("meta"):
            x3 = K.YuE2VAERSDecoder(K.CONFIGS["x3"])
        return max(16, x3.required_halo(core_frames)) + 4          # + the input conv's own reach (13 taps at 50 Hz: three body frames)

    @torch.inference_mode()
    def decode_tiled(self, latent, core_frames=K.KITCHEN_CORE, halo_frames=None, output_device="cpu", on_progress=None):
        """tiles of core_frames (25 Hz) decoded with halo_frames of context each side, the cores kept; a short latent whole"""
        latent = self._latent(latent)
        halo = self.body_halo(core_frames) if halo_frames is None else int(halo_frames)
        core = int(core_frames)
        frames = (latent.shape[-1] + 1) // 2
        total = HOP * frames
        audio = torch.empty((latent.shape[0], K.AUDIO_CHANNELS, total), dtype=torch.float32, device=output_device)
        if frames <= core + 2 * halo:
            audio.copy_(self.decode(latent)[..., :total].to(output_device))
            if on_progress is not None:
                on_progress(1, 1)
            return audio
        tiles = (frames + core - 1) // core
        for i, s in enumerate(range(0, frames, core)):
            e = min(s + core, frames)
            lo, hi = max(0, s - halo), min(frames, e + halo)
            y = self.decode(latent[..., 2 * lo:2 * hi])
            c0 = (s - lo) * HOP
            audio[..., s * HOP:e * HOP].copy_(y[..., c0:c0 + (e - s) * HOP].to(output_device))
            del y
            if on_progress is not None:
                on_progress(i + 1, tiles)
        return audio


class Chain256(nn.Module):
    def __init__(self, u1, d256):
        super().__init__()
        self.u1, self.d256 = u1, d256

    @property
    def device(self):
        return self.d256.conv1.weight.device

    @torch.inference_mode()
    def upscale(self, latent):
        """YuE2 latents [B, 64, T] (or [64, T]) → the 256 latent [B, 128, 2T]: U1 over the whole latent, its ends given replicated context"""
        latent = torch.as_tensor(latent)
        if latent.ndim == 2:
            latent = latent[None]
        if latent.ndim != 3 or latent.shape[1] != LATENT_DIM or latent.shape[-1] < 1:
            raise ValueError(f"expected YuE2 latents [B, {LATENT_DIM}, T], got {tuple(latent.shape)}")
        if not torch.isfinite(latent).all():
            raise ValueError("the latents contain non-finite values")
        x = latent.to(device=self.device, dtype=torch.float32)
        with K.exact_f32(self.device):
            return self.u1(F.pad(x, (U1_PAD, U1_PAD), mode="replicate"))[..., 2 * U1_PAD:-2 * U1_PAD]

    def decode_tiled(self, latent, output_device="cpu", on_progress=None, **kw):
        z = self.upscale(latent)
        with K.exact_f32(self.device):
            return self.d256.decode_tiled(z, output_device=output_device, on_progress=on_progress, **kw)

    def decode(self, latent):
        return self.decode_tiled(latent)


def _strip(path, prefix):
    from safetensors import safe_open
    with safe_open(str(path), framework="pt", device="cpu") as f:
        meta = dict(f.metadata() or {})
        keys = list(f.keys())
        if any(k.startswith("enc.") for k in keys):
            pass                                                   # a training snapshot: its encoder is ignored, never read
        take = [k for k in keys if k.startswith(prefix)] if prefix else [k for k in keys if not k.startswith("enc.")]
        out = {}
        for k in take:
            t = f.get_tensor(k)
            if t.dtype != torch.float32:
                raise K.DecoderError(f"{path}: {k} is {t.dtype}; float32 only")
            out[k[len(prefix):]] = t
    return meta, out


def load_d256(path, device="cpu"):
    """D256's file (bare decoder tensors, or a training snapshot's dec.*) → D256Decoder on `device`, float32, eval, every tensor checked"""
    meta, raw = _strip(path, "")
    if any(k.startswith("dec.") for k in raw):
        raw = {k[4:]: v for k, v in raw.items() if k.startswith("dec.")}
    if "conv1.parametrizations.weight.original1" in raw and raw["conv1.parametrizations.weight.original1"].shape[1] != WIDE_DIM:
        raise K.DecoderError(f"{path}: conv1 reads {raw['conv1.parametrizations.weight.original1'].shape[1]} channels: not the 256 decoder")
    dec = D256Decoder()
    dev = torch.device(device)
    if dev.type != "cpu":
        dec = dec.to(dev)
        raw = {k: v.to(dev) for k, v in raw.items()}
    K._fill(dec, raw, path)                                        # the x3 kit's own checks: every tensor, its shape, nothing left over
    dec.metadata = meta
    return dec


def load_u1(path, device="cpu"):
    from safetensors.torch import load_file
    sd = load_file(str(path), device="cpu")
    bad = [k for k, v in sd.items() if v.dtype != torch.float32]
    if bad:
        raise K.DecoderError(f"{path}: {bad[0]} is not float32")
    u = U1()
    u.load_state_dict(sd, strict=True)
    return u.to(device)


def load_chain(u1_path, d256_path, device="cpu"):
    return Chain256(load_u1(u1_path, device), load_d256(d256_path, device))
