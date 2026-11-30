"""UtatteNet: frame-level multi-label singing-technique detector.

Three input streams, fused per 10 ms frame:

1. Spectral CNN (PrimaDNN-style): multi-resolution log-mel spectrograms (window 1024,
   512, 256 @ 24 kHz) stacked with a mel-band pitchgram, conv blocks with instance
   normalisation and squeeze-and-excitation, pooled over frequency only.
2. Descriptor stream: pitch-contour, note-context, rule-cue, voice-quality and lyric
   tracks from :mod:`utatte.features`, through dilated 1-D convolutions.
3. SSL stream: learnable softmax-weighted sum of all MERT (or WavLM) hidden layers,
   projected and interpolated onto the 100 Hz grid.

A small Conformer models temporal context; three sigmoid heads predict per class
activity, onset and offset.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import librosa
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..config import HOP_MODEL, SR_MODEL
from ..features import N_FEATURES


@dataclass
class NetConfig:
    n_classes: int
    ssl: str | None = "mert-95m"
    ssl_finetune_layers: int = 0
    n_mels: int = 128
    mel_windows: tuple = (1024, 512, 256)
    use_pitchgram: bool = True
    use_spec: bool = True
    use_feats: bool = True
    d_model: int = 192
    n_conformer: int = 3
    n_heads: int = 4
    conv_kernel: int = 15
    dropout: float = 0.15
    spec_channels: tuple = (32, 64, 96, 128)
    n_features: int | None = None  # descriptor tracks; None = the current feature set

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "NetConfig":
        d = dict(d)
        for k in ("mel_windows", "spec_channels"):
            if k in d:
                d[k] = tuple(d[k])
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})


class MultiResMel(nn.Module):
    def __init__(self, n_mels: int, windows: tuple, n_fft: int = 1024):
        super().__init__()
        self.n_fft = n_fft
        self.windows = windows
        fb = librosa.filters.mel(sr=SR_MODEL, n_fft=n_fft, n_mels=n_mels, fmin=40.0, fmax=12000.0)
        self.register_buffer("fb", torch.from_numpy(fb).float(), persistent=False)
        for i, w in enumerate(windows):
            self.register_buffer(f"win{i}", torch.hann_window(w), persistent=False)
        centres = librosa.mel_frequencies(n_mels + 2, fmin=40.0, fmax=12000.0)[1:-1]
        self.register_buffer("mel_centres_midi", torch.from_numpy(69 + 12 * np.log2(centres / 440.0)).float(), persistent=False)

    def forward(self, wav: torch.Tensor, n_frames: int) -> torch.Tensor:
        outs = []
        for i, w in enumerate(self.windows):
            spec = torch.stft(wav.float(), n_fft=self.n_fft, hop_length=HOP_MODEL, win_length=w,
                              window=getattr(self, f"win{i}"), center=True, return_complex=True)
            mel = torch.matmul(self.fb, spec.abs() ** 2)
            outs.append(torch.log(mel + 1e-6))
        x = torch.stack(outs, dim=1)[..., :n_frames]  # [B, R, M, T]
        if x.shape[-1] < n_frames:
            x = F.pad(x, (0, n_frames - x.shape[-1]))
        mean = x.mean(dim=(2, 3), keepdim=True)
        std = x.std(dim=(2, 3), keepdim=True) + 1e-5
        return (x - mean) / std

    def pitchgram(self, midi: torch.Tensor) -> torch.Tensor:
        """``midi [B, T]`` (0 = unvoiced) -> pitch marked on the mel axis by linear interpolation ``[B, 1, M, T]``."""
        c = self.mel_centres_midi
        M = c.shape[0]
        idx = torch.searchsorted(c, midi.contiguous()).clamp(1, M - 1)  # upper neighbour
        lo_c, hi_c = c[idx - 1], c[idx]
        frac = ((midi - lo_c) / (hi_c - lo_c)).clamp(0, 1)
        voiced = (midi > 0).float()
        g = F.one_hot(idx - 1, M).float() * ((1 - frac) * voiced)[..., None] + F.one_hot(idx, M).float() * (frac * voiced)[..., None]
        return g.permute(0, 2, 1).unsqueeze(1) * 3.0


class SE(nn.Module):
    def __init__(self, ch: int, r: int = 4):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(ch, max(4, ch // r)), nn.GELU(), nn.Linear(max(4, ch // r), ch), nn.Sigmoid())

    def forward(self, x):
        w = self.fc(x.mean(dim=(2, 3)))
        return x * w[:, :, None, None]


class ConvBlock(nn.Module):
    def __init__(self, cin, cout, k, pool_f, dropout):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, k, padding=k // 2)
        self.norm1 = nn.InstanceNorm2d(cout, affine=True)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.norm2 = nn.InstanceNorm2d(cout, affine=True)
        self.se = SE(cout)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()
        self.pool = nn.MaxPool2d((pool_f, 1))
        self.drop = nn.Dropout2d(dropout)

    def forward(self, x):
        y = F.gelu(self.norm1(self.conv1(x)))
        y = self.norm2(self.conv2(y))
        y = F.gelu(self.se(y) + self.skip(x))
        return self.drop(self.pool(y))


class SpecBranch(nn.Module):
    def __init__(self, cin: int, n_mels: int, channels: tuple, d_out: int, dropout: float):
        super().__init__()
        pools = (2, 2, 4, 4)
        kernels = (5, 5, 3, 3)
        blocks, c, f = [], cin, n_mels
        for ch, k, p in zip(channels, kernels, pools):
            blocks.append(ConvBlock(c, ch, k, p, dropout * 0.5))
            c, f = ch, f // p
        self.blocks = nn.Sequential(*blocks)
        self.proj = nn.Linear(c * f, d_out)

    def forward(self, x):  # [B, C, M, T]
        y = self.blocks(x)
        B, C, Fq, T = y.shape
        return self.proj(y.permute(0, 3, 1, 2).reshape(B, T, C * Fq))


class FeatBranch(nn.Module):
    def __init__(self, n_in: int, d_out: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_in, d_out, 5, padding=2), nn.GELU(), nn.Dropout(dropout),
            nn.Conv1d(d_out, d_out, 5, padding=4, dilation=2), nn.GELU(),
            nn.Conv1d(d_out, d_out, 5, padding=8, dilation=4), nn.GELU(),
        )

    def forward(self, x):  # [B, F, T]
        return self.net(x).transpose(1, 2)


class FeedForward(nn.Module):
    def __init__(self, d, mult, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d * mult), nn.SiLU(), nn.Dropout(dropout), nn.Linear(d * mult, d), nn.Dropout(dropout))

    def forward(self, x):
        return self.net(x)


class ConvModule(nn.Module):
    def __init__(self, d, k, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.pw1 = nn.Linear(d, 2 * d)
        self.dw = nn.Conv1d(d, d, k, padding=k // 2, groups=d)
        self.norm2 = nn.LayerNorm(d)
        self.pw2 = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        y = F.glu(self.pw1(self.norm(x)), dim=-1)
        y = self.dw(y.transpose(1, 2)).transpose(1, 2)
        y = self.pw2(F.silu(self.norm2(y)))
        return self.drop(y)


class ConformerBlock(nn.Module):
    def __init__(self, d, heads, k, dropout):
        super().__init__()
        self.ff1 = FeedForward(d, 2, dropout)
        self.norm_att = nn.LayerNorm(d)
        self.att = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.conv = ConvModule(d, k, dropout)
        self.ff2 = FeedForward(d, 2, dropout)
        self.norm_out = nn.LayerNorm(d)

    def forward(self, x, pad_mask=None):
        x = x + 0.5 * self.ff1(x)
        y = self.norm_att(x)
        y, _ = self.att(y, y, y, key_padding_mask=pad_mask, need_weights=False)
        x = x + self.drop(y)
        x = x + self.conv(x)
        x = x + 0.5 * self.ff2(x)
        return self.norm_out(x)


class UtatteNet(nn.Module):
    def __init__(self, cfg: NetConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        fused = 0
        self.mel = MultiResMel(cfg.n_mels, cfg.mel_windows)
        if cfg.use_spec:
            cin = len(cfg.mel_windows) + (1 if cfg.use_pitchgram else 0)
            self.spec = SpecBranch(cin, cfg.n_mels, cfg.spec_channels, d, cfg.dropout)
            fused += d
        if cfg.use_feats:
            self.feats = FeatBranch(cfg.n_features or N_FEATURES, d // 2, cfg.dropout)
            fused += d // 2
        self.ssl = None
        if cfg.ssl:
            from .ssl import SSLEncoder

            self.ssl = SSLEncoder(cfg.ssl, cfg.ssl_finetune_layers)
            self.layer_logits = nn.Parameter(torch.zeros(self.ssl.n_layers))
            self.ssl_proj = nn.Sequential(nn.Linear(self.ssl.dim, d), nn.GELU(), nn.Dropout(cfg.dropout))
            fused += d
        self.fuse = nn.Sequential(nn.Linear(fused, d), nn.LayerNorm(d), nn.Dropout(cfg.dropout))
        self.pos = nn.Conv1d(d, d, 31, padding=15, groups=d)
        self.blocks = nn.ModuleList([ConformerBlock(d, cfg.n_heads, cfg.conv_kernel, cfg.dropout) for _ in range(cfg.n_conformer)])
        self.head = nn.Linear(d, cfg.n_classes)
        self.onset_head = nn.Linear(d, cfg.n_classes)
        self.offset_head = nn.Linear(d, cfg.n_classes)
        nn.init.constant_(self.head.bias, -2.0)
        nn.init.constant_(self.onset_head.bias, -3.0)
        nn.init.constant_(self.offset_head.bias, -3.0)

    def layer_weights(self) -> torch.Tensor:
        return torch.softmax(self.layer_logits, dim=0)

    def forward(self, wav: torch.Tensor, feats: torch.Tensor, midi: torch.Tensor, pad_mask: torch.Tensor | None = None) -> dict:
        """``wav [B, N]`` 24 kHz, ``feats [B, F, T]``, ``midi [B, T]`` (0 = unvoiced)."""
        T = feats.shape[-1]
        parts = []
        if self.cfg.use_spec:
            x = self.mel(wav, T)
            if self.cfg.use_pitchgram:
                x = torch.cat([x, self.mel.pitchgram(midi)], dim=1)
            parts.append(self.spec(x))
        if self.cfg.use_feats:
            parts.append(self.feats(feats))
        if self.ssl is not None:
            h = self.ssl(wav)  # [B, L, Ts, D]
            h = F.layer_norm(h.float(), h.shape[-1:])
            h = (h * self.layer_weights()[None, :, None, None]).sum(dim=1)
            parts.append(self.ssl_proj(self.ssl.to_frame_grid(h, T)))
        x = self.fuse(torch.cat(parts, dim=-1))
        x = x + self.pos(x.transpose(1, 2)).transpose(1, 2)
        for blk in self.blocks:
            x = blk(x, pad_mask)
        return {"frame": self.head(x).transpose(1, 2), "onset": self.onset_head(x).transpose(1, 2),
                "offset": self.offset_head(x).transpose(1, 2)}

    def trainable_state_dict(self) -> dict:
        """Everything except frozen SSL weights (which are re-downloaded on load)."""
        keep = {}
        trainable = {n for n, p in self.named_parameters() if p.requires_grad}
        for name, tensor in self.state_dict().items():
            if name.startswith("ssl.model.") and name not in trainable:
                continue
            keep[name] = tensor
        return keep
