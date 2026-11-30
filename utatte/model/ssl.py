"""Frozen (optionally partly fine-tuned) self-supervised audio encoders.

* ``mert-95m``  m-a-p/MERT-v1-95M, music SSL, 24 kHz, 75 Hz, 13 x 768 hidden states.
  MERT-v1-95M has no CQT front-end, attention relaxation or DeepNorm, so it is
  architecturally a HuBERT model; its checkpoint loads into ``transformers``'
  native ``HubertModel`` without ``trust_remote_code``.
* ``wavlm-base-plus``  microsoft/wavlm-base-plus, speech SSL, 16 kHz, 50 Hz, 13 x 768.
"""

from __future__ import annotations

import json
import logging

import torch
import torch.nn.functional as F
from torch import nn

from ..config import FRAME_RATE, SR_MODEL

log = logging.getLogger(__name__)

SSL_SPECS = {
    "mert-95m": {"repo": "m-a-p/MERT-v1-95M", "sr": 24000, "rate": 75.0, "layers": 13, "dim": 768, "offset": 200 / 24000},
    "wavlm-base-plus": {"repo": "microsoft/wavlm-base-plus", "sr": 16000, "rate": 50.0, "layers": 13, "dim": 768, "offset": 200 / 16000},
}


def _load_mert(repo: str) -> nn.Module:
    from huggingface_hub import hf_hub_download
    from transformers import HubertConfig, HubertModel

    raw = json.load(open(hf_hub_download(repo, "config.json"), encoding="utf-8"))
    if raw.get("feature_extractor_cqt") or raw.get("deepnorm") or (raw.get("attention_relax", -1) or -1) > 0:
        raise ValueError(f"{repo} uses MERT-specific layers; only MERT-v1-95M style checkpoints are supported")
    for k in list(raw):
        if k in ("auto_map", "architectures", "model_type", "_name_or_path", "transformers_version", "torch_dtype") or k.startswith("feature_extractor_cqt") or k in ("attention_relax", "deepnorm", "sample_rate"):
            raw.pop(k)
    raw.update(mask_time_prob=0.0, mask_feature_prob=0.0, layerdrop=0.0)
    model = HubertModel(HubertConfig(**raw))
    state = torch.load(hf_hub_download(repo, "pytorch_model.bin"), map_location="cpu", weights_only=True)
    state.pop("masked_spec_embed", None)  # only used for pre-training masking
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"MERT weight mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
    return model


def _load_wavlm(repo: str) -> nn.Module:
    from transformers import WavLMModel

    return WavLMModel.from_pretrained(repo, mask_time_prob=0.0, mask_feature_prob=0.0, layerdrop=0.0)


def fft_resample(x: torch.Tensor, sr_in: int, sr_out: int) -> torch.Tensor:
    if sr_in == sr_out:
        return x
    n_in = x.shape[-1]
    n_out = int(round(n_in * sr_out / sr_in))
    X = torch.fft.rfft(x.float(), dim=-1)
    keep = min(X.shape[-1], n_out // 2 + 1)
    Y = torch.zeros(*X.shape[:-1], n_out // 2 + 1, dtype=X.dtype, device=X.device)
    Y[..., :keep] = X[..., :keep]
    return torch.fft.irfft(Y, n=n_out, dim=-1) * (n_out / n_in)


class SSLEncoder(nn.Module):
    def __init__(self, name: str, finetune_layers: int = 0):
        super().__init__()
        if name not in SSL_SPECS:
            raise ValueError(f"Unknown SSL encoder {name!r}; choose from {list(SSL_SPECS)}")
        self.name = name
        self.spec = SSL_SPECS[name]
        self.model = _load_mert(self.spec["repo"]) if name.startswith("mert") else _load_wavlm(self.spec["repo"])
        self.finetune_layers = finetune_layers
        for p in self.model.parameters():
            p.requires_grad_(False)
        if finetune_layers > 0:
            for layer in self.model.encoder.layers[-finetune_layers:]:
                for p in layer.parameters():
                    p.requires_grad_(True)
        self.n_layers = self.spec["layers"]
        self.dim = self.spec["dim"]

    def train(self, mode: bool = True):
        super().train(mode)
        if self.finetune_layers == 0:
            self.model.eval()  # keep dropout off for the frozen encoder
        return self

    def forward(self, wav24: torch.Tensor) -> torch.Tensor:
        """``wav24 [B, N]`` at 24 kHz -> stacked hidden states ``[B, L, T_ssl, D]``."""
        x = fft_resample(wav24, SR_MODEL, self.spec["sr"])
        x = (x - x.mean(dim=-1, keepdim=True)) / (x.std(dim=-1, keepdim=True) + 1e-7)
        grad = self.finetune_layers > 0 and self.training
        with torch.set_grad_enabled(grad):
            out = self.model(x, output_hidden_states=True)
        return torch.stack(out.hidden_states, dim=1)

    def to_frame_grid(self, h: torch.Tensor, n_frames: int) -> torch.Tensor:
        """Linear interpolation from the encoder's frame rate onto the 100 Hz grid. ``h [B, T_ssl, D]``."""
        B, Ts, D = h.shape
        t = torch.arange(n_frames, device=h.device, dtype=torch.float32) / FRAME_RATE
        pos = ((t - self.spec["offset"]) * self.spec["rate"]).clamp(0, Ts - 1)
        lo = pos.floor().long()
        hi = (lo + 1).clamp(max=Ts - 1)
        w = (pos - lo.float())[None, :, None].to(h.dtype)
        return h[:, lo] * (1 - w) + h[:, hi] * w


def layer_norm_stack(h: torch.Tensor) -> torch.Tensor:
    return F.layer_norm(h, h.shape[-1:])
