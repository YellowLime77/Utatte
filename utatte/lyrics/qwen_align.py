"""Unit timestamps from Qwen3-ForcedAligner-0.6B (Apache-2.0, speech-trained, 80 ms classes).

The model reads the audio and the text units together and classifies a start and an
end timestamp for every unit. It is non-autoregressive, so one forward pass covers a
whole clip of up to five minutes.
"""

from __future__ import annotations

import threading
from functools import lru_cache

import numpy as np
import torch

from ..config import SR_PITCH, device_name

QWEN_REPO = "Qwen/Qwen3-ForcedAligner-0.6B-hf"
MAX_SECONDS = 290.0


class QwenAligner:
    _lock = threading.Lock()

    def __init__(self, device: str | None = None):
        from transformers import AutoModelForTokenClassification, AutoProcessor

        self.device = torch.device(device or device_name())
        dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.processor = AutoProcessor.from_pretrained(QWEN_REPO)
        self.model = AutoModelForTokenClassification.from_pretrained(QWEN_REPO, dtype=dtype).to(self.device).eval()
        self.dtype = dtype
        self.timestamp_id = self.model.config.timestamp_token_id
        self.step = float(self.processor.timestamp_segment_time) / 1000.0

    @torch.no_grad()
    def posteriors(self, audio16k: np.ndarray, units: list[str]) -> np.ndarray:
        """Log-probabilities ``[2 * len(units), classes]`` for each unit's start and end class."""
        if len(audio16k) / SR_PITCH > MAX_SECONDS:
            raise ValueError("Qwen3-ForcedAligner takes at most five minutes of audio")
        content = [{"type": "audio", "audio": audio16k.astype(np.float32)}]
        content += [{"type": "text", "text": u} for u in units]
        with self._lock:
            inputs = self.processor.apply_chat_template([[{"role": "user", "content": content}]], tokenize=True,
                                                        return_dict=True)
            inputs = inputs.to(self.device)
            inputs["input_features"] = inputs["input_features"].to(self.dtype)
            logits = self.model(**inputs).logits[0].float()
            mask = inputs["input_ids"][0] == self.timestamp_id
            lp = torch.log_softmax(logits[mask], dim=-1).cpu().numpy()
        if lp.shape[0] != 2 * len(units):
            raise ValueError(f"expected {2 * len(units)} timestamps, got {lp.shape[0]}")
        return lp

    def unit_times(self, audio16k: np.ndarray, units: list[str], refine: bool = True) -> np.ndarray:
        """``[len(units), 2]`` start/end seconds, monotonic."""
        from transformers.models.qwen3_asr.processing_qwen3_asr import _fix_timestamps

        lp = self.posteriors(audio16k, units)
        cls = lp.argmax(-1).astype(float)
        if refine:
            # Expected class within +-2 of the best one: sub-class resolution where the model is unsure.
            k = np.arange(lp.shape[1])
            for i, c in enumerate(cls.astype(int)):
                lo, hi = max(0, c - 2), min(lp.shape[1], c + 3)
                p = np.exp(lp[i, lo:hi] - lp[i, lo:hi].max())
                cls[i] = float((p * k[lo:hi]).sum() / p.sum())
        ms = np.asarray(_fix_timestamps(cls * self.step * 1000.0), dtype=float) / 1000.0
        return ms.reshape(-1, 2)


@lru_cache(maxsize=1)
def get_qwen_aligner() -> QwenAligner:
    return QwenAligner()
