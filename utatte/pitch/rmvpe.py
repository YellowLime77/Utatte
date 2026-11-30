"""RMVPE vocal pitch estimator (Wei et al., Interspeech 2023).

Architecture adapted from https://github.com/Dream-High/RMVPE (Apache-2.0) in the
128-mel / no-timbre-filter configuration used by the widely distributed
``rmvpe.pt`` checkpoint from ``lj1995/VoiceConversionWebUI`` (MIT).
"""

from __future__ import annotations

import threading

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

N_MELS = 128
N_CLASS = 360
SR = 16000
N_FFT = 1024
HOP = 160
FMIN = 30
FMAX = 8000
CENTS_OFFSET = 1997.3794084376191


class ConvBlockRes(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, momentum: float = 0.01):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, (3, 3), (1, 1), (1, 1), bias=False),
            nn.BatchNorm2d(out_channels, momentum=momentum),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, (3, 3), (1, 1), (1, 1), bias=False),
            nn.BatchNorm2d(out_channels, momentum=momentum),
            nn.ReLU(),
        )
        if in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, (1, 1))
        else:
            self.shortcut = None

    def forward(self, x):
        if self.shortcut is None:
            return self.conv(x) + x
        return self.conv(x) + self.shortcut(x)


class ResEncoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, n_blocks=1, momentum=0.01):
        super().__init__()
        self.n_blocks = n_blocks
        self.conv = nn.ModuleList([ConvBlockRes(in_channels, out_channels, momentum)])
        for _ in range(n_blocks - 1):
            self.conv.append(ConvBlockRes(out_channels, out_channels, momentum))
        self.kernel_size = kernel_size
        if kernel_size is not None:
            self.pool = nn.AvgPool2d(kernel_size=kernel_size)

    def forward(self, x):
        for layer in self.conv:
            x = layer(x)
        if self.kernel_size is not None:
            return x, self.pool(x)
        return x


class ResDecoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride, n_blocks=1, momentum=0.01):
        super().__init__()
        out_padding = (0, 1) if stride == (1, 2) else (1, 1)
        self.conv1 = nn.Sequential(
            nn.ConvTranspose2d(in_channels, out_channels, (3, 3), stride, (1, 1), output_padding=out_padding, bias=False),
            nn.BatchNorm2d(out_channels, momentum=momentum),
            nn.ReLU(),
        )
        self.conv2 = nn.ModuleList([ConvBlockRes(out_channels * 2, out_channels, momentum)])
        for _ in range(n_blocks - 1):
            self.conv2.append(ConvBlockRes(out_channels, out_channels, momentum))

    def forward(self, x, concat_tensor):
        x = self.conv1(x)
        x = torch.cat((x, concat_tensor), dim=1)
        for layer in self.conv2:
            x = layer(x)
        return x


class Encoder(nn.Module):
    def __init__(self, in_channels, in_size, n_encoders, kernel_size, n_blocks, out_channels=16, momentum=0.01):
        super().__init__()
        self.bn = nn.BatchNorm2d(in_channels, momentum=momentum)
        self.layers = nn.ModuleList()
        for _ in range(n_encoders):
            self.layers.append(ResEncoderBlock(in_channels, out_channels, kernel_size, n_blocks, momentum))
            in_channels = out_channels
            out_channels *= 2
            in_size //= 2
        self.out_channel = out_channels

    def forward(self, x):
        concat = []
        x = self.bn(x)
        for layer in self.layers:
            skip, x = layer(x)
            concat.append(skip)
        return x, concat


class Intermediate(nn.Module):
    def __init__(self, in_channels, out_channels, n_inters, n_blocks, momentum=0.01):
        super().__init__()
        self.layers = nn.ModuleList([ResEncoderBlock(in_channels, out_channels, None, n_blocks, momentum)])
        for _ in range(n_inters - 1):
            self.layers.append(ResEncoderBlock(out_channels, out_channels, None, n_blocks, momentum))

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class Decoder(nn.Module):
    def __init__(self, in_channels, n_decoders, stride, n_blocks, momentum=0.01):
        super().__init__()
        self.layers = nn.ModuleList()
        for _ in range(n_decoders):
            out_channels = in_channels // 2
            self.layers.append(ResDecoderBlock(in_channels, out_channels, stride, n_blocks, momentum))
            in_channels = out_channels

    def forward(self, x, concat):
        for i, layer in enumerate(self.layers):
            x = layer(x, concat[-1 - i])
        return x


class DeepUnet(nn.Module):
    def __init__(self, kernel_size, n_blocks, en_de_layers=5, inter_layers=4, in_channels=1, en_out_channels=16):
        super().__init__()
        self.encoder = Encoder(in_channels, N_MELS, en_de_layers, kernel_size, n_blocks, en_out_channels)
        self.intermediate = Intermediate(self.encoder.out_channel // 2, self.encoder.out_channel, inter_layers, n_blocks)
        self.decoder = Decoder(self.encoder.out_channel, en_de_layers, kernel_size, n_blocks)

    def forward(self, x):
        x, concat = self.encoder(x)
        x = self.intermediate(x)
        return self.decoder(x, concat)


class BiGRU(nn.Module):
    def __init__(self, input_features, hidden_features, num_layers):
        super().__init__()
        self.gru = nn.GRU(input_features, hidden_features, num_layers=num_layers, batch_first=True, bidirectional=True)

    def forward(self, x):
        return self.gru(x)[0]


class E2E(nn.Module):
    def __init__(self, n_blocks=4, n_gru=1, kernel_size=(2, 2), en_de_layers=5, inter_layers=4, in_channels=1, en_out_channels=16):
        super().__init__()
        self.unet = DeepUnet(kernel_size, n_blocks, en_de_layers, inter_layers, in_channels, en_out_channels)
        self.cnn = nn.Conv2d(en_out_channels, 3, (3, 3), padding=(1, 1))
        self.fc = nn.Sequential(
            BiGRU(3 * N_MELS, 256, n_gru),
            nn.Linear(512, N_CLASS),
            nn.Dropout(0.25),
            nn.Sigmoid(),
        )

    def forward(self, mel):  # mel: [B, N_MELS, T], T divisible by 32
        x = mel.transpose(-1, -2).unsqueeze(1)
        x = self.cnn(self.unet(x)).transpose(1, 2).flatten(-2)
        return self.fc(x)  # [B, T, 360]


class RMVPE:
    """Thread-safe wrapper: audio (16 kHz) -> f0 (Hz) and confidence at 100 frames/s."""

    _lock = threading.Lock()

    def __init__(self, weights_path: str, device: str = "cpu"):
        import librosa

        self.device = torch.device(device)
        self.model = E2E()
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state)
        self.model.eval().to(self.device)
        mel_basis = librosa.filters.mel(sr=SR, n_fft=N_FFT, n_mels=N_MELS, fmin=FMIN, fmax=FMAX, htk=True)
        self.mel_basis = torch.from_numpy(mel_basis).float().to(self.device)
        self.window = torch.hann_window(N_FFT).to(self.device)
        cents = 20 * np.arange(N_CLASS) + CENTS_OFFSET
        self.cents_padded = np.pad(cents, (4, 4))

    @torch.no_grad()
    def _mel(self, audio: torch.Tensor) -> torch.Tensor:
        spec = torch.stft(audio, n_fft=N_FFT, hop_length=HOP, win_length=N_FFT, window=self.window, center=True, return_complex=True)
        mag = spec.abs()
        mel = torch.matmul(self.mel_basis, mag)
        return torch.log(torch.clamp(mel, min=1e-5))

    @torch.no_grad()
    def salience(self, audio16k: np.ndarray, chunk: int = 3200, context: int = 128) -> np.ndarray:
        audio = torch.from_numpy(np.ascontiguousarray(audio16k, dtype=np.float32)).to(self.device)
        with self._lock:
            mel = self._mel(audio)  # [128, T]
            total = mel.shape[1]
            out = np.zeros((total, N_CLASS), dtype=np.float32)
            for start in range(0, total, chunk):
                end = min(total, start + chunk)
                a, b = max(0, start - context), min(total, end + context)
                seg = mel[:, a:b]
                pad = (32 - seg.shape[1] % 32) % 32
                seg = F.pad(seg, (0, pad))
                hidden = self.model(seg.unsqueeze(0))[0]
                out[start:end] = hidden[start - a : start - a + (end - start)].float().cpu().numpy()
        return out

    def decode(self, salience: np.ndarray, threshold: float = 0.03) -> tuple[np.ndarray, np.ndarray]:
        center = np.argmax(salience, axis=1)
        sal_p = np.pad(salience, ((0, 0), (4, 4)))
        idx = center[:, None] + np.arange(9)[None, :]
        w = np.take_along_axis(sal_p, idx, axis=1)
        c = self.cents_padded[idx]
        weight = w.sum(axis=1)
        cents = (w * c).sum(axis=1) / np.maximum(weight, 1e-8)
        conf = salience.max(axis=1)
        f0 = 10.0 * np.power(2.0, cents / 1200.0)
        f0[conf <= threshold] = 0.0
        return f0.astype(np.float32), conf.astype(np.float32)

    def __call__(self, audio16k: np.ndarray, threshold: float = 0.03) -> tuple[np.ndarray, np.ndarray]:
        return self.decode(self.salience(audio16k), threshold)
