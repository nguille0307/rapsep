"""STFT / iSTFT used around the ONNX model (copied verbatim from the research repo's `rapsep.inferencia`).

The model's input is the complex spectrogram of both channels interleaved per bin: (b, 2·F, frames, 2).
Its outputs are complex masks with the same layout; `istft` applies them and returns audio.
"""
from __future__ import annotations

import torch


def _ventana(n_fft=2048):
    return torch.hann_window(n_fft)


def stft(audio: torch.Tensor, n_fft=2048, hop=441) -> torch.Tensor:
    """(b, 2, t) → (b, F·2, frames, 2) con el mismo intercalado de canales que el modelo."""
    b, s, t = audio.shape
    X = torch.stft(audio.reshape(b * s, t), n_fft, hop, n_fft, _ventana(n_fft), return_complex=True)
    X = torch.view_as_real(X).reshape(b, s, *X.shape[1:], 2)                 # (b, s, F, frames, 2)
    return X.permute(0, 2, 1, 3, 4).reshape(b, -1, X.shape[3], 2)


def istft(esp: torch.Tensor, mascara: torch.Tensor, largo: int, n_fft=2048, hop=441) -> torch.Tensor:
    """espectro (b, F·2, fr, 2) · máscara (b, S, F·2, fr, 2) → audio (b, S, 2, largo)."""
    E = torch.view_as_complex(esp.contiguous())[:, None]                     # (b, 1, F·2, fr)
    M = torch.view_as_complex(mascara.contiguous())
    Y = E * M
    b, S, F2, fr = Y.shape
    Y = Y.reshape(b, S, F2 // 2, 2, fr).permute(0, 1, 3, 2, 4).reshape(b * S * 2, F2 // 2, fr)
    Y[:, 0] = 0                                                              # zero_dc=True en el modelo
    y = torch.istft(Y, n_fft, hop, n_fft, _ventana(n_fft), length=largo)
    return y.reshape(b, S, 2, largo)
