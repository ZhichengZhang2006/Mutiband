"""Exact orthonormal 2D RFFT / IRFFT via cached cuBLAS matrix multiplication (cuFFT-free)."""

import math
import torch

_BASIS_CACHE = {}


def _get_dft_basis(h: int, w: int, device: torch.device, dtype: torch.dtype):
    key = (h, w, device, dtype)
    if key not in _BASIS_CACHE:
        with torch.inference_mode(False), torch.no_grad():
            nh = torch.arange(h, device=device, dtype=torch.float32)
            kh = torch.arange(h, device=device, dtype=torch.float32)
            angle_h = (2.0 * math.pi / h) * torch.outer(kh, nh)
            scale_h = 1.0 / math.sqrt(h)
            ch = (torch.cos(angle_h) * scale_h).to(dtype).clone()
            sh = (torch.sin(angle_h) * scale_h).to(dtype).clone()

            kw_len = w // 2 + 1
            nw = torch.arange(w, device=device, dtype=torch.float32)
            kw = torch.arange(kw_len, device=device, dtype=torch.float32)
            angle_w = (2.0 * math.pi / w) * torch.outer(nw, kw)
            scale_w = 1.0 / math.sqrt(w)
            cw = (torch.cos(angle_w) * scale_w).to(dtype).clone()
            sw = (torch.sin(angle_w) * scale_w).to(dtype).clone()

            weights = torch.full((kw_len,), 2.0, device=device, dtype=dtype)
            weights[0] = 1.0
            if w % 2 == 0:
                weights[-1] = 1.0

            _BASIS_CACHE[key] = (ch, sh, cw, sw, weights)
    return _BASIS_CACHE[key]


def rfft2_ortho(x: torch.Tensor):
    """Computes exact orthonormal 2D RFFT (real, imag) of shape (..., H, W//2 + 1)."""
    h, w = x.shape[-2:]
    ch, sh, cw, sw, _ = _get_dft_basis(h, w, x.device, x.dtype)
    r1 = torch.matmul(x, cw)
    i1 = -torch.matmul(x, sw)
    real = torch.matmul(ch, r1) + torch.matmul(sh, i1)
    imag = torch.matmul(ch, i1) - torch.matmul(sh, r1)
    return real, imag


def irfft2_ortho(real: torch.Tensor, imag: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """Computes exact inverse orthonormal 2D RFFT returning real tensor of shape (..., H, W)."""
    ch, sh, cw, sw, weights = _get_dft_basis(h, w, real.device, real.dtype)
    r2 = torch.matmul(ch.transpose(-1, -2), real) - torch.matmul(sh.transpose(-1, -2), imag)
    i2 = torch.matmul(ch.transpose(-1, -2), imag) + torch.matmul(sh.transpose(-1, -2), real)
    return torch.matmul(r2 * weights, cw.transpose(-1, -2)) - torch.matmul(i2 * weights, sw.transpose(-1, -2))
