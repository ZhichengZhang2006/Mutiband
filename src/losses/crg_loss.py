"""Clean, principled 5-term loss for CRGNet: Pixel (PSNR+MSE) + MS-SSIM + Spectral FFT + Multi-VGG/Lab + Reliability."""

import torch
from torch import nn
from torch.nn import functional as F

from src.losses.phase_op_loss import (
    GaussianSSIM11,
    fourier_amp_phase_loss,
    local_ssim_5,
    rgb_to_lab_norm,
)


class CRGLoss(nn.Module):
    """Unified restoration objective aligned with FR fidelity (PSNR/SSIM/MSE) & NR perceptual quality.

    Terms:
        1. Pixel fidelity:     Charbonnier + w_mse * MSE + w_log_mse * log(per-image MSE + eps)
                               (simultaneously aligns mean MSE on hard scenes & dB PSNR on clean scenes).
        2. Multi-scale SSIM:   0.4*(1 - SSIM_5) + 0.6*(1 - SSIM_11).
        3. Spectral FFT:       orthogonal RFFT amplitude + weighted phase consistency.
        4. Perceptual + Lab:   multi-layer VGG16 (relu1_2, relu2_2, relu3_3) L1 + CIELab L1.
        5. Reliability & Base: self-supervised channel reliability alignment r*(x) = exp(-gamma * avg11(|I - J|))
                               + smooth TV on r(x) + smooth radiometric base supervision on I_color.
    """

    def __init__(
        self,
        w_charb: float = 1.5,
        w_mse: float = 5.0,
        w_log_mse: float = 0.35,
        log_eps: float = 1e-3,
        w_ssim: float = 0.8,
        w_fft: float = 0.05,
        w_perc: float = 0.06,
        w_lab: float = 0.20,
        w_rel: float = 0.20,
        w_color: float = 0.20,
        w_rel_tv: float = 0.01,
        rel_gamma: float = 4.0,
    ):
        super().__init__()
        self.w_charb = w_charb
        self.w_mse = w_mse
        self.w_log_mse = w_log_mse
        self.log_eps = log_eps
        self.w_ssim = w_ssim
        self.w_fft = w_fft
        self.w_perc = w_perc
        self.w_lab = w_lab
        self.w_rel = w_rel
        self.w_color = w_color
        self.w_rel_tv = w_rel_tv
        self.rel_gamma = rel_gamma

        self.ssim11 = GaussianSSIM11(3)
        self.vgg = None
        if w_perc > 0.0:
            from pathlib import Path
            from torchvision.models import VGG16_Weights, vgg16

            local_cands = [
                Path("/home/user/pre_trained_VGG/vgg16-397923af.pth"),
                Path("/home/user/.cache/torch/hub/checkpoints/vgg16-397923af.pth"),
                Path.home() / ".cache/torch/hub/checkpoints/vgg16-397923af.pth",
            ]
            local_ckpt = next((p for p in local_cands if p.is_file()), None)
            if local_ckpt is not None:
                model_vgg = vgg16(weights=None)
                model_vgg.load_state_dict(torch.load(local_ckpt, map_location="cpu"), strict=True)
                feats = model_vgg.features[:16].eval()
            else:
                feats = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features[:16].eval()
            for p in feats.parameters():
                p.requires_grad_(False)
            self.vgg = feats
            self.register_buffer("vgg_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
            self.register_buffer("vgg_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

    @staticmethod
    def _charb(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
        return torch.sqrt((pred - target).square() + eps * eps).mean()

    @staticmethod
    def _avg11(t: torch.Tensor) -> torch.Tensor:
        return F.avg_pool2d(F.pad(t, (5, 5, 5, 5), mode="replicate"), 11, stride=1)

    def _vgg_multi(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        p = (pred.clamp(0.0, 1.0) - self.vgg_mean) / self.vgg_std
        t = (target - self.vgg_mean) / self.vgg_std
        loss = 0.0
        for idx, layer in enumerate(self.vgg):
            p = layer(p)
            with torch.no_grad():
                t = layer(t)
            if idx in (3, 8, 15):
                loss = loss + F.l1_loss(p, t)
        return loss / 3.0

    def forward(self, pred: torch.Tensor, target: torch.Tensor, raw: torch.Tensor, aux: dict = None) -> torch.Tensor:
        pf = pred.float()
        tf = target.float()
        rf = raw.float()
        err = pf - tf

        loss = self.w_charb * torch.sqrt(err.square() + 1e-6).mean()
        if self.w_mse > 0.0:
            loss = loss + self.w_mse * err.square().mean()
        if self.w_log_mse > 0.0:
            per_img_mse = err.square().mean(dim=(1, 2, 3))
            loss = loss + self.w_log_mse * torch.log(per_img_mse + self.log_eps).mean()

        if self.w_ssim > 0.0:
            pc = pf.clamp(0.0, 1.0)
            l_s5 = 1.0 - local_ssim_5(pc, tf)
            l_s11 = 1.0 - self.ssim11(pc, tf)
            loss = loss + self.w_ssim * (0.4 * l_s5 + 0.6 * l_s11)

        if self.w_fft > 0.0:
            l_amp, l_phase = fourier_amp_phase_loss(pf, tf)
            loss = loss + self.w_fft * (l_amp + l_phase)

        if self.w_lab > 0.0:
            loss = loss + self.w_lab * F.l1_loss(rgb_to_lab_norm(pf), rgb_to_lab_norm(tf))

        if self.vgg is not None and self.w_perc > 0.0:
            loss = loss + self.w_perc * self._vgg_multi(pf, tf)

        if aux is not None:
            r_map = aux.get("r_map")
            if r_map is not None and self.w_rel > 0.0:
                with torch.no_grad():
                    deg = self._avg11((rf - tf).abs())
                    r_star = torch.exp(-self.rel_gamma * deg).clamp(0.02, 0.98)
                loss = loss + self.w_rel * F.smooth_l1_loss(r_map.float(), r_star, beta=0.05)
                if self.w_rel_tv > 0.0:
                    tv = r_map.float().diff(dim=-1).abs().mean() + r_map.float().diff(dim=-2).abs().mean()
                    loss = loss + self.w_rel_tv * tv

            i_color = aux.get("i_color")
            if i_color is not None and self.w_color > 0.0:
                loss = loss + self.w_color * self._charb(i_color.float(), tf)

        return loss
