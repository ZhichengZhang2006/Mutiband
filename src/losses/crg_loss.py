"""Clean, principled 5-term loss for CRGNet v13: Pixel (PSNR+MSE) + MS-SSIM + Spectral FFT + VGG/Lab + Reliability/Bilateral."""

import torch
from torch import nn
from torch.nn import functional as F

from src.losses.phase_op_loss import (
    GaussianSSIM11,
    fourier_amp_phase_loss,
    local_ssim_5,
    rgb_to_lab_norm,
    trusted_edge_loss,
)


class CRGLoss(nn.Module):
    """Unified restoration objective aligned with FR fidelity (PSNR/SSIM/MSE) & NR perceptual quality.

    Terms:
        1. Pixel fidelity:     Charbonnier + w_mse * MSE + w_log_mse * log(per-image MSE + eps)
                               (balanced for both low mean MSE on hard scenes & high PSNR on clean scenes).
        2. Multi-scale SSIM:   0.4*(1 - SSIM_5) + 0.6*(1 - SSIM_11) + w_edge * trusted_edge.
        3. Spectral FFT:       orthogonal RFFT amplitude + weighted phase consistency.
        4. Perceptual + Lab:   VGG16 relu3_3 perceptual L1 + CIELab color L1.
        5. Reliability & Rad:  self-supervised channel reliability alignment r*(x) = exp(-gamma * avg11(|I - J|))
                               + smooth TV on r(x) + radiometric bilateral base J_rad supervision
                               + iso-depth spatial TV on 3D bilateral grids.
    """

    def __init__(
        self,
        w_charb: float = 1.5,
        w_mse: float = 5.0,
        w_log_mse: float = 0.12,
        log_eps: float = 1e-3,
        w_ssim: float = 2.0,
        w_edge: float = 0.3,
        w_fft: float = 0.06,
        w_perc: float = 0.05,
        w_lab: float = 0.25,
        w_rel: float = 0.20,
        w_rad: float = 0.25,
        w_rel_tv: float = 0.01,
        w_op_tv: float = 0.01,
        rel_gamma: float = 4.0,
    ):
        super().__init__()
        self.w_charb = w_charb
        self.w_mse = w_mse
        self.w_log_mse = w_log_mse
        self.log_eps = log_eps
        self.w_ssim = w_ssim
        self.w_edge = w_edge
        self.w_fft = w_fft
        self.w_perc = w_perc
        self.w_lab = w_lab
        self.w_rel = w_rel
        self.w_rad = w_rad
        self.w_rel_tv = w_rel_tv
        self.w_op_tv = w_op_tv
        self.rel_gamma = rel_gamma

        self.ssim11 = GaussianSSIM11(3)
        self.vgg = None
        if w_perc > 0.0:
            from pathlib import Path
            from torchvision.models import VGG16_Weights, vgg16, vgg19

            local_v16 = [
                Path("/home/user/pre_trained_VGG/vgg16-397923af.pth"),
                Path("/home/user/.cache/torch/hub/checkpoints/vgg16-397923af.pth"),
                Path.home() / ".cache/torch/hub/checkpoints/vgg16-397923af.pth",
            ]
            local_v19 = [
                Path("/home/user/orm_v5_gold/pretrained/vgg19-dcbb9e9d.pth"),
                Path("/home/user/.cache/torch/hub/checkpoints/vgg19-dcbb9e9d.pth"),
            ]
            ckpt16 = next((p for p in local_v16 if p.is_file()), None)
            ckpt19 = next((p for p in local_v19 if p.is_file()), None)
            if ckpt16 is not None:
                model_vgg = vgg16(weights=None)
                model_vgg.load_state_dict(torch.load(ckpt16, map_location="cpu"), strict=True)
                feats = model_vgg.features[:16].eval()
            elif ckpt19 is not None:
                model_vgg = vgg19(weights=None)
                model_vgg.load_state_dict(torch.load(ckpt19, map_location="cpu"), strict=True)
                feats = model_vgg.features[:18].eval()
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

        pc = pf.clamp(0.0, 1.0)
        if self.w_ssim > 0.0:
            l_s5 = 1.0 - local_ssim_5(pc, tf)
            l_s11 = 1.0 - self.ssim11(pc, tf)
            loss = loss + self.w_ssim * (0.4 * l_s5 + 0.6 * l_s11)
        if self.w_edge > 0.0:
            loss = loss + self.w_edge * trusted_edge_loss(pf, tf, rf)

        if self.w_fft > 0.0:
            l_amp, l_phase = fourier_amp_phase_loss(pf, tf)
            loss = loss + self.w_fft * (l_amp + l_phase)

        if self.w_lab > 0.0:
            loss = loss + self.w_lab * F.l1_loss(rgb_to_lab_norm(pc), rgb_to_lab_norm(tf))

        if self.vgg is not None and self.w_perc > 0.0:
            pn = (pc - self.vgg_mean) / self.vgg_std
            tn = (tf - self.vgg_mean) / self.vgg_std
            with torch.no_grad():
                ft = self.vgg(tn)
            loss = loss + self.w_perc * F.l1_loss(self.vgg(pn), ft)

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

            j_rad = aux.get("j_rad")
            if j_rad is not None and self.w_rad > 0.0:
                jr = j_rad.float()
                jrc = jr.clamp(0.0, 1.0)
                loss = loss + self.w_rad * (
                    self._charb(jr, tf) + 3.0 * F.mse_loss(jr, tf) + 0.5 * (1.0 - self.ssim11(jrc, tf))
                )

            if self.w_op_tv > 0.0:
                op_tv = 0.0
                cnt = 0
                for k in ("grid_lum", "grid_rel"):
                    g = aux.get(k)
                    if g is not None:
                        op_tv = op_tv + g.float().diff(dim=-1).abs().mean() + g.float().diff(dim=-2).abs().mean()
                        cnt += 1
                if cnt > 0:
                    loss = loss + self.w_op_tv * (op_tv / cnt)

        return loss
