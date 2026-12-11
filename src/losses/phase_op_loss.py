"""Phase-Consistent and Operator-Manifold Objective for DM-OBNet."""

import torch
from torch import nn
from torch.nn import functional as F

from src.fft_ops import rfft2_ortho


def local_ssim_5(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred_mean = F.avg_pool2d(prediction, 5, stride=1)
    target_mean = F.avg_pool2d(target, 5, stride=1)
    pred_var = (F.avg_pool2d(prediction.square(), 5, stride=1) - pred_mean.square()).clamp_min(0.0)
    target_var = (F.avg_pool2d(target.square(), 5, stride=1) - target_mean.square()).clamp_min(0.0)
    cov = F.avg_pool2d(prediction * target, 5, stride=1) - pred_mean * target_mean
    num = (2.0 * pred_mean * target_mean + 1e-4) * (2.0 * cov + 9e-4)
    den = (pred_mean.square() + target_mean.square() + 1e-4) * (pred_var + target_var + 9e-4)
    return (num / den).mean()


class GaussianSSIM11(nn.Module):
    """Differentiable 11x11 Gaussian SSIM matching skimage population-covariance protocol."""

    def __init__(self, channels: int = 3):
        super().__init__()
        coords = torch.arange(11, dtype=torch.float32) - 5.0
        g1d = torch.exp(-(coords ** 2) / (2.0 * 1.5 ** 2))
        g1d = g1d / g1d.sum()
        g2d = (g1d[:, None] * g1d[None, :]).view(1, 1, 11, 11).repeat(channels, 1, 1, 1)
        self.register_buffer("window", g2d, persistent=False)
        self.channels = channels

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        w = self.window.to(device=prediction.device, dtype=prediction.dtype)
        mu1 = F.conv2d(prediction, w, groups=self.channels)
        mu2 = F.conv2d(target, w, groups=self.channels)
        mu1_sq = mu1.square()
        mu2_sq = mu2.square()
        mu12 = mu1 * mu2
        sigma1_sq = (F.conv2d(prediction.square(), w, groups=self.channels) - mu1_sq).clamp_min(0.0)
        sigma2_sq = (F.conv2d(target.square(), w, groups=self.channels) - mu2_sq).clamp_min(0.0)
        sigma12 = F.conv2d(prediction * target, w, groups=self.channels) - mu12
        num = (2.0 * mu12 + 1e-4) * (2.0 * sigma12 + 9e-4)
        den = (mu1_sq + mu2_sq + 1e-4) * (sigma1_sq + sigma2_sq + 9e-4)
        return (num / den).mean()


def trusted_edge_loss(prediction: torch.Tensor, target: torch.Tensor, raw: torch.Tensor) -> torch.Tensor:
    weights = prediction.new_tensor([0.2126, 0.7152, 0.0722])[None, :, None, None]
    luma = [(t * weights).sum(1) for t in (prediction, target, raw)]
    losses = []
    for dim in (-1, -2):
        pred_e, tgt_e, raw_e = [v.diff(dim=dim) for v in luma]
        trusted = (tgt_e * raw_e > 0) & (raw_e.abs() >= 0.035) & (tgt_e.abs() >= 0.035)
        ref = torch.minimum(tgt_e.abs(), raw_e.abs())
        violation = (ref - pred_e * tgt_e.sign()).clamp_min(0.0)
        losses.append((violation * trusted).sum() / trusted.sum().clamp_min(1))
    return sum(losses)


def fourier_amp_phase_loss(prediction: torch.Tensor, target: torch.Tensor):
    p_re, p_im = rfft2_ortho(prediction.clamp(0.0, 1.0).float())
    t_re, t_im = rfft2_ortho(target.float())
    amp_p = torch.sqrt(p_re.square() + p_im.square() + 1e-8)
    amp_t = torch.sqrt(t_re.square() + t_im.square() + 1e-8)
    l_amp = F.l1_loss(amp_p, amp_t)

    cos_sim = (p_re * t_re + p_im * t_im) / (amp_p * amp_t + 1e-8)
    weight = amp_t / (amp_t.mean(dim=(-2, -1), keepdim=True) + 1e-6)
    l_phase = (weight * (1.0 - cos_sim)).mean()
    return l_amp, l_phase


def rgb_to_lab_norm(x: torch.Tensor) -> torch.Tensor:
    """Smooth differentiable sRGB [0,1] -> normalized CIELab (L/100, a/110, b/110)."""
    xc = x.float().clamp(0.0, 1.0)
    lin = torch.where(xc <= 0.04045, xc / 12.92, ((xc.clamp_min(0.04045) + 0.055) / 1.055) ** 2.4)
    mat = xc.new_tensor([
        [0.4124564 / 0.95047, 0.3575761 / 0.95047, 0.1804375 / 0.95047],
        [0.2126729 / 1.00000, 0.7151522 / 1.00000, 0.0721750 / 1.00000],
        [0.0193339 / 1.08883, 0.1191920 / 1.08883, 0.9503041 / 1.08883],
    ])
    xyz = torch.einsum("oc,bchw->bohw", mat, lin)
    f_xyz = torch.where(xyz > 0.008856, xyz.clamp_min(0.008856) ** (1.0 / 3.0), 7.787 * xyz + 16.0 / 116.0)
    fx, fy, fz = f_xyz[:, 0:1], f_xyz[:, 1:2], f_xyz[:, 2:3]
    l_norm = (116.0 * fy - 16.0) / 100.0
    a_norm = (500.0 * (fx - fy)) / 110.0
    b_norm = (200.0 * (fy - fz)) / 110.0
    return torch.cat((l_norm, a_norm, b_norm), dim=1)


def operator_iso_depth_tv(aux: dict) -> torch.Tensor:
    """Spatial-only TV on 3D bilateral operator grids (smooth on iso-depth surfaces, sharp across bins)."""
    loss = 0.0
    count = 0
    for key in ("grid_lum", "grid_att", "grid_lum_0", "grid_att_0"):
        g = aux.get(key)
        if g is not None:
            tv_w = g.diff(dim=-1).abs().mean()
            tv_h = g.diff(dim=-2).abs().mean()
            loss = loss + tv_w + tv_h
            count += 1
    if count == 0:
        return torch.tensor(0.0)
    return loss / count


def l1_grad_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    dx_p = pred[:, :, :, 1:] - pred[:, :, :, :-1]
    dx_t = target[:, :, :, 1:] - target[:, :, :, :-1]
    dy_p = pred[:, :, 1:, :] - pred[:, :, :-1, :]
    dy_t = target[:, :, 1:, :] - target[:, :, :-1, :]
    return 0.5 * (F.l1_loss(dx_p, dx_t) + F.l1_loss(dy_p, dy_t))


class PhaseOperatorLoss(nn.Module):
    def __init__(
        self,
        w_log_mse: float = 0.5,
        log_eps: float = 1e-3,
        w_mse: float = 10.0,
        w_charb: float = 2.0,
        w_ssim5: float = 0.8,
        w_ssim11: float = 1.2,
        w_edge: float = 1.0,
        w_amp: float = 0.08,
        w_phase: float = 0.08,
        w_j1: float = 0.20,
        w_op_tv: float = 0.015,
        w_perc: float = 0.05,
        w_dc: float = 0.0,
        w_lf: float = 0.0,
        w_j0: float = 0.0,
        w_lab: float = 0.0,
        w_grad: float = 0.0,
        w_iter: float = 0.0,
        w_j0_mse: float = 0.0,
        perc_mode: str = "multi",
    ):
        super().__init__()
        self.w_log_mse = w_log_mse
        self.log_eps = log_eps
        self.w_mse = w_mse
        self.w_charb = w_charb
        self.w_ssim5 = w_ssim5
        self.w_ssim11 = w_ssim11
        self.w_edge = w_edge
        self.w_amp = w_amp
        self.w_phase = w_phase
        self.w_j1 = w_j1
        self.w_op_tv = w_op_tv
        self.w_perc = w_perc
        self.w_dc = w_dc
        self.w_lf = w_lf
        self.w_j0 = w_j0
        self.w_lab = w_lab
        self.w_grad = w_grad
        self.w_iter = w_iter
        self.w_j0_mse = w_j0_mse
        self.perc_mode = perc_mode
        self.ssim11 = GaussianSSIM11(channels=3)
        self.vgg_slices = None
        if w_perc > 0.0:
            self._init_vgg()

    def _init_vgg(self):
        from torchvision.models import VGG16_Weights, vgg16

        vgg = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features[:16].eval()
        for p in vgg.parameters():
            p.requires_grad_(False)
        self.vgg_slices = vgg
        self.register_buffer("vgg_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("vgg_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

    def _perceptual(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        p = (pred.clamp(0.0, 1.0) - self.vgg_mean) / self.vgg_std
        t = (target - self.vgg_mean) / self.vgg_std
        if self.perc_mode == "relu3_3":
            p = self.vgg_slices(p)
            with torch.no_grad():
                t = self.vgg_slices(t)
            return F.l1_loss(p, t)
        loss = 0.0
        for idx, layer in enumerate(self.vgg_slices):
            p = layer(p)
            with torch.no_grad():
                t = layer(t)
            if idx in (3, 8, 15):
                loss = loss + F.l1_loss(p, t)
        return loss / 3.0

    def forward(self, pred: torch.Tensor, target: torch.Tensor, raw: torch.Tensor, aux: dict = None):
        pred_f = pred.float()
        tgt_f = target.float()
        raw_f = raw.float()
        err = pred_f - tgt_f

        l_mse = err.square().mean()
        l_charb = torch.sqrt(err.square() + 1e-6).mean()
        total = self.w_mse * l_mse + self.w_charb * l_charb
        if self.w_log_mse > 0.0:
            l_log = (err.square().mean((1, 2, 3)) + self.log_eps).log().mean()
            total = total + self.w_log_mse * l_log

        if self.w_dc > 0.0:
            total = total + self.w_dc * err.mean(dim=(-2, -1)).square().mean()
        if self.w_lf > 0.0:
            total = total + self.w_lf * F.avg_pool2d(err, 16).square().mean()

        pred_c = pred_f.clamp(0.0, 1.0)
        if self.w_ssim5 > 0.0:
            total = total + self.w_ssim5 * (1.0 - local_ssim_5(pred_c, tgt_f))
        if self.w_ssim11 > 0.0:
            total = total + self.w_ssim11 * (1.0 - self.ssim11(pred_c, tgt_f))
        if self.w_edge > 0.0:
            total = total + self.w_edge * trusted_edge_loss(pred_f, tgt_f, raw_f)
        if self.w_grad > 0.0:
            total = total + self.w_grad * l1_grad_loss(pred_f, tgt_f)
        if self.w_lab > 0.0:
            total = total + self.w_lab * F.l1_loss(rgb_to_lab_norm(pred_c), rgb_to_lab_norm(tgt_f))

        if self.w_amp > 0.0 or self.w_phase > 0.0:
            l_amp, l_phase = fourier_amp_phase_loss(pred_f, tgt_f)
            total = total + self.w_amp * l_amp + self.w_phase * l_phase

        if aux is not None:
            if aux.get("j0") is not None:
                j0 = aux["j0"].float()
                if self.w_j0 > 0.0:
                    total = total + self.w_j0 * F.l1_loss(j0, tgt_f)
                if self.w_j0_mse > 0.0:
                    total = total + self.w_j0_mse * F.mse_loss(j0, tgt_f)
                if self.w_dc > 0.0:
                    total = total + 0.25 * self.w_dc * (j0 - tgt_f).mean(dim=(-2, -1)).square().mean()
            if self.w_j1 > 0.0:
                iter_j1s = aux.get("iter_j1s")
                if iter_j1s:
                    j1_loss = sum(F.l1_loss(j1_t.float(), tgt_f) for j1_t in iter_j1s) / len(iter_j1s)
                    total = total + self.w_j1 * j1_loss
                elif aux.get("j1") is not None:
                    j1 = aux["j1"].float()
                    total = total + self.w_j1 * F.l1_loss(j1, tgt_f)
            if self.w_iter > 0.0 and aux.get("iter_preds"):
                iter_preds = aux["iter_preds"]
                iter_loss = 0.0
                for p_mid in iter_preds:
                    pm_f = p_mid.float()
                    e_mid = pm_f - tgt_f
                    iter_loss = iter_loss + (
                        3.0 * torch.sqrt(e_mid.square() + 1e-6).mean()
                        + 10.0 * e_mid.square().mean()
                        + (1.0 - self.ssim11(pm_f.clamp(0.0, 1.0), tgt_f))
                    )
                total = total + self.w_iter * (iter_loss / len(iter_preds))
            if self.w_op_tv > 0.0:
                op_tv = operator_iso_depth_tv(aux)
                if torch.is_tensor(op_tv):
                    total = total + self.w_op_tv * op_tv.to(total.device)

        if self.w_perc > 0.0 and self.vgg_slices is not None:
            total = total + self.w_perc * self._perceptual(pred_f, tgt_f)

        return total
