"""DM-OBNet: Dual-Manifold Operator-Bilateral Multi-Band Network for Underwater Image Enhancement.

Three core innovations over Multiband-A0:
1. Factorized Dual-Manifold 3D Bilateral Multi-Band Operator Field (`DualOpticalGuidance` + 5D `grid_sample`).
2. Water-Conditioned Spectral-Fourier Dual-Stage Operator Cascade (`WaterMomentEncoder` + `CoarseFFTBlock` + 2-Stage Cascade).
3. Shift-Invariant Anisotropic Zero-Phase Directional Sub-Band Transfer (`ShiftInvariantDirectionalBands`).

V2 upgrades (backwards-compatible with V1 checkpoints):
- Normalized & bounded water-moment FiLM (`norm_film=True`).
- Bounded Stage-1 bias + quadratic tone term `q * I * (1 - I)` (`use_quad_tone=True`, `bound_ops=True`).
- Half-resolution (H/2) operator bridge + micro-texture pixel-shuffle residual (`use_half_res_bridge=True`, `use_micro_res=True`).
"""

import torch
from torch import nn
from torch.nn import functional as F

from src.fft_ops import irfft2_ortho, rfft2_ortho


def resize(features: torch.Tensor, size) -> torch.Tensor:
    if features.shape[-2:] == tuple(size):
        return features
    return F.interpolate(features, size=size, mode="bilinear", align_corners=False)


class DualOpticalGuidance(nn.Module):
    """Predicts disentangled luminance (g_lum) and red-attenuation (g_att) guidance maps in (0, 1)."""

    def __init__(self, extra_ch: int = 0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(7 + extra_ch, 16, 1),
            nn.SiLU(),
            nn.Conv2d(16, 2, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, image: torch.Tensor, extra_cues: torch.Tensor = None):
        with torch.autocast(device_type=image.device.type, enabled=False):
            x = image.float().clamp(0.0, 1.0)
            r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
            y = 0.2126 * r + 0.7152 * g + 0.0722 * b
            gb_max = torch.maximum(g, b)
            att_raw = gb_max - r
            c_min = torch.minimum(r, gb_max)
            c_max = torch.maximum(r, gb_max)
            chroma_span = c_max - c_min

            parts = [x, y, att_raw, c_min, chroma_span]
            if extra_cues is not None:
                parts.append(extra_cues.float())
            feat = torch.cat(parts, dim=1)
            delta = self.net(feat)

            anchor_lum = y.clamp(1e-4, 1.0 - 1e-4)
            anchor_att = (0.5 * (att_raw + 1.0)).clamp(1e-4, 1.0 - 1e-4)
            logits_lum = torch.logit(anchor_lum) + delta[:, 0:1]
            logits_att = torch.logit(anchor_att) + delta[:, 1:2]
            return torch.sigmoid(logits_lum), torch.sigmoid(logits_att)


class OpticalAnchorBasis(nn.Module):
    """Zero-parameter physical optical anchors (I_rc, I_st) and 4 illumination-invariant cue maps."""

    def __init__(self):
        super().__init__()
        self.register_buffer("q_pair", torch.tensor([0.02, 0.98], dtype=torch.float32), persistent=False)

    @staticmethod
    def _avg15(t: torch.Tensor) -> torch.Tensor:
        return F.avg_pool2d(F.pad(t, (7, 7, 7, 7), mode="replicate"), 15, stride=1)

    def forward(self, image: torch.Tensor):
        with torch.autocast(device_type=image.device.type, enabled=False):
            x = image.float().clamp(0.0, 1.0)
            b = x.shape[0]
            r, g, b_ch = x[:, 0:1], x[:, 1:2], x[:, 2:3]

            # 1. Adaptive Red/Blue channel compensation + soft Gray-World anchor (I_rc)
            mr = r.mean(dim=(2, 3), keepdim=True)
            mg = g.mean(dim=(2, 3), keepdim=True)
            mb = b_ch.mean(dim=(2, 3), keepdim=True)
            rc = (r + (mg - mr).clamp_min(0.0) * (1.0 - r) * g).clamp(0.0, 1.0)
            bc = (b_ch + (mg - mb).clamp_min(0.0) * (1.0 - b_ch) * g).clamp(0.0, 1.0)
            comp = torch.cat((rc, g, bc), dim=1)
            mc = comp.mean(dim=(2, 3), keepdim=True)
            m_gray = mc.mean(dim=1, keepdim=True)
            gain = (m_gray / (mc + 1e-3)).clamp(0.5, 2.0)
            i_rc = (comp * gain).clamp(0.0, 1.0)

            # 2. Fast 64x64 pooled 2%-98% per-channel percentile contrast normalization (I_st)
            pooled = F.adaptive_avg_pool2d(x, (64, 64)).flatten(2)
            q02, q98 = torch.quantile(pooled, self.q_pair.to(device=pooled.device, dtype=pooled.dtype), dim=-1).unbind(dim=0)
            q02 = q02.view(b, 3, 1, 1)
            q98 = q98.view(b, 3, 1, 1)
            i_st = ((x - q02) / (q98 - q02).clamp_min(0.15)).clamp(0.0, 1.0)

            # 3. 4 illumination-invariant physical cue maps (batched 5-ch 15x15 avg_pool2d)
            lum = 0.2126 * r + 0.7152 * g + 0.0722 * b_ch
            center = lum.mean(dim=(2, 3), keepdim=True).detach()
            centered = lum - center
            avg5 = self._avg15(torch.cat((x, centered, centered.square()), dim=1))
            smooth_rgb, loc_centered, loc_sq = avg5.split((3, 1, 1), dim=1)
            rgb_sum = smooth_rgb.sum(dim=1, keepdim=True) + 1e-3
            r_rel = smooth_rgb[:, 0:1] / rgb_sum
            b_rel = smooth_rgb[:, 2:3] / rgb_sum

            lum_mean = loc_centered + center
            lum_var = (loc_sq - loc_centered.square()).clamp_min(0.0)
            sigma = (lum_var + 1e-6).sqrt() - 1e-3
            weber = sigma / (lum_mean + sigma + 1e-3)
            phys_cues = torch.cat((r_rel, b_rel, lum_mean, weber), dim=1)
            return i_rc, i_st, phys_cues


class WaterMomentEncoder(nn.Module):
    """Extracts 24-dim water-medium radiometric sufficient statistics for global FiLM conditioning."""

    QUANTILES = (0.05, 0.25, 0.50, 0.75, 0.95)

    def __init__(self, width: int, norm_input: bool = False):
        super().__init__()
        self.norm_input = norm_input
        if norm_input:
            self.in_norm = nn.LayerNorm(24)
        self.mlp = nn.Sequential(
            nn.Linear(24, width),
            nn.SiLU(),
            nn.Linear(width, width),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=image.device.type, enabled=False):
            x = image.float()
            b = x.shape[0]
            pooled = F.adaptive_avg_pool2d(x, (64, 64)).flatten(2)
            mean = pooled.mean(dim=-1)
            centered = pooled - mean.unsqueeze(-1)
            std = centered.square().mean(dim=-1).clamp_min(1e-8).sqrt()

            q_tensor = torch.tensor(self.QUANTILES, device=x.device, dtype=x.dtype)
            quants = torch.quantile(pooled, q_tensor, dim=-1).permute(1, 2, 0).reshape(b, 15)

            cov_rg = (centered[:, 0] * centered[:, 1]).mean(dim=-1, keepdim=True)
            cov_rb = (centered[:, 0] * centered[:, 2]).mean(dim=-1, keepdim=True)
            cov_gb = (centered[:, 1] * centered[:, 2]).mean(dim=-1, keepdim=True)

            stats = torch.cat((mean, std, quants, cov_rg, cov_rb, cov_gb), dim=1)
        if self.norm_input:
            stats = self.in_norm(stats)
        return self.mlp(stats)


class WaterConvBlock(nn.Module):
    """Depthwise separable conv block with optional water-statistic FiLM conditioning."""

    def __init__(
        self,
        width: int,
        dilation: int = 1,
        use_film: bool = True,
        film_dim: int = None,
        bound_film: bool = False,
    ):
        super().__init__()
        self.depth = nn.Conv2d(width, width, 3, padding=dilation, dilation=dilation, groups=width)
        self.norm = nn.GroupNorm(4, width)
        self.mix = nn.Conv2d(width, width, 1)
        self.use_film = use_film
        self.bound_film = bound_film
        if use_film:
            in_dim = film_dim if film_dim is not None else width
            self.film = nn.Linear(in_dim, 2 * width)
            nn.init.zeros_(self.film.weight)
            nn.init.zeros_(self.film.bias)

    def forward(self, x: torch.Tensor, w_emb: torch.Tensor = None) -> torch.Tensor:
        h = self.norm(self.depth(x))
        if self.use_film and w_emb is not None:
            scale, shift = self.film(w_emb).chunk(2, dim=1)
            if self.bound_film:
                scale = 0.5 * scale.tanh()
                shift = 0.5 * shift.tanh()
            h = h * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
        return x + self.mix(F.silu(h))


class GatedWaterBlock(nn.Module):
    """Water-conditioned SimpleGate + 1D-ECA block for sharper local contrast and structure."""

    def __init__(
        self,
        width: int,
        dilation: int = 1,
        use_film: bool = True,
        film_dim: int = None,
        bound_film: bool = False,
    ):
        super().__init__()
        self.norm = nn.GroupNorm(4, width)
        self.depth = nn.Conv2d(width, width, 3, padding=dilation, dilation=dilation, groups=width)
        self.pw1 = nn.Conv2d(width, 2 * width, 1)
        self.eca = nn.Conv1d(1, 1, kernel_size=3, padding=1, bias=False)
        self.pw2 = nn.Conv2d(width, width, 1)
        self.beta = nn.Parameter(torch.full((1, width, 1, 1), 0.1))
        self.use_film = use_film
        self.bound_film = bound_film
        if use_film:
            in_dim = film_dim if film_dim is not None else width
            self.film = nn.Linear(in_dim, 2 * width)
            nn.init.zeros_(self.film.weight)
            nn.init.zeros_(self.film.bias)

    def forward(self, x: torch.Tensor, w_emb: torch.Tensor = None) -> torch.Tensor:
        h = self.norm(self.depth(x))
        if self.use_film and w_emb is not None:
            scale, shift = self.film(w_emb).chunk(2, dim=1)
            if self.bound_film:
                scale = 0.5 * scale.tanh()
                shift = 0.5 * shift.tanh()
            h = h * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
        h1, h2 = self.pw1(h).chunk(2, dim=1)
        h = h1 * h2
        attn = self.eca(h.mean(dim=(-2, -1)).unsqueeze(1)).sigmoid().squeeze(1)
        h = h * attn[:, :, None, None]
        return x + self.beta * self.pw2(h)


def make_downsampler(in_ch: int, out_ch: int, sep: bool = False) -> nn.Module:
    if sep:
        return nn.Sequential(
            nn.Conv2d(in_ch, in_ch, 3, stride=2, padding=1, groups=in_ch),
            nn.Conv2d(in_ch, out_ch, 1),
        )
    return nn.Conv2d(in_ch, out_ch, 3, stride=2, padding=1)


class CoarseFFTBlock(nn.Module):
    """Global spectral-domain 1x1 mixing in 2D RFFT space on coarse grids (FP32)."""

    def __init__(self, width: int, bottleneck: bool = False):
        super().__init__()
        mid = width if bottleneck else 2 * width
        self.spec_mlp = nn.Sequential(
            nn.Conv2d(2 * width, mid, 1),
            nn.SiLU(),
            nn.Conv2d(mid, 2 * width, 1),
        )
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        with torch.autocast(device_type=x.device.type, enabled=False):
            xf = x.float()
            fr, fi = rfft2_ortho(xf)
            spec = torch.cat((fr, fi), dim=1)
            spec = self.spec_mlp(spec)
            re, im = spec.chunk(2, dim=1)
            out = irfft2_ortho(re, im, h, w)
        return x + self.gamma.to(x.dtype) * out.to(x.dtype)


class GlobalRadiometricPrior(nn.Module):
    """Predicts image-wide affine + bias + quadratic tone prior from water stats & bottleneck features."""

    def __init__(
        self,
        feat_dim: int,
        film_dim: int = 0,
        max_affine_delta: float = 2.0,
        use_quad_tone: bool = True,
        soft_bound_ops: bool = True,
        bound_ops: bool = False,
    ):
        super().__init__()
        self.max_affine_delta = max_affine_delta
        self.use_quad_tone = use_quad_tone
        self.soft_bound_ops = soft_bound_ops
        self.bound_ops = bound_ops
        in_dim = film_dim + 2 * feat_dim
        out_dim = 15 if use_quad_tone else 12
        self.fc = nn.Sequential(
            nn.Linear(in_dim, feat_dim),
            nn.SiLU(),
            nn.Linear(feat_dim, out_dim),
        )
        nn.init.zeros_(self.fc[-1].weight)
        nn.init.zeros_(self.fc[-1].bias)

    def forward(self, img_f: torch.Tensor, e3: torch.Tensor, w_emb: torch.Tensor = None) -> torch.Tensor:
        with torch.autocast(device_type=img_f.device.type, enabled=False):
            e3f = e3.float()
            gap = e3f.mean(dim=(-2, -1))
            gmp = e3f.amax(dim=(-2, -1))
            parts = [w_emb.float(), gap, gmp] if w_emb is not None else [gap, gmp]
            p = self.fc(torch.cat(parts, dim=1))
            b = img_f.shape[0]
            delta_mat = self.max_affine_delta * p[:, :9].tanh().view(b, 3, 3, 1, 1)
            eye3 = torch.eye(3, device=img_f.device, dtype=img_f.dtype).view(1, 3, 3, 1, 1)
            mat_a = eye3 + delta_mat
            if self.soft_bound_ops:
                bias_b = 1.5 * p[:, 9:12].tanh().view(b, 3, 1, 1)
            elif self.bound_ops:
                bias_b = p[:, 9:12].tanh().view(b, 3, 1, 1)
            else:
                bias_b = p[:, 9:12].view(b, 3, 1, 1)
            j0 = (mat_a * img_f[:, None]).sum(dim=2) + bias_b
            if self.use_quad_tone:
                quad_q = (1.5 * p[:, 12:15].tanh() if self.soft_bound_ops else p[:, 12:15].tanh()).view(b, 3, 1, 1)
                j0 = j0 + quad_q * img_f * (1.0 - img_f)
            return j0


class CoarseNonLocalBlock(nn.Module):
    """Resolution-safe 4-head non-local self-attention on coarse grids (<= max_grid)."""

    def __init__(self, width: int, num_heads: int = 4, max_grid: int = 16):
        super().__init__()
        if width % num_heads != 0:
            raise ValueError("width must be divisible by num_heads for CoarseNonLocalBlock")
        self.num_heads = num_heads
        self.head_dim = width // num_heads
        self.max_grid = max_grid
        self.pos_dw = nn.Conv2d(width, width, 3, padding=1, groups=width)
        self.norm = nn.GroupNorm(4, width)
        self.qkv = nn.Conv2d(width, 3 * width, 1)
        self.proj = nn.Conv2d(width, width, 1)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        z = F.adaptive_avg_pool2d(x, (min(h, self.max_grid), min(w, self.max_grid))) if (h > self.max_grid or w > self.max_grid) else x
        with torch.autocast(device_type=x.device.type, enabled=False):
            zf = z.float()
            zf = zf + self.pos_dw(zf)
            zn = self.norm(zf)
            b, c, hz, wz = zn.shape
            n_tok = hz * wz
            q, k, v = self.qkv(zn).view(b, 3, self.num_heads, self.head_dim, n_tok).unbind(dim=1)
            q_t = q.transpose(-2, -1)
            attn = torch.matmul(q_t, k) * (self.head_dim ** -0.5)
            attn = attn.softmax(dim=-1)
            out = torch.matmul(v, attn.transpose(-2, -1)).reshape(b, c, hz, wz)
            out = self.proj(out)
            if (hz, wz) != (h, w):
                out = resize(out, (h, w))
        return x + self.gamma.to(x.dtype) * out.to(x.dtype)


class FullResDetailHead(nn.Module):
    """Fast 3-kernel norm-free full-resolution (HxW) residual detail refinement head."""

    def __init__(self, in_ch: int, hidden_ch: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, hidden_ch, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_ch, hidden_ch, 3, padding=1, groups=hidden_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_ch, 3, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ShiftInvariantDirectionalBands(nn.Module):
    """Undecimated a trous binomial pyramid + zero-phase 2nd-order anisotropic Hessian bands."""

    def __init__(self, use_directional: bool = True, band_type: str = "atrous"):
        super().__init__()
        self.use_directional = use_directional
        self.band_type = band_type
        self.n_bands = 8 if (band_type == "atrous" and use_directional) else 3

        k1d = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0], dtype=torch.float32) / 16.0
        self.register_buffer("k_h", k1d.view(1, 1, 1, 5).repeat(3, 1, 1, 1), persistent=False)
        self.register_buffer("k_v", k1d.view(1, 1, 5, 1).repeat(3, 1, 1, 1), persistent=False)

        k_xx = torch.tensor([[0.0, 0.0, 0.0], [1.0, -2.0, 1.0], [0.0, 0.0, 0.0]], dtype=torch.float32) / 4.0
        k_yy = torch.tensor([[0.0, 1.0, 0.0], [0.0, -2.0, 0.0], [0.0, 1.0, 0.0]], dtype=torch.float32) / 4.0
        k_xy = torch.tensor([[1.0, 0.0, -1.0], [0.0, 0.0, 0.0], [-1.0, 0.0, 1.0]], dtype=torch.float32) / 4.0
        self.register_buffer("k_xx", k_xx.view(1, 1, 3, 3).repeat(3, 1, 1, 1), persistent=False)
        self.register_buffer("k_yy", k_yy.view(1, 1, 3, 3).repeat(3, 1, 1, 1), persistent=False)
        self.register_buffer("k_xy", k_xy.view(1, 1, 3, 3).repeat(3, 1, 1, 1), persistent=False)

    def _atrous_smooth(self, x: torch.Tensor, dilation: int) -> torch.Tensor:
        p = 2 * dilation
        xh = F.pad(x, (p, p, 0, 0), mode="reflect")
        xh = F.conv2d(xh, self.k_h, dilation=(1, dilation), groups=3)
        xv = F.pad(xh, (0, 0, p, p), mode="reflect")
        return F.conv2d(xv, self.k_v, dilation=(dilation, 1), groups=3)

    def _hessian(self, x: torch.Tensor, kernel: torch.Tensor, dilation: int = 1) -> torch.Tensor:
        xp = F.pad(x, (dilation, dilation, dilation, dilation), mode="reflect")
        return F.conv2d(xp, kernel, dilation=dilation, groups=3)

    def forward(self, x: torch.Tensor):
        with torch.autocast(device_type=x.device.type, enabled=False):
            xf = x.float()
            if self.band_type == "pool":
                size = xf.shape[-2:]
                fine = xf
                bands = []
                for stride in (2, 4, 8):
                    blur = resize(F.avg_pool2d(xf, stride), size)
                    bands.append(fine - blur)
                    fine = blur
                return bands

            l1 = self._atrous_smooth(xf, 1)
            l2 = self._atrous_smooth(l1, 2)
            l3 = self._atrous_smooth(l2, 4)
            bands = [xf - l1, l1 - l2, l2 - l3]
            if self.use_directional:
                bands.extend([
                    self._hessian(xf, self.k_xx, 1),
                    self._hessian(xf, self.k_yy, 1),
                    self._hessian(xf, self.k_xy, 1),
                    self._hessian(l1, self.k_xx, 2),
                    self._hessian(l1, self.k_yy, 2),
                ])
            return bands


class DMOBNet(nn.Module):
    """Dual-Manifold Operator-Bilateral Multi-Band Network (V1 & V2)."""

    def __init__(
        self,
        width: int = 56,
        num_bins: int = 8,
        max_affine_delta: float = 2.0,
        max_band_gain: float = 2.0,
        use_dual_manifold: bool = True,
        use_water_film: bool = True,
        use_coarse_fft: bool = True,
        use_cascade: bool = True,
        use_directional: bool = True,
        band_type: str = "atrous",
        # V2/V3 upgrades (default False for backwards compatibility with V1 checkpoints)
        norm_film: bool = False,
        use_quad_tone: bool = False,
        bound_ops: bool = False,
        soft_bound_ops: bool = False,
        use_half_res_bridge: bool = False,
        width_hi: int = 32,
        use_micro_res: bool = False,
        use_parallel_refiner: bool = False,
        refiner_width: int = 32,
        fft_bottleneck: bool = False,
        refiner_guided: bool = False,
        use_gated_blocks: bool = False,
        sep_down: bool = False,
        film_dim: int = None,
        u_refiner: bool = False,
        use_global_prior: bool = False,
        use_coarse_nl: bool = False,
        use_s2_nl: bool = False,
        hybrid_gated_refiner: bool = False,
        u_refiner_compact: bool = False,
        full_res_head: bool = False,
        full_res_width: int = 16,
        use_optical_anchors: bool = False,
        use_full_res_skip: bool = False,
    ):
        super().__init__()
        if (
            width % 4 != 0
            or (use_half_res_bridge and width_hi % 4 != 0)
            or ((use_parallel_refiner or u_refiner) and refiner_width % 4 != 0)
            or (full_res_head and full_res_width % 4 != 0)
        ):
            raise ValueError("width, width_hi, refiner_width, and full_res_width must be divisible by 4 for GroupNorm(4, C)")
        if num_bins < 2 or num_bins % 2 != 0:
            raise ValueError("num_bins must be an even integer >= 2")

        self.width = width
        self.num_bins = num_bins
        self.fine_bins = num_bins // 2
        self.max_affine_delta = max_affine_delta
        self.max_band_gain = max_band_gain
        self.use_dual_manifold = use_dual_manifold
        self.use_water_film = use_water_film
        self.use_coarse_fft = use_coarse_fft
        self.use_cascade = use_cascade
        self.use_directional = use_directional
        self.band_type = band_type
        self.norm_film = norm_film
        self.use_quad_tone = use_quad_tone
        self.bound_ops = bound_ops
        self.soft_bound_ops = soft_bound_ops
        self.use_half_res_bridge = use_half_res_bridge
        self.width_hi = width_hi
        self.use_micro_res = use_micro_res
        self.use_parallel_refiner = use_parallel_refiner
        self.refiner_width = refiner_width
        self.fft_bottleneck = fft_bottleneck
        self.refiner_guided = refiner_guided
        self.use_gated_blocks = use_gated_blocks
        self.sep_down = sep_down
        self.film_dim = film_dim
        self.u_refiner = u_refiner
        self.use_global_prior = use_global_prior
        self.use_coarse_nl = use_coarse_nl
        self.use_s2_nl = use_s2_nl
        self.hybrid_gated_refiner = hybrid_gated_refiner
        self.u_refiner_compact = u_refiner_compact
        self.full_res_head = full_res_head
        self.full_res_width = full_res_width
        self.use_optical_anchors = use_optical_anchors
        self.use_full_res_skip = use_full_res_skip

        eff_film_dim = film_dim if film_dim is not None else width
        BlockCls = GatedWaterBlock if use_gated_blocks else WaterConvBlock
        RefinerBlockCls = GatedWaterBlock if (use_gated_blocks or hybrid_gated_refiner) else WaterConvBlock

        if use_optical_anchors:
            self.optical_anchors = OpticalAnchorBasis()
        if use_dual_manifold:
            self.guidance = DualOpticalGuidance(extra_ch=4 if use_optical_anchors else 0)
        if use_water_film:
            self.water_encoder = WaterMomentEncoder(eff_film_dim, norm_input=norm_film)
        if use_full_res_skip:
            hi_enc_in = 7 if use_optical_anchors else 3
            self.hi_enc = nn.Sequential(
                nn.Conv2d(hi_enc_in, 8, 3, padding=1),
                nn.SiLU(inplace=True),
            )

        # Stage 1: Coarse 3-scale encoder-decoder
        self.s1_stem = nn.Conv2d(54 + (10 if use_optical_anchors else 0), width, 3, padding=1)
        self.s1_e1 = nn.ModuleList([
            BlockCls(width, 1, use_water_film, film_dim=eff_film_dim, bound_film=norm_film),
            BlockCls(width, 2, use_water_film, film_dim=eff_film_dim, bound_film=norm_film),
        ])
        self.s1_down1 = make_downsampler(width, width, sep=sep_down)
        self.s1_e2 = nn.ModuleList([
            BlockCls(width, 1, use_water_film, film_dim=eff_film_dim, bound_film=norm_film),
            BlockCls(width, 2, use_water_film, film_dim=eff_film_dim, bound_film=norm_film),
        ])
        self.s1_fft2 = CoarseFFTBlock(width, bottleneck=fft_bottleneck) if use_coarse_fft else nn.Identity()
        self.s1_down2 = make_downsampler(width, width, sep=sep_down)
        self.s1_e3 = nn.ModuleList([
            BlockCls(width, 1, use_water_film, film_dim=eff_film_dim, bound_film=norm_film),
            BlockCls(width, 2, use_water_film, film_dim=eff_film_dim, bound_film=norm_film),
        ])
        self.s1_fft3 = CoarseFFTBlock(width, bottleneck=fft_bottleneck) if use_coarse_fft else nn.Identity()
        self.s1_nl3 = CoarseNonLocalBlock(width) if use_coarse_nl else nn.Identity()
        self.s1_summary = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(width, width, 1), nn.SiLU())
        if use_global_prior:
            self.global_prior = GlobalRadiometricPrior(
                feat_dim=width,
                film_dim=eff_film_dim if use_water_film else 0,
                max_affine_delta=max_affine_delta,
                use_quad_tone=use_quad_tone,
                soft_bound_ops=soft_bound_ops,
                bound_ops=bound_ops,
            )
        self.s1_fuse2 = nn.Conv2d(2 * width, width, 1)
        self.s1_d2 = BlockCls(width, 1, use_water_film, film_dim=eff_film_dim, bound_film=norm_film)
        self.s1_fuse1 = nn.Conv2d(2 * width, width, 1)
        self.s1_d1 = BlockCls(width, 1, use_water_film, film_dim=eff_film_dim, bound_film=norm_film)

        s1_ch_per_bin = (15 if use_quad_tone else 12) + (6 if use_optical_anchors else 0)
        s1_out_ch = (2 * s1_ch_per_bin * num_bins) if use_dual_manifold else s1_ch_per_bin
        self.s1_head = nn.Sequential(
            nn.Conv2d(width, width, 1),
            nn.SiLU(),
            nn.Conv2d(width, s1_out_ch, 1),
        )
        nn.init.zeros_(self.s1_head[-1].weight)
        nn.init.zeros_(self.s1_head[-1].bias)

        # Stage 2: Feedback-aware spectral detail & directional transfer
        self.basis = ShiftInvariantDirectionalBands(use_directional=use_directional, band_type=band_type)
        n_bands = self.basis.n_bands

        self.s2_fuse_in = nn.Conv2d(48 + width, width, 1)
        self.s2_local = nn.ModuleList([
            BlockCls(width, 1, use_water_film, film_dim=eff_film_dim, bound_film=norm_film),
            BlockCls(width, 2, use_water_film, film_dim=eff_film_dim, bound_film=norm_film),
        ])
        self.s2_down = make_downsampler(width, width, sep=sep_down)
        self.s2_ctx = BlockCls(width, 1, use_water_film, film_dim=eff_film_dim, bound_film=norm_film)
        self.s2_fft = CoarseFFTBlock(width, bottleneck=fft_bottleneck) if use_coarse_fft else nn.Identity()
        self.s2_nl = CoarseNonLocalBlock(width) if use_s2_nl else nn.Identity()
        self.s2_fuse_out = nn.Conv2d(2 * width, width, 1)

        if use_half_res_bridge:
            self.hi_fuse = nn.Conv2d(width + 12, width_hi, 1)
            self.hi_blocks = nn.ModuleList([
                BlockCls(width_hi, 1, use_water_film, film_dim=eff_film_dim, bound_film=norm_film),
                BlockCls(width_hi, 2, use_water_film, film_dim=eff_film_dim, bound_film=norm_film),
            ])
            s2_head_in = width_hi
        else:
            s2_head_in = width

        if use_dual_manifold:
            s2_out_ch = 3 * self.fine_bins + 9 * n_bands + n_bands * self.fine_bins
        else:
            s2_out_ch = 3 + 9 * n_bands + n_bands
        self.s2_head = nn.Sequential(
            nn.Conv2d(s2_head_in, s2_head_in, 1),
            nn.SiLU(),
            nn.Conv2d(s2_head_in, s2_out_ch, 1),
        )
        nn.init.zeros_(self.s2_head[-1].weight)
        nn.init.zeros_(self.s2_head[-1].bias)

        if use_micro_res:
            micro_ch = 12 if use_half_res_bridge else 48
            self.micro_head = nn.Conv2d(s2_head_in, micro_ch, 1)
            nn.init.zeros_(self.micro_head.weight)
            nn.init.zeros_(self.micro_head.bias)

        if u_refiner:
            ur_in_ch = ((32 if use_dual_manifold else 24) if u_refiner_compact else 24) + (8 if use_full_res_skip else 0)
            self.ur_stem = nn.Conv2d(ur_in_ch, refiner_width, 1)
            if u_refiner_compact:
                self.ur_enc = nn.ModuleList([
                    RefinerBlockCls(refiner_width, 1, use_water_film, film_dim=eff_film_dim, bound_film=norm_film),
                ])
                self.ur_down = make_downsampler(refiner_width, refiner_width, sep=True)
                self.ur_fuse_lo = nn.Conv2d(refiner_width + width, refiner_width, 1)
                self.ur_mid = nn.ModuleList([
                    RefinerBlockCls(refiner_width, 1, use_water_film, film_dim=eff_film_dim, bound_film=norm_film),
                    RefinerBlockCls(refiner_width, 2, use_water_film, film_dim=eff_film_dim, bound_film=norm_film),
                ])
                self.ur_fuse_hi = nn.Conv2d(2 * refiner_width, refiner_width, 1)
                self.ur_dec = nn.ModuleList([
                    RefinerBlockCls(refiner_width, 1, use_water_film, film_dim=eff_film_dim, bound_film=norm_film),
                ])
            else:
                self.ur_enc = nn.ModuleList([
                    RefinerBlockCls(refiner_width, 1, use_water_film, film_dim=eff_film_dim, bound_film=norm_film),
                    RefinerBlockCls(refiner_width, 2, use_water_film, film_dim=eff_film_dim, bound_film=norm_film),
                ])
                self.ur_down = make_downsampler(refiner_width, refiner_width, sep=True)
                self.ur_fuse_lo = nn.Conv2d(refiner_width + width, refiner_width, 1)
                self.ur_mid = nn.ModuleList([
                    RefinerBlockCls(refiner_width, 1, use_water_film, film_dim=eff_film_dim, bound_film=norm_film),
                    RefinerBlockCls(refiner_width, 2, use_water_film, film_dim=eff_film_dim, bound_film=norm_film),
                ])
                self.ur_fuse_hi = nn.Conv2d(2 * refiner_width, refiner_width, 1)
                self.ur_dec = nn.ModuleList([
                    RefinerBlockCls(refiner_width, 1, use_water_film, film_dim=eff_film_dim, bound_film=norm_film),
                    RefinerBlockCls(refiner_width, 2, use_water_film, film_dim=eff_film_dim, bound_film=norm_film),
                ])
            self.ur_head = nn.Conv2d(refiner_width, 24, 1)
            nn.init.zeros_(self.ur_head.weight)
            nn.init.zeros_(self.ur_head.bias)
            if full_res_head:
                self.ur_to_full = nn.Conv2d(refiner_width, 32, 1)
                fr_in_ch = (16 if use_dual_manifold else 14) + (8 if use_full_res_skip else 0)
                self.full_head = FullResDetailHead(fr_in_ch, hidden_ch=full_res_width)
        elif use_parallel_refiner:
            refiner_in_ch = (24 + (8 if use_dual_manifold else 0) + width) if refiner_guided else (12 + width)
            self.refiner_fuse = nn.Conv2d(refiner_in_ch, refiner_width, 1)
            self.refiner_blocks = nn.ModuleList([
                BlockCls(refiner_width, 1, use_water_film, film_dim=eff_film_dim, bound_film=norm_film),
                BlockCls(refiner_width, 2, use_water_film, film_dim=eff_film_dim, bound_film=norm_film),
            ])
            self.refiner_head = nn.Conv2d(refiner_width, 12, 1)
            nn.init.zeros_(self.refiner_head.weight)
            nn.init.zeros_(self.refiner_head.bias)

        self._xy_cache = {}

    def _get_xy_grid(self, batch: int, h: int, w: int, device, dtype) -> torch.Tensor:
        key = (h, w, device, dtype)
        if key not in self._xy_cache:
            with torch.inference_mode(False), torch.no_grad():
                yy = (torch.arange(h, device=device, dtype=dtype) + 0.5) / h * 2.0 - 1.0
                xx = (torch.arange(w, device=device, dtype=dtype) + 0.5) / w * 2.0 - 1.0
                gy, gx = torch.meshgrid(yy, xx, indexing="ij")
                self._xy_cache[key] = torch.stack((gx, gy), dim=-1)[None, None].clone()
        return self._xy_cache[key].expand(batch, -1, -1, -1, -1)

    def _slice_bilateral(self, grid_5d: torch.Tensor, guidance: torch.Tensor) -> torch.Tensor:
        b, _, h, w = guidance.shape
        xy = self._get_xy_grid(b, h, w, grid_5d.device, grid_5d.dtype)
        gz = (2.0 * guidance - 1.0).permute(0, 2, 3, 1).unsqueeze(1)
        sample_grid = torch.cat((xy, gz), dim=-1)
        sliced = F.grid_sample(
            grid_5d,
            sample_grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )
        return sliced.squeeze(2)

    @staticmethod
    def _run_blocks(blocks: nn.ModuleList, x: torch.Tensor, w_emb: torch.Tensor) -> torch.Tensor:
        for blk in blocks:
            x = blk(x, w_emb)
        return x

    def forward(self, image: torch.Tensor, return_aux: bool = False):
        b, _, h, w = image.shape
        w_emb = self.water_encoder(image) if self.use_water_film else None

        if self.use_optical_anchors:
            i_rc, i_st, phys_cues = self.optical_anchors(image)
        else:
            i_rc = i_st = phys_cues = None

        if self.use_dual_manifold:
            g_lum, g_att = self.guidance(image, phys_cues)
        else:
            g_lum = g_att = None

        hi_feat = None
        if self.use_full_res_skip:
            hi_in = torch.cat((2.0 * image - 1.0, 2.0 * phys_cues.to(image.dtype) - 1.0), dim=1) if self.use_optical_anchors else (2.0 * image - 1.0)
            hi_feat = self.hi_enc(hi_in)

        packed = F.pixel_unshuffle(image, 4)
        scene = packed.unflatten(1, (3, 16)).mean(dim=2).mean(dim=(-2, -1), keepdim=True).expand(-1, -1, *packed.shape[-2:])
        c_r, c_g, c_b = image[:, 0:1], image[:, 1:2], image[:, 2:3]
        c_y = 0.2126 * c_r + 0.7152 * c_g + 0.0722 * c_b
        c_gb = torch.maximum(c_g, c_b)
        c_cues = F.avg_pool2d(torch.cat((c_y, c_gb - c_r, torch.minimum(c_r, c_gb)), dim=1), 4)
        stem_parts = [2.0 * packed - 1.0, 2.0 * scene - 1.0, 2.0 * c_cues - 1.0]
        if self.use_optical_anchors:
            img_raw_f = image.float()
            stem_parts.extend([
                (2.0 * F.avg_pool2d(phys_cues, 4) - 1.0).to(image.dtype),
                F.avg_pool2d(i_rc - img_raw_f, 4).to(image.dtype),
                F.avg_pool2d(i_st - img_raw_f, 4).to(image.dtype),
            ])
        stem_in = torch.cat(stem_parts, dim=1)

        # Stage 1
        e1 = self._run_blocks(self.s1_e1, self.s1_stem(stem_in), w_emb)
        e2 = self.s1_fft2(self._run_blocks(self.s1_e2, self.s1_down1(e1), w_emb))
        e3 = self.s1_nl3(self.s1_fft3(self._run_blocks(self.s1_e3, self.s1_down2(e2), w_emb)))
        e3 = e3 + self.s1_summary(e3)

        d2 = self.s1_d2(self.s1_fuse2(torch.cat((e2, resize(e3, e2.shape[-2:])), dim=1)), w_emb)
        feat_s1 = self.s1_d1(self.s1_fuse1(torch.cat((e1, resize(d2, e1.shape[-2:])), dim=1)), w_emb)
        raw_s1 = self.s1_head(feat_s1)

        s1_ch_per_bin = (15 if self.use_quad_tone else 12) + (6 if self.use_optical_anchors else 0)
        with torch.autocast(device_type=image.device.type, enabled=False):
            img_f = image.float()
            j0 = self.global_prior(img_f, e3, w_emb) if self.use_global_prior else None
            base_s1 = j0 if self.use_global_prior else img_f
            s1_f = raw_s1.float()
            hg1, wg1 = s1_f.shape[-2:]
            if self.use_dual_manifold:
                grid_lum, grid_att = s1_f.chunk(2, dim=1)
                grid_lum = grid_lum.view(b, s1_ch_per_bin, self.num_bins, hg1, wg1)
                grid_att = grid_att.view(b, s1_ch_per_bin, self.num_bins, hg1, wg1)
                aff = self._slice_bilateral(grid_lum, g_lum) + self._slice_bilateral(grid_att, g_att)
            else:
                grid_lum = grid_att = None
                aff = resize(s1_f, (h, w))

            delta_mat = self.max_affine_delta * aff[:, :9].tanh().unflatten(1, (3, 3))
            eye3 = torch.eye(3, device=img_f.device, dtype=img_f.dtype).view(1, 3, 3, 1, 1)
            mat_a = eye3 + delta_mat
            if self.soft_bound_ops:
                bias_b = 1.5 * aff[:, 9:12].tanh()
            elif self.bound_ops:
                bias_b = aff[:, 9:12].tanh()
            else:
                bias_b = aff[:, 9:12]
            j1_tilde = (mat_a * base_s1[:, None]).sum(dim=2) + bias_b
            if self.use_quad_tone:
                quad_q = (1.5 * aff[:, 12:15].tanh()) if self.soft_bound_ops else aff[:, 12:15].tanh()
                j1_tilde = j1_tilde + quad_q * base_s1 * (1.0 - base_s1)
            if self.use_optical_anchors:
                w_rc = 1.5 * aff[:, -6:-3].tanh()
                w_st = 1.5 * aff[:, -3:].tanh()
                j1_tilde = j1_tilde + w_rc * (i_rc - base_s1) + w_st * (i_st - base_s1)

        # Stage 2
        s2_img = j1_tilde if self.use_cascade else img_f
        packed_s2 = F.pixel_unshuffle(s2_img.to(feat_s1.dtype), 4)
        s2_in = self.s2_fuse_in(torch.cat((2.0 * packed_s2 - 1.0, feat_s1), dim=1))
        s2_loc = self._run_blocks(self.s2_local, s2_in, w_emb)
        s2_ctx = self.s2_nl(self.s2_fft(self.s2_ctx(self.s2_down(s2_loc), w_emb)))
        feat_s2 = self.s2_fuse_out(torch.cat((s2_loc, resize(s2_ctx, s2_loc.shape[-2:])), dim=1))

        if self.use_half_res_bridge:
            packed_hi = F.pixel_unshuffle(s2_img.to(feat_s2.dtype), 2)
            feat_hi = self.hi_fuse(torch.cat((resize(feat_s2, packed_hi.shape[-2:]), 2.0 * packed_hi - 1.0), dim=1))
            feat_s2_out = self._run_blocks(self.hi_blocks, feat_hi, w_emb)
            upscale = 2
        else:
            feat_s2_out = feat_s2
            upscale = 4

        raw_s2 = self.s2_head(feat_s2_out)
        raw_micro = self.micro_head(feat_s2_out) if self.use_micro_res else None
        bands = self.basis(s2_img)
        n_bands = self.basis.n_bands

        with torch.autocast(device_type=image.device.type, enabled=False):
            s2_f = raw_s2.float()
            hg2, wg2 = s2_f.shape[-2:]
            if self.use_dual_manifold:
                c2_end = 3 * self.fine_bins
                m_end = c2_end + 9 * n_bands
                grid_c2 = s2_f[:, :c2_end].view(b, 3, self.fine_bins, hg2, wg2)
                delta_c2 = self._slice_bilateral(grid_c2, g_att)
                mats_coarse = s2_f[:, c2_end:m_end]
                grid_gate = s2_f[:, m_end:].view(b, n_bands, self.fine_bins, hg2, wg2)
                gates = 2.0 * torch.sigmoid(self._slice_bilateral(grid_gate, g_att))
            else:
                delta_c2 = resize(s2_f[:, :3], (h, w))
                mats_coarse = s2_f[:, 3 : 3 + 9 * n_bands]
                gates = 2.0 * torch.sigmoid(resize(s2_f[:, 3 + 9 * n_bands :], (h, w)))

            if self.soft_bound_ops:
                delta_c2 = 1.0 * delta_c2.tanh()
            elif self.bound_ops:
                delta_c2 = 0.5 * delta_c2.tanh()

            detail = torch.zeros_like(img_f)
            for k, (band, mat_k) in enumerate(zip(bands, mats_coarse.split(9, dim=1))):
                mat_up = (self.max_band_gain * resize(mat_k, (h, w)).tanh()).unflatten(1, (3, 3))
                transferred = (mat_up * band[:, None]).sum(dim=2)
                detail = detail + gates[:, k : k + 1] * transferred

            out = j1_tilde + delta_c2 + detail
            if self.use_micro_res:
                micro = F.pixel_shuffle(raw_micro.float(), upscale)
                out = out + 0.25 * micro.tanh()

        if self.u_refiner:
            p_out = F.pixel_unshuffle(out.to(feat_s2.dtype), 2)
            p_raw = F.pixel_unshuffle(img_f.to(feat_s2.dtype), 2)
            r_parts = [2.0 * p_out - 1.0, 2.0 * p_raw - 1.0]
            if self.u_refiner_compact and self.use_dual_manifold:
                r_parts.append(F.pixel_unshuffle(g_lum.to(feat_s2.dtype), 2))
                r_parts.append(F.pixel_unshuffle(g_att.to(feat_s2.dtype), 2))
            if self.use_full_res_skip:
                r_parts.append(F.avg_pool2d(hi_feat.to(feat_s2.dtype), 2))
            r_in = torch.cat(r_parts, dim=1)
            r_hi1 = self._run_blocks(self.ur_enc, self.ur_stem(r_in), w_emb)
            r_lo_in = torch.cat((self.ur_down(r_hi1), feat_s2), dim=1)
            r_lo = self._run_blocks(self.ur_mid, self.ur_fuse_lo(r_lo_in), w_emb)
            r_hi2 = self._run_blocks(
                self.ur_dec,
                self.ur_fuse_hi(torch.cat((r_hi1, resize(r_lo, r_hi1.shape[-2:])), dim=1)),
                w_emb,
            )
            raw_ur = self.ur_head(r_hi2)
            with torch.autocast(device_type=image.device.type, enabled=False):
                ur_add, ur_gain = raw_ur.float().chunk(2, dim=1)
                add_full = F.pixel_shuffle(ur_add, 2).tanh()
                gain_full = F.pixel_shuffle(ur_gain, 2).tanh()
                out = out * (1.0 + 0.25 * gain_full) + 0.5 * add_full
            if self.full_res_head:
                up_feat = F.pixel_shuffle(self.ur_to_full(r_hi2), 2)
                fr_parts = [up_feat, 2.0 * out.to(up_feat.dtype) - 1.0, 2.0 * img_f.to(up_feat.dtype) - 1.0]
                if self.use_dual_manifold:
                    fr_parts.extend([g_lum.to(up_feat.dtype), g_att.to(up_feat.dtype)])
                if self.use_full_res_skip:
                    fr_parts.append(hi_feat.to(up_feat.dtype))
                raw_full = self.full_head(torch.cat(fr_parts, dim=1))
                with torch.autocast(device_type=image.device.type, enabled=False):
                    out = out + 0.35 * raw_full.float().tanh()
        elif self.use_parallel_refiner:
            packed_ref = F.pixel_unshuffle(out.to(feat_s2.dtype), 2)
            parts = [2.0 * packed_ref - 1.0]
            if self.refiner_guided:
                parts.append(F.pixel_unshuffle((out - img_f).to(feat_s2.dtype), 2))
                if self.use_dual_manifold:
                    parts.append(F.pixel_unshuffle(g_lum.to(feat_s2.dtype), 2))
                    parts.append(F.pixel_unshuffle(g_att.to(feat_s2.dtype), 2))
            parts.append(resize(feat_s2, packed_ref.shape[-2:]))
            ref_in = torch.cat(parts, dim=1)
            ref_feat = self._run_blocks(self.refiner_blocks, self.refiner_fuse(ref_in), w_emb)
            raw_ref = self.refiner_head(ref_feat)
            with torch.autocast(device_type=image.device.type, enabled=False):
                out = out + 0.5 * F.pixel_shuffle(raw_ref.float(), 2).tanh()

        if return_aux:
            aux = {
                "j0": j0,
                "j1": j1_tilde,
                "grid_lum": grid_lum,
                "grid_att": grid_att,
                "g_lum": g_lum,
                "g_att": g_att,
            }
            return out, aux
        return out


def build_dm_obnet(**kwargs) -> DMOBNet:
    return DMOBNet(**kwargs)
