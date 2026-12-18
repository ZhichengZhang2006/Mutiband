"""CRGNet v13: Channel-Reliability-Guided Bilateral-Spectral Network for Unified UIE.

Core Scientific Question:
    How does non-uniform degradation across color channels in underwater images uniformly guide:
        (1) reliable information extraction,
        (2) cross-source missing information recovery, and
        (3) adaptive control of enhancement strength?

Unified 3-Module Architecture driven by ONE latent field — the spatially-varying per-channel
reliability map r(x) in (0, 1)^3:
    1. CRE (Channel Reliability Estimator):
       Computes zero-parameter channel-symmetric physical cues (adaptive donor-channel
       compensation + soft Gray-World anchor I_dc, robust percentile contrast anchor I_st,
       and local observability statistics mu, sigma, deficit, contrast share, veil/envelope)
       and predicts the unified per-channel spatial reliability field r(x) in (0, 1)^3.
    2. RB-OF (Reliability-Guided Dual-Manifold 3D Bilateral Operator Field):
       Coarse water- and reliability-conditioned encoder + orthogonal RFFT spectral mixing
       predicts two compact edge-aware 3D bilateral radiometric operator grids (luminance-
       indexed G_lum and unreliability-indexed G_rel), fused via r(x) to produce an edge-
       preserving, zero-overfit radiometric restoration J_rad(x) BEFORE fine neural refinement.
    3. RCR-AESC (Reliability-Guided Cross-Channel Restoration & Adaptive Strength Controller):
       4-scale U-Net (multi-scale RCRSpatialBlock at H, H/2; asymmetric Donor->Receiver
       RCRCrossAttnBlock at H/4, H/8; CoarseFFTBlock at H/8) refines J_rad(x) via a
       reliability- and contrast-conditioned adaptive strength gate g_enh(x; r, sigma):
           J_hat(x) = J_rad(x) + g_enh(x; r, sigma) * delta_rcr(x).
"""

import torch
from torch import nn
from torch.nn import functional as F

from src.fft_ops import irfft2_ortho, rfft2_ortho


class LayerNorm2d(nn.Module):
    """Fused channel-group normalization over (B, C, H, W) tensors."""

    def __init__(self, channels: int, groups: int = 4, eps: float = 1e-6):
        super().__init__()
        self.norm = nn.GroupNorm(groups, channels, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x)


class DropPath(nn.Module):
    """Stochastic Depth per sample (no-op at eval time)."""

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob <= 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep).div_(keep)
        return x * mask


class WaterStatsEncoder(nn.Module):
    """Extracts 24-dim channel-symmetric global water-medium statistics -> w_emb."""

    QUANTILES = (0.05, 0.25, 0.50, 0.75, 0.95)

    def __init__(self, film_dim: int = 32):
        super().__init__()
        self.register_buffer("q5", torch.tensor(self.QUANTILES, dtype=torch.float32), persistent=False)
        self.mlp = nn.Sequential(
            nn.Linear(24, film_dim),
            nn.SiLU(inplace=True),
            nn.Linear(film_dim, film_dim),
        )

    def forward(self, image: torch.Tensor):
        with torch.autocast(device_type=image.device.type, enabled=False):
            x = image.float().clamp(0.0, 1.0)
            b = x.shape[0]
            pooled = F.adaptive_avg_pool2d(x, (64, 64)).flatten(2)
            mean = pooled.mean(dim=-1)
            centered = pooled - mean.unsqueeze(-1)
            std = centered.square().mean(dim=-1).clamp_min(1e-8).sqrt()
            quants = torch.quantile(pooled, self.q5.to(device=pooled.device, dtype=pooled.dtype), dim=-1)
            quants_flat = quants.permute(1, 2, 0).reshape(b, 15)
            cov_rg = (centered[:, 0] * centered[:, 1]).mean(dim=-1, keepdim=True)
            cov_rb = (centered[:, 0] * centered[:, 2]).mean(dim=-1, keepdim=True)
            cov_gb = (centered[:, 1] * centered[:, 2]).mean(dim=-1, keepdim=True)
            stats = torch.cat((mean, std, quants_flat, cov_rg, cov_rb, cov_gb), dim=1)
        return self.mlp(stats).to(image.dtype), pooled


class ChannelReliabilityEstimator(nn.Module):
    """Module 1 (CRE): Channel-symmetric physical observability basis & reliability estimator.

    Zero-parameter channel-symmetric anchors (no red-only hard-coding):
        - I_dc: soft dominant-donor channel compensation + bounded Gray-World balance.
        - I_st: robust 2%-98% per-channel percentile contrast normalization.
    Predicts spatially-varying per-channel reliability map r(x) in (0, 1)^3.
    """

    def __init__(self, hidden: int = 24, film_dim: int = 32):
        super().__init__()
        self.register_buffer("q_pair", torch.tensor([0.02, 0.98], dtype=torch.float32), persistent=False)
        # 3 (raw) + 3 (i_dc) + 3 (i_st) + 3 (mu) + 3 (sigma) + 3 (deficit) + 3 (rel_contrast) + 2 (veil, env) = 23
        self.stem = nn.Conv2d(23, hidden, 3, padding=1)
        self.enc1 = nn.Sequential(
            nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, hidden, 1),
        )
        self.down = nn.Conv2d(hidden, hidden * 2, 3, stride=2, padding=1)
        self.mid = nn.Sequential(
            nn.Conv2d(hidden * 2, hidden * 2, 3, padding=2, dilation=2, groups=hidden * 2),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden * 2, hidden * 2, 1),
        )
        self.film = nn.Linear(film_dim, hidden * 4)
        nn.init.normal_(self.film.weight, std=1e-3)
        nn.init.zeros_(self.film.bias)

        self.fuse = nn.Sequential(
            nn.Conv2d(hidden * 3, hidden, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden),
            nn.SiLU(inplace=True),
        )
        self.head = nn.Conv2d(hidden, 3, 1)
        nn.init.normal_(self.head.weight, std=1e-3)
        nn.init.constant_(self.head.bias, 0.6)

    @staticmethod
    def _avg15(t: torch.Tensor) -> torch.Tensor:
        return F.avg_pool2d(F.pad(t, (7, 7, 7, 7), mode="replicate"), 15, stride=1)

    def extract_observability_cues(self, x: torch.Tensor, pooled: torch.Tensor = None):
        with torch.autocast(device_type=x.device.type, enabled=False):
            xf = x.float().clamp(0.0, 1.0)
            b = xf.shape[0]

            # 1. Channel-symmetric soft dominant-donor compensation + bounded Gray-World (I_dc)
            ch_mean = xf.mean(dim=(-2, -1), keepdim=True)  # (B, 3, 1, 1)
            donor_w = torch.softmax(12.0 * ch_mean, dim=1)  # high-intensity reliable donor(s)
            donor_img = (xf * donor_w).sum(dim=1, keepdim=True)
            donor_mean = (ch_mean * donor_w).sum(dim=1, keepdim=True)
            comp = (xf + (donor_mean - ch_mean).clamp_min(0.0) * (1.0 - xf) * donor_img).clamp(0.0, 1.0)
            mc = comp.mean(dim=(-2, -1), keepdim=True)
            m_gray = mc.mean(dim=1, keepdim=True)
            gw_gain = (m_gray / (mc + 1e-2)).clamp(0.55, 1.85)
            i_dc = (comp * gw_gain).clamp(0.0, 1.0)

            # 2. Fast 2%-98% per-channel percentile contrast normalization (I_st)
            if pooled is None:
                pooled = F.adaptive_avg_pool2d(xf, (64, 64)).flatten(2)
            q02, q98 = torch.quantile(
                pooled, self.q_pair.to(device=pooled.device, dtype=pooled.dtype), dim=-1
            ).unbind(dim=0)
            q02 = q02.view(b, 3, 1, 1)
            q98 = q98.view(b, 3, 1, 1)
            i_st = ((xf - q02) / (q98 - q02).clamp_min(0.15)).clamp(0.0, 1.0)

            # 3. Local multi-channel observability cues
            avg6 = self._avg15(torch.cat((xf, xf.square()), dim=1))
            mu, sq = avg6.split(3, dim=1)
            sigma = (sq - mu.square()).clamp_min(0.0).add(1e-6).sqrt()
            mu_bar = mu.mean(dim=1, keepdim=True)
            deficit = mu - mu_bar
            rel_contrast = sigma / (sigma.sum(dim=1, keepdim=True) + 1e-3)
            veil = mu.amin(dim=1, keepdim=True)
            env = mu.amax(dim=1, keepdim=True)
            cues = torch.cat((2.0 * i_dc - 1.0, 2.0 * i_st - 1.0, mu, sigma, deficit, rel_contrast, veil, env), dim=1)
        return cues, i_dc, i_st, sigma

    def forward(self, x: torch.Tensor, w_emb: torch.Tensor, pooled: torch.Tensor = None):
        cues, i_dc, i_st, loc_sigma = self.extract_observability_cues(x, pooled=pooled)
        inp = torch.cat((2.0 * x - 1.0, cues.to(x.dtype)), dim=1)
        h0 = self.stem(inp)
        h0 = h0 + self.enc1(h0)
        h1 = self.down(h0)
        s, sh = self.film(w_emb).chunk(2, dim=1)
        h1 = h1 * (1.0 + 0.5 * s.tanh()[:, :, None, None]) + 0.5 * sh.tanh()[:, :, None, None]
        h1 = h1 + self.mid(h1)
        h1_up = F.interpolate(h1, size=x.shape[-2:], mode="bilinear", align_corners=False)
        feat = self.fuse(torch.cat((h0, h1_up), dim=1))
        r_map = torch.sigmoid(self.head(feat).float())
        return r_map, i_dc, i_st, loc_sigma


class CoarseFFTBlock(nn.Module):
    """Global spectral-domain 1x1 mixing in orthogonal 2D RFFT space (FP32 safe)."""

    def __init__(self, channels: int):
        super().__init__()
        self.spec_mlp = nn.Sequential(
            nn.Conv2d(2 * channels, channels, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, 2 * channels, 1),
        )
        self.gamma = nn.Parameter(torch.full((1,), 1e-2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        with torch.autocast(device_type=x.device.type, enabled=False):
            xf = x.float()
            fr, fi = rfft2_ortho(xf)
            spec = self.spec_mlp(torch.cat((fr, fi), dim=1))
            re, im = spec.chunk(2, dim=1)
            out = irfft2_ortho(re, im, h, w)
        return x + self.gamma.to(x.dtype) * out.to(x.dtype)


class ReliabilityConditioner(nn.Module):
    """Spatially-varying reliability FiLM + global water-statistic FiLM."""

    def __init__(self, channels: int, film_dim: int = 32, use_reliability: bool = True):
        super().__init__()
        self.use_reliability = use_reliability
        self.w_film = nn.Linear(film_dim, 2 * channels)
        nn.init.normal_(self.w_film.weight, std=1e-3)
        nn.init.zeros_(self.w_film.bias)
        if use_reliability:
            self.r_film = nn.Conv2d(3, 2 * channels, 1)
            nn.init.normal_(self.r_film.weight, std=1e-3)
            nn.init.zeros_(self.r_film.bias)

    def forward(self, h: torch.Tensor, r_s: torch.Tensor, w_emb: torch.Tensor) -> torch.Tensor:
        ws, wb = self.w_film(w_emb).chunk(2, dim=1)
        scale = ws[:, :, None, None]
        shift = wb[:, :, None, None]
        if self.use_reliability and r_s is not None:
            rs, rb = self.r_film(r_s.to(h.dtype)).chunk(2, dim=1)
            scale = scale + rs
            shift = shift + rb
        return h * (1.0 + 0.5 * scale.tanh()) + 0.5 * shift.tanh()


class ReliabilityBilateralField(nn.Module):
    """Module 2 (RB-OF): Reliability-Guided Dual-Manifold 3D Bilateral Radiometric Field.

    Predicts two compact edge-aware 3D bilateral operator grids (D=8 bins at H/16 x W/16):
        - G_lum sliced along luminance guidance g_lum(x) -> crisp foreground/object edges.
        - G_rel sliced along unreliability guidance g_rel(x) -> crisp turbidity/depth strata.
    Fused smoothly by channel reliability r_bar(x) to produce an edge-preserving, zero-overfit
    radiometric restoration J_rad(x) before fine neural refinement.
    """

    def __init__(
        self,
        width: int = 56,
        num_bins: int = 8,
        film_dim: int = 32,
        use_cre: bool = True,
        use_coarse_fft: bool = True,
    ):
        super().__init__()
        self.num_bins = num_bins
        self.use_cre = use_cre
        # 21 radiometric params: 9 affine + 3 bias + 3 quad tone + 3 w_dc + 3 w_st
        self.op_ch = 21 if use_cre else 15

        # Learned residual refinement on luminance & unreliability guidance coordinates
        g_in = 8 if use_cre else 5
        self.guide_net = nn.Sequential(
            nn.Conv2d(g_in, 16, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(16, 2, 1),
        )
        nn.init.normal_(self.guide_net[-1].weight, std=1e-3)
        nn.init.zeros_(self.guide_net[-1].bias)

        # Compact 4-stride coarse encoder (H -> H/2 -> H/4 -> H/8 -> H/16)
        in_ch = 12 if use_cre else 3
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, width // 2, 3, stride=2, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(width // 2, width, 3, stride=2, padding=1),
            nn.SiLU(inplace=True),
        )
        self.down3 = nn.Sequential(
            nn.Conv2d(width, width, 3, stride=2, padding=1, groups=width),
            nn.Conv2d(width, width, 1),
            nn.SiLU(inplace=True),
        )
        self.down4 = nn.Sequential(
            nn.Conv2d(width, width, 3, stride=2, padding=1, groups=width),
            nn.Conv2d(width, width, 1),
            nn.SiLU(inplace=True),
        )
        self.b1 = self._make_coarse_block(width, dilation=1)
        self.b2 = self._make_coarse_block(width, dilation=2)
        self.b3 = self._make_coarse_block(width, dilation=4)
        self.cond1 = ReliabilityConditioner(width, film_dim, use_reliability=use_cre)
        self.cond2 = ReliabilityConditioner(width, film_dim, use_reliability=use_cre)
        self.cond3 = ReliabilityConditioner(width, film_dim, use_reliability=use_cre)
        self.coarse_fft = CoarseFFTBlock(width) if use_coarse_fft else nn.Identity()

        # Global radiometric residual from water stats w_emb
        self.global_op = nn.Sequential(
            nn.Linear(film_dim, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, self.op_ch),
        )
        nn.init.normal_(self.global_op[-1].weight, std=1e-3)
        nn.init.zeros_(self.global_op[-1].bias)

        # Dual-manifold 3D bilateral grid heads (G_lum, G_rel)
        self.head_lum = nn.Conv2d(width, self.op_ch * num_bins, 1)
        self.head_rel = nn.Conv2d(width, self.op_ch * num_bins, 1)
        nn.init.normal_(self.head_lum.weight, std=1e-3)
        nn.init.zeros_(self.head_lum.bias)
        nn.init.normal_(self.head_rel.weight, std=1e-3)
        nn.init.zeros_(self.head_rel.bias)

    @staticmethod
    def _make_coarse_block(w: int, dilation: int = 1) -> nn.Module:
        return nn.Sequential(
            nn.Conv2d(w, w, 3, padding=dilation, dilation=dilation, groups=w),
            LayerNorm2d(w),
            nn.SiLU(inplace=True),
            nn.Conv2d(w, w, 1),
        )

    @staticmethod
    def _slice_bilateral(grid: torch.Tensor, guide: torch.Tensor) -> torch.Tensor:
        # grid: (B, C, D, Gh, Gw), guide: (B, 1, H, W) in [0, 1]
        b, _, h, w = guide.shape
        device = guide.device
        ys = torch.linspace(-1.0, 1.0, h, device=device, dtype=torch.float32)
        xs = torch.linspace(-1.0, 1.0, w, device=device, dtype=torch.float32)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        gx = gx.view(1, 1, h, w).expand(b, -1, -1, -1)
        gy = gy.view(1, 1, h, w).expand(b, -1, -1, -1)
        gz = 2.0 * guide.float().clamp(0.0, 1.0) - 1.0  # (B, 1, H, W)
        coords = torch.stack((gx, gy, gz), dim=-1)  # (B, 1, H, W, 3)
        sliced = F.grid_sample(
            grid.float(),
            coords,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )
        return sliced.squeeze(2)  # (B, C, H, W)

    def forward(
        self,
        x_in: torch.Tensor,
        w_emb: torch.Tensor,
        r0: torch.Tensor = None,
        i_dc: torch.Tensor = None,
        i_st: torch.Tensor = None,
    ):
        with torch.autocast(device_type=x_in.device.type, enabled=False):
            xf = x_in.float().clamp(0.0, 1.0)
            y = 0.2126 * xf[:, 0:1] + 0.7152 * xf[:, 1:2] + 0.0722 * xf[:, 2:3]
            c_span = xf.amax(dim=1, keepdim=True) - xf.amin(dim=1, keepdim=True)
            if self.use_cre and r0 is not None:
                rf = r0.float()
                r_bar = rf.mean(dim=1, keepdim=True)
                g_in = torch.cat((xf, y, c_span, rf), dim=1)
                anchor_rel = (1.0 - r_bar).clamp(1e-4, 1.0 - 1e-4)
            else:
                r_bar = torch.full_like(y, 0.5)
                g_in = torch.cat((xf, y, c_span), dim=1)
                anchor_rel = c_span.clamp(1e-4, 1.0 - 1e-4)
            delta_g = self.guide_net(g_in)
            g_lum = torch.sigmoid(torch.logit(y.clamp(1e-4, 1.0 - 1e-4)) + delta_g[:, 0:1])
            g_rel = torch.sigmoid(torch.logit(anchor_rel) + delta_g[:, 1:2])

        if self.use_cre and r0 is not None:
            enc_in = torch.cat((2.0 * x_in - 1.0, 2.0 * i_dc.to(x_in.dtype) - 1.0, 2.0 * i_st.to(x_in.dtype) - 1.0, 2.0 * r0.to(x_in.dtype) - 1.0), dim=1)
        else:
            enc_in = 2.0 * x_in - 1.0

        h = self.down4(self.down3(self.stem(enc_in)))
        r4 = F.interpolate(r0, size=h.shape[-2:], mode="area") if (self.use_cre and r0 is not None) else None
        h = h + self.b1(self.cond1(h, r4, w_emb))
        h = self.coarse_fft(h)
        h = h + self.b2(self.cond2(h, r4, w_emb))
        h = h + self.b3(self.cond3(h, r4, w_emb))

        b, _, gh, gw = h.shape
        grid_lum = self.head_lum(h).float().view(b, self.op_ch, self.num_bins, gh, gw)
        grid_rel = self.head_rel(h).float().view(b, self.op_ch, self.num_bins, gh, gw)
        glob_op = self.global_op(w_emb).float()[:, :, None, None]

        with torch.autocast(device_type=x_in.device.type, enabled=False):
            grids = torch.cat((grid_lum, grid_rel), dim=0)
            guides = torch.cat((g_lum, g_rel), dim=0)
            sliced = self._slice_bilateral(grids, guides)
            op_lum, op_rel = sliced[:b], sliced[b:]

            # Reliability-guided manifold fusion: high r -> luminance edges, low r -> degradation strata
            op = glob_op + r_bar * op_lum + (1.0 - r_bar) * op_rel

            da = 1.8 * op[:, :9].tanh().unflatten(1, (3, 3))
            eye3 = torch.eye(3, device=xf.device, dtype=xf.dtype).view(1, 3, 3, 1, 1)
            db = 1.2 * op[:, 9:12].tanh()
            dq = 1.2 * op[:, 12:15].tanh()
            j_rad = ((eye3 + da) * xf[:, None]).sum(dim=2) + db + dq * xf * (1.0 - xf)
            if self.use_cre and i_dc is not None and i_st is not None:
                w_dc = 1.2 * op[:, 15:18].tanh()
                w_st = 1.2 * op[:, 18:21].tanh()
                j_rad = j_rad + w_dc * (i_dc.float() - xf) + w_st * (i_st.float() - xf)
        return j_rad, grid_lum, grid_rel


class RCRSpatialBlock(nn.Module):
    """Reliability-Guided Multi-Scale NAF Spatial-Channel Restoration Block (Fine Scales H, H/2)."""

    def __init__(
        self,
        channels: int,
        film_dim: int = 32,
        ffn_expand: int = 1,
        use_reliability: bool = True,
        drop_path: float = 0.0,
    ):
        super().__init__()
        self.use_reliability = use_reliability
        self.norm1 = LayerNorm2d(channels)
        self.cond = ReliabilityConditioner(channels, film_dim, use_reliability=use_reliability)

        self.pw1 = nn.Conv2d(channels, 2 * channels, 1)
        self.dw3 = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.dw5 = nn.Conv2d(channels, channels, 5, padding=2, groups=channels)

        rca_in = channels + (3 if use_reliability else 0)
        self.rca = nn.Conv2d(rca_in, channels, 1)
        self.pw2 = nn.Conv2d(channels, channels, 1)
        self.beta = nn.Parameter(torch.full((1, channels, 1, 1), 0.1))

        hid = channels * ffn_expand
        self.norm2 = LayerNorm2d(channels)
        self.ffn1 = nn.Conv2d(channels, 2 * hid, 1)
        self.ffn2 = nn.Conv2d(hid, channels, 1)
        self.gamma = nn.Parameter(torch.full((1, channels, 1, 1), 0.1))
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor, r_s: torch.Tensor, w_emb: torch.Tensor) -> torch.Tensor:
        h = self.cond(self.norm1(x), r_s, w_emb)
        h1, h2 = self.pw1(h).chunk(2, dim=1)
        h = self.dw3(h1) * self.dw5(h2)

        gap = h.mean(dim=(-2, -1), keepdim=True)
        if self.use_reliability and r_s is not None:
            r_gap = r_s.to(h.dtype).mean(dim=(-2, -1), keepdim=True)
            gap = torch.cat((gap, r_gap), dim=1)
        h = h * self.rca(gap)
        x = x + self.drop_path(self.beta * self.pw2(h))

        f1, f2 = self.ffn1(self.norm2(x)).chunk(2, dim=1)
        return x + self.drop_path(self.gamma * self.ffn2(f1 * f2))


class RCRCrossAttnBlock(nn.Module):
    """Reliability-Guided Asymmetric Donor->Receiver Cross-Channel Attention Block (Scales H/4, H/8)."""

    def __init__(
        self,
        channels: int,
        num_heads: int = 4,
        film_dim: int = 32,
        ffn_expand: int = 1,
        use_reliability: bool = True,
        drop_path: float = 0.0,
    ):
        super().__init__()
        if channels % num_heads != 0:
            raise ValueError(f"channels ({channels}) must be divisible by num_heads ({num_heads})")
        self.num_heads = num_heads
        self.use_reliability = use_reliability

        self.norm1 = LayerNorm2d(channels)
        self.cond = ReliabilityConditioner(channels, film_dim, use_reliability=use_reliability)
        self.qkv = nn.Conv2d(channels, 3 * channels, 1, bias=False)
        self.qkv_dw = nn.Conv2d(3 * channels, 3 * channels, 3, padding=1, groups=3 * channels, bias=False)

        if use_reliability:
            self.r_q = nn.Conv2d(3, channels, 1)
            self.r_kv = nn.Conv2d(3, 2 * channels, 1)
            nn.init.normal_(self.r_q.weight, std=1e-3)
            nn.init.zeros_(self.r_q.bias)
            nn.init.normal_(self.r_kv.weight, std=1e-3)
            nn.init.zeros_(self.r_kv.bias)

        self.temp = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.proj = nn.Conv2d(channels, channels, 1)
        self.beta = nn.Parameter(torch.full((1, channels, 1, 1), 0.1))

        hid = channels * ffn_expand
        self.norm2 = LayerNorm2d(channels)
        self.ffn1 = nn.Conv2d(channels, 2 * hid, 1)
        self.ffn_dw = nn.Conv2d(2 * hid, 2 * hid, 3, padding=1, groups=2 * hid)
        self.ffn2 = nn.Conv2d(hid, channels, 1)
        self.gamma = nn.Parameter(torch.full((1, channels, 1, 1), 0.1))
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor, r_s: torch.Tensor, w_emb: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        hn = self.cond(self.norm1(x), r_s, w_emb)
        q, k, v = self.qkv_dw(self.qkv(hn)).chunk(3, dim=1)

        if self.use_reliability and r_s is not None:
            rt = r_s.to(hn.dtype)
            q = q * (1.0 + 0.5 * self.r_q(1.0 - rt).tanh())
            rk, rv = self.r_kv(rt).chunk(2, dim=1)
            k = k * (1.0 + 0.5 * rk.tanh())
            v = v * (2.0 * torch.sigmoid(rv))

        with torch.autocast(device_type=x.device.type, enabled=False):
            hd = c // self.num_heads
            qn = F.normalize(q.float().view(b, self.num_heads, hd, h * w), dim=-1)
            kn = F.normalize(k.float().view(b, self.num_heads, hd, h * w), dim=-1)
            vn = v.float().view(b, self.num_heads, hd, h * w)
            attn = ((qn @ kn.transpose(-2, -1)) * self.temp.float()).softmax(dim=-1)
            out = (attn @ vn).view(b, c, h, w).to(x.dtype)

        x = x + self.drop_path(self.beta * self.proj(out))

        f1, f2 = self.ffn_dw(self.ffn1(self.norm2(x))).chunk(2, dim=1)
        return x + self.drop_path(self.gamma * self.ffn2(f1 * f2))


class AdaptiveStrengthHead(nn.Module):
    """Module 3 Head (AESC): Reliability- & contrast-gated enhancement strength controller.

    Outputs:
        J_hat(x) = J_rad(x) + g_enh(x; r, sigma) * delta_rcr(x)
    where g_enh(x) in (0, 1)^3 bounds local refinement strength so clean high-reliability images
    remain distortion-free while heavily degraded or textured regions receive full structural
    and contrast recovery without noise amplification or over-saturation.
    """

    def __init__(self, in_ch: int, use_aesc: bool = True, use_cre: bool = True, delta_scale: float = 1.0):
        super().__init__()
        self.use_aesc = use_aesc
        self.use_cre = use_cre
        self.delta_scale = float(delta_scale)
        self.detail_head = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, 3, padding=1, groups=in_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(in_ch, 3, 1),
        )
        nn.init.normal_(self.detail_head[-1].weight, std=1e-3)
        nn.init.zeros_(self.detail_head[-1].bias)

        if use_aesc:
            gate_in = in_ch + (6 if use_cre else 0)
            self.gate_head = nn.Sequential(
                nn.Conv2d(gate_in, max(in_ch // 2, 12), 1),
                nn.SiLU(inplace=True),
                nn.Conv2d(max(in_ch // 2, 12), 3, 1),
            )
            nn.init.normal_(self.gate_head[-1].weight, std=1e-3)
            nn.init.constant_(self.gate_head[-1].bias, -0.5)  # disciplined init g_enh ~ 0.38

    def forward(
        self,
        feat: torch.Tensor,
        j_rad: torch.Tensor,
        r0: torch.Tensor,
        loc_sigma: torch.Tensor,
    ):
        delta = self.detail_head(feat).float()
        if not self.use_aesc:
            return j_rad.float() + self.delta_scale * delta.tanh(), None

        gate_parts = [feat]
        if self.use_cre and r0 is not None:
            gate_parts.append((1.0 - r0).to(feat.dtype))
            gate_parts.append(loc_sigma.to(feat.dtype))
        g_enh = torch.sigmoid(self.gate_head(torch.cat(gate_parts, dim=1)).float())
        out = j_rad.float() + g_enh * (self.delta_scale * delta.tanh())
        return out, g_enh


class CRGNet(nn.Module):
    """Unified Channel-Reliability-Guided Bilateral-Spectral Network (~0.78M params, ~5.1 GMACs)."""

    def __init__(
        self,
        c0: int = 24,
        c1: int = 48,
        c2: int = 76,
        c3: int = 104,
        enc_blocks=(2, 2, 2),
        mid_blocks: int = 2,
        dec_blocks=(2, 2, 2),
        ref_blocks: int = 1,
        film_dim: int = 32,
        cre_hidden: int = 24,
        bilat_width: int = 56,
        num_bins: int = 8,
        ffn_expand: int = 1,
        drop_path: float = 0.04,
        delta_scale: float = 0.65,
        use_cre: bool = True,
        use_bilateral: bool = True,
        use_rcr: bool = True,
        use_aesc: bool = True,
        use_coarse_fft: bool = True,
    ):
        super().__init__()
        self.use_cre = use_cre
        self.use_bilateral = use_bilateral
        self.use_rcr = use_rcr and use_cre
        self.use_aesc = use_aesc
        self.use_coarse_fft = use_coarse_fft

        self.water_enc = WaterStatsEncoder(film_dim=film_dim)
        if use_cre:
            self.cre = ChannelReliabilityEstimator(hidden=cre_hidden, film_dim=film_dim)
        if use_bilateral:
            self.bilateral = ReliabilityBilateralField(
                width=bilat_width,
                num_bins=num_bins,
                film_dim=film_dim,
                use_cre=use_cre,
                use_coarse_fft=use_coarse_fft,
            )

        # Reliability-Weighted Refinement Stem:
        # [j_rad (3), raw (3), (j_rad - raw) (3), (j_rad - raw)*(1 - r) (3), r (3)] = 15 ch when use_cre else 6 ch
        stem_in = 15 if use_cre else 6
        self.stem = nn.Conv2d(stem_in, c0, 3, padding=1)

        dp_enc0 = [drop_path * 0.15] * enc_blocks[0]
        dp_enc1 = [drop_path * 0.40] * enc_blocks[1]
        dp_enc2 = [drop_path * 0.75] * enc_blocks[2]
        dp_mid = [drop_path * 1.00] * mid_blocks
        dp_dec2 = [drop_path * 0.75] * dec_blocks[0]
        dp_dec1 = [drop_path * 0.40] * dec_blocks[1]
        dp_dec0 = [drop_path * 0.15] * dec_blocks[2]

        # 4-Scale RCR-UNet
        self.enc0 = nn.ModuleList([RCRSpatialBlock(c0, film_dim, ffn_expand, self.use_rcr, dp) for dp in dp_enc0])
        self.down0 = nn.Conv2d(c0, c1, 2, stride=2)

        self.enc1 = nn.ModuleList([RCRSpatialBlock(c1, film_dim, ffn_expand, self.use_rcr, dp) for dp in dp_enc1])
        self.down1 = nn.Conv2d(c1, c2, 2, stride=2)

        self.enc2 = nn.ModuleList([
            RCRCrossAttnBlock(c2, num_heads=4, film_dim=film_dim, ffn_expand=ffn_expand, use_reliability=self.use_rcr, drop_path=dp)
            for dp in dp_enc2
        ])
        self.down2 = nn.Conv2d(c2, c3, 2, stride=2)

        self.mid = nn.ModuleList([
            RCRCrossAttnBlock(c3, num_heads=4, film_dim=film_dim, ffn_expand=ffn_expand, use_reliability=self.use_rcr, drop_path=dp)
            for dp in dp_mid
        ])
        self.mid_fft = CoarseFFTBlock(c3) if use_coarse_fft else nn.Identity()

        self.up2 = nn.Sequential(nn.Conv2d(c3, c2 * 4, 1, bias=False), nn.PixelShuffle(2))
        self.fuse2 = nn.Conv2d(2 * c2, c2, 1)
        self.dec2 = nn.ModuleList([
            RCRCrossAttnBlock(c2, num_heads=4, film_dim=film_dim, ffn_expand=ffn_expand, use_reliability=self.use_rcr, drop_path=dp)
            for dp in dp_dec2
        ])

        self.up1 = nn.Sequential(nn.Conv2d(c2, c1 * 4, 1, bias=False), nn.PixelShuffle(2))
        self.fuse1 = nn.Conv2d(2 * c1, c1, 1)
        self.dec1 = nn.ModuleList([RCRSpatialBlock(c1, film_dim, ffn_expand, self.use_rcr, dp) for dp in dp_dec1])

        self.up0 = nn.Sequential(nn.Conv2d(c1, c0 * 4, 1, bias=False), nn.PixelShuffle(2))
        self.fuse0 = nn.Conv2d(2 * c0, c0, 1)
        self.dec0 = nn.ModuleList([RCRSpatialBlock(c0, film_dim, ffn_expand, self.use_rcr, dp) for dp in dp_dec0])

        self.refine = nn.ModuleList([RCRSpatialBlock(c0, film_dim, ffn_expand, self.use_rcr, 0.0) for _ in range(ref_blocks)])
        self.aesc = AdaptiveStrengthHead(c0, use_aesc=use_aesc, use_cre=use_cre, delta_scale=delta_scale)

    @staticmethod
    def _run_stage(blocks: nn.ModuleList, x: torch.Tensor, r_s: torch.Tensor, w_emb: torch.Tensor) -> torch.Tensor:
        for blk in blocks:
            x = blk(x, r_s, w_emb)
        return x

    def forward(self, image: torch.Tensor, return_aux: bool = False):
        _, _, h0, w0 = image.shape
        # Pad to multiple of 16 for H/16 bilateral grid + H/8 U-Net
        pad_h = (-h0) % 16
        pad_w = (-w0) % 16
        x_in = F.pad(image, (0, pad_w, 0, pad_h), mode="reflect") if (pad_h or pad_w) else image

        w_emb, pooled = self.water_enc(x_in)

        if self.use_cre:
            r0, i_dc, i_st, loc_sigma = self.cre(x_in, w_emb, pooled=pooled)
            r1 = F.avg_pool2d(r0, 2)
            r2 = F.avg_pool2d(r1, 2)
            r3 = F.avg_pool2d(r2, 2)
        else:
            r0 = r1 = r2 = r3 = None
            i_dc = i_st = loc_sigma = None

        if self.use_bilateral:
            j_rad, grid_lum, grid_rel = self.bilateral(x_in, w_emb, r0=r0, i_dc=i_dc, i_st=i_st)
        else:
            j_rad = x_in.float()
            grid_lum = grid_rel = None

        j_t = j_rad.clamp(0.0, 1.0).to(x_in.dtype)
        diff = j_t - x_in
        if self.use_cre:
            rt = r0.to(x_in.dtype)
            stem_in = torch.cat(
                (2.0 * j_t - 1.0, 2.0 * x_in - 1.0, diff, diff * (1.0 - rt), 2.0 * rt - 1.0),
                dim=1,
            )
        else:
            stem_in = torch.cat((2.0 * j_t - 1.0, 2.0 * x_in - 1.0), dim=1)

        e0 = self._run_stage(self.enc0, self.stem(stem_in), r0, w_emb)
        e1 = self._run_stage(self.enc1, self.down0(e0), r1, w_emb)
        e2 = self._run_stage(self.enc2, self.down1(e1), r2, w_emb)
        m = self.mid_fft(self._run_stage(self.mid, self.down2(e2), r3, w_emb))

        d2 = self._run_stage(self.dec2, self.fuse2(torch.cat((self.up2(m), e2), dim=1)), r2, w_emb)
        d1 = self._run_stage(self.dec1, self.fuse1(torch.cat((self.up1(d2), e1), dim=1)), r1, w_emb)
        d0 = self._run_stage(self.dec0, self.fuse0(torch.cat((self.up0(d1), e0), dim=1)), r0, w_emb)
        feat = self._run_stage(self.refine, d0, r0, w_emb)

        out, g_enh = self.aesc(feat, j_rad, r0, loc_sigma)

        if pad_h or pad_w:
            out = out[:, :, :h0, :w0]
            if return_aux:
                if r0 is not None:
                    r0 = r0[:, :, :h0, :w0]
                if j_rad is not None:
                    j_rad = j_rad[:, :, :h0, :w0]
                if g_enh is not None:
                    g_enh = g_enh[:, :, :h0, :w0]

        if return_aux:
            aux = {
                "r_map": r0,
                "j_rad": j_rad,
                "g_enh": g_enh,
                "grid_lum": grid_lum,
                "grid_rel": grid_rel,
            }
            return out, aux
        return out
