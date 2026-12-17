"""CRGNet: Channel-Reliability-Guided Network for Unified Underwater Image Restoration.

Core Scientific Question:
    How does non-uniform degradation across color channels in underwater images guide
    (1) reliable information extraction, (2) missing information recovery, and
    (3) adaptive control of enhancement strength?

Three unified, physically coupled modules driven by ONE latent field — the spatially-varying
per-channel reliability map r(x) in (0, 1)^3:
    1. CRE  (Channel Reliability Estimator): channel-symmetric observability cues + multi-scale
       reliability & physical veil/transmission estimation (no hard-coded red-only heuristic).
    2. RCR  (Reliability-Guided Cross-Channel Restoration Backbone): 4-scale U-Net where r(x)
       weights early reliable extraction, gates asymmetric Donor->Receiver channel attention
       (R-MDTA), modulates spatial features (R-FiLM), and couples with coarse spectral FFT mixing.
    3. AESC (Reliability-Aware Adaptive Enhancement Strength Controller): decoupled local color-
       affine transformation + reliability-gated physical anchor blending + reliability-controlled
       detail residual to prevent over-enhancement, noise amplification, and color distortion.
"""

import torch
from torch import nn
from torch.nn import functional as F

from src.fft_ops import irfft2_ortho, rfft2_ortho


class LayerNorm2d(nn.Module):
    """Fused channel-group normalization over (B, C, H, W) tensors (single CUDA kernel)."""

    def __init__(self, channels: int, groups: int = 4, eps: float = 1e-6):
        super().__init__()
        self.norm = nn.GroupNorm(groups, channels, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x)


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

    def forward(self, image: torch.Tensor) -> torch.Tensor:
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
        return self.mlp(stats).to(image.dtype)


class ChannelReliabilityEstimator(nn.Module):
    """Module 1 (CRE): Channel-symmetric physical observability & reliability field estimator.

    Predicts:
        - r_map  (B, 3, H, W) in (0, 1): per-channel spatial reliability field.
        - i_phys (B, 3, H, W) in [0, 1]: channel-symmetric physical pre-restoration anchor.
        - cues   (B, 14, H, W): physical observability cue maps (mean, std, deficit, contrast ratio, veil, max).
    """

    def __init__(self, hidden: int = 24, film_dim: int = 32):
        super().__init__()
        # 3 (raw) + 3 (loc_mean) + 3 (loc_std) + 3 (ch_deficit) + 3 (rel_contrast) + 2 (veil, max_ch) = 17
        self.stem = nn.Conv2d(17, hidden, 3, padding=1)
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
        # Predicts 9 channels: 3 reliability logits, 3 veil logits, 3 transmission logits
        self.head = nn.Conv2d(hidden, 9, 1)
        nn.init.normal_(self.head.weight, std=1e-3)
        # Initialize r_map ~ 0.65, veil ~ 0.15, transmission ~ 0.85 -> near identity at step 0
        with torch.no_grad():
            self.head.bias.copy_(torch.tensor([0.6, 0.6, 0.6, -1.7, -1.7, -1.7, 1.7, 1.7, 1.7]))

    @staticmethod
    def _avg15(t: torch.Tensor) -> torch.Tensor:
        return F.avg_pool2d(F.pad(t, (7, 7, 7, 7), mode="replicate"), 15, stride=1)

    def extract_observability_cues(self, x: torch.Tensor):
        with torch.autocast(device_type=x.device.type, enabled=False):
            xf = x.float().clamp(0.0, 1.0)
            avg6 = self._avg15(torch.cat((xf, xf.square()), dim=1))
            mu, sq = avg6.split(3, dim=1)
            sigma = (sq - mu.square()).clamp_min(0.0).add(1e-6).sqrt()
            mu_bar = mu.mean(dim=1, keepdim=True)
            deficit = mu - mu_bar
            rel_contrast = sigma / (sigma.sum(dim=1, keepdim=True) + 1e-3)
            veil = mu.amin(dim=1, keepdim=True)
            env = mu.amax(dim=1, keepdim=True)
            cues = torch.cat((mu, sigma, deficit, rel_contrast, veil, env), dim=1)
        return cues, sigma

    def forward(self, x: torch.Tensor, w_emb: torch.Tensor):
        cues, loc_sigma = self.extract_observability_cues(x)
        inp = torch.cat((2.0 * x - 1.0, cues.to(x.dtype)), dim=1)
        h0 = self.stem(inp)
        h0 = h0 + self.enc1(h0)
        h1 = self.down(h0)
        s, sh = self.film(w_emb).chunk(2, dim=1)
        h1 = h1 * (1.0 + 0.5 * s.tanh()[:, :, None, None]) + 0.5 * sh.tanh()[:, :, None, None]
        h1 = h1 + self.mid(h1)
        h1_up = F.interpolate(h1, size=x.shape[-2:], mode="bilinear", align_corners=False)
        feat = self.fuse(torch.cat((h0, h1_up), dim=1))
        raw = self.head(feat)

        with torch.autocast(device_type=x.device.type, enabled=False):
            rf = raw.float()
            r_logit, b_logit, t_logit = rf.split(3, dim=1)
            r_map = torch.sigmoid(r_logit)
            b_veil = torch.sigmoid(b_logit)
            # Transmission bounded in [0.22, 1.0] to prevent division blow-up & noise explosion
            t_map = 0.22 + 0.78 * torch.sigmoid(t_logit)
            xf = x.float().clamp(0.0, 1.0)
            i_phys = ((xf - (1.0 - t_map) * b_veil) / t_map).clamp(0.0, 1.0)
        return r_map, i_phys, b_veil, t_map, loc_sigma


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


class RCRSpatialBlock(nn.Module):
    """Reliability-Guided Multi-Scale NAF Spatial-Channel Restoration Block (Fine Scales H, H/2)."""

    def __init__(
        self,
        channels: int,
        film_dim: int = 32,
        ffn_expand: int = 2,
        use_reliability: bool = True,
    ):
        super().__init__()
        self.use_reliability = use_reliability
        self.norm1 = LayerNorm2d(channels)
        self.cond = ReliabilityConditioner(channels, film_dim, use_reliability=use_reliability)

        # Multi-scale parallel DWConv (3x3 + 5x5) + SimpleGate
        self.pw1 = nn.Conv2d(channels, 2 * channels, 1)
        self.dw3 = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.dw5 = nn.Conv2d(channels, channels, 5, padding=2, groups=channels)

        # Reliability-Conditioned Simplified Channel Attention (RCA)
        rca_in = channels + (3 if use_reliability else 0)
        self.rca = nn.Sequential(
            nn.Conv2d(rca_in, channels, 1),
        )
        self.pw2 = nn.Conv2d(channels, channels, 1)
        self.beta = nn.Parameter(torch.full((1, channels, 1, 1), 0.1))

        # Gated FFN
        hid = channels * ffn_expand
        self.norm2 = LayerNorm2d(channels)
        self.ffn1 = nn.Conv2d(channels, 2 * hid, 1)
        self.ffn2 = nn.Conv2d(hid, channels, 1)
        self.gamma = nn.Parameter(torch.full((1, channels, 1, 1), 0.1))

    def forward(self, x: torch.Tensor, r_s: torch.Tensor, w_emb: torch.Tensor) -> torch.Tensor:
        h = self.cond(self.norm1(x), r_s, w_emb)
        h1, h2 = self.pw1(h).chunk(2, dim=1)
        h = self.dw3(h1) * self.dw5(h2)

        gap = h.mean(dim=(-2, -1), keepdim=True)
        if self.use_reliability and r_s is not None:
            r_gap = r_s.to(h.dtype).mean(dim=(-2, -1), keepdim=True)
            gap = torch.cat((gap, r_gap), dim=1)
        h = h * self.rca(gap)
        x = x + self.beta * self.pw2(h)

        f1, f2 = self.ffn1(self.norm2(x)).chunk(2, dim=1)
        return x + self.gamma * self.ffn2(f1 * f2)


class RCRCrossAttnBlock(nn.Module):
    """Reliability-Guided Asymmetric Donor->Receiver Cross-Channel Attention Block (Scales H/4, H/8).

    Key innovation: In underwater images, degraded channels (low r) query reliable channels (high r),
    while Keys and Values are modulated by spatial reliability r_s so reliable channels serve as
    clean information donors without degraded noise corrupting attention keys/values.
    """

    def __init__(
        self,
        channels: int,
        num_heads: int = 4,
        film_dim: int = 32,
        ffn_expand: int = 2,
        use_reliability: bool = True,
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
            # Asymmetric reliability gating: Query boost for degraded regions (1 - r),
            # Donor confidence weight for Keys & Values from reliable regions (r).
            self.r_q = nn.Conv2d(3, channels, 1)
            self.r_kv = nn.Conv2d(3, 2 * channels, 1)
            nn.init.normal_(self.r_q.weight, std=1e-3)
            nn.init.zeros_(self.r_q.bias)
            nn.init.normal_(self.r_kv.weight, std=1e-3)
            nn.init.zeros_(self.r_kv.bias)

        self.temp = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.proj = nn.Conv2d(channels, channels, 1)
        self.beta = nn.Parameter(torch.full((1, channels, 1, 1), 0.1))

        # Multi-scale Gated Depthwise FFN
        hid = channels * ffn_expand
        self.norm2 = LayerNorm2d(channels)
        self.ffn1 = nn.Conv2d(channels, 2 * hid, 1)
        self.ffn_dw = nn.Conv2d(2 * hid, 2 * hid, 3, padding=1, groups=2 * hid)
        self.ffn2 = nn.Conv2d(hid, channels, 1)
        self.gamma = nn.Parameter(torch.full((1, channels, 1, 1), 0.1))

    def forward(self, x: torch.Tensor, r_s: torch.Tensor, w_emb: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        hn = self.cond(self.norm1(x), r_s, w_emb)
        q, k, v = self.qkv_dw(self.qkv(hn)).chunk(3, dim=1)

        if self.use_reliability and r_s is not None:
            rt = r_s.to(hn.dtype)
            # Low-reliability regions (1 - r) actively query; high-reliability regions (r) donate K/V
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

        x = x + self.beta * self.proj(out)

        f1, f2 = self.ffn_dw(self.ffn1(self.norm2(x))).chunk(2, dim=1)
        return x + self.gamma * self.ffn2(f1 * f2)


class AdaptiveStrengthController(nn.Module):
    """Module 3 (AESC): Reliability-aware decoupled color-affine & adaptive detail controller.

    Outputs:
        J_hat = (1 - g_phys) * I_color + g_phys * I_phys + g_detail * delta_detail
    where I_color = (I + dA) * x + db is a spatially smooth 3x3 local color-affine map,
    g_phys(x; r) blends the physical anchor where channel reliability is low, and
    g_detail(x; r, sigma) adaptively controls high-frequency detail strength to prevent
    noise amplification, halos, and over-saturation.
    """

    def __init__(self, in_ch: int, use_aesc: bool = True, use_cre: bool = True):
        super().__init__()
        self.use_aesc = use_aesc
        self.use_cre = use_cre
        if not use_aesc:
            self.simple_head = nn.Conv2d(in_ch, 3, 3, padding=1)
            nn.init.zeros_(self.simple_head.weight)
            nn.init.zeros_(self.simple_head.bias)
            return

        # Smooth color-affine branch (9 matrix deltas + 3 bias + 3 quadratic tone = 15)
        self.color_head = nn.Sequential(
            nn.Conv2d(in_ch + 3, in_ch, 3, padding=1, groups=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(in_ch, 15, 1),
        )
        nn.init.normal_(self.color_head[-1].weight, std=1e-3)
        nn.init.zeros_(self.color_head[-1].bias)

        # High-frequency detail residual branch
        self.detail_head = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, 3, padding=1, groups=in_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(in_ch, 3, 1),
        )
        nn.init.normal_(self.detail_head[-1].weight, std=1e-3)
        nn.init.zeros_(self.detail_head[-1].bias)

        # Reliability-conditioned adaptive strength gates (g_phys: 3ch, g_detail: 3ch)
        gate_in = in_ch + (6 if use_cre else 3)
        self.gate_head = nn.Sequential(
            nn.Conv2d(gate_in, in_ch // 2, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(in_ch // 2, 6, 1),
        )
        nn.init.normal_(self.gate_head[-1].weight, std=1e-3)
        # Start conservative: g_phys ~ 0.15, g_detail ~ 0.50
        with torch.no_grad():
            self.gate_head[-1].bias.copy_(torch.tensor([-1.7, -1.7, -1.7, 0.0, 0.0, 0.0]))

    def forward(
        self,
        feat: torch.Tensor,
        x_in: torch.Tensor,
        i_phys: torch.Tensor,
        r_map: torch.Tensor,
        loc_sigma: torch.Tensor,
    ):
        if not self.use_aesc:
            res = self.simple_head(feat).float()
            out = x_in.float() + res
            return out, None, None, None

        r_in = r_map.to(feat.dtype) if (self.use_cre and r_map is not None) else torch.full_like(x_in, 0.5)
        color_params = self.color_head(torch.cat((feat, 1.0 - r_in), dim=1)).float()
        detail_res = self.detail_head(feat).float()

        gate_parts = [feat, 1.0 - r_in]
        if self.use_cre and loc_sigma is not None:
            gate_parts.append(loc_sigma.to(feat.dtype))
        gates_raw = self.gate_head(torch.cat(gate_parts, dim=1)).float()

        with torch.autocast(device_type=x_in.device.type, enabled=False):
            xf = x_in.float().clamp(0.0, 1.0)
            # Smooth local 3x3 color-affine + quadratic tone
            da = 1.5 * color_params[:, :9].tanh().unflatten(1, (3, 3))
            eye3 = torch.eye(3, device=xf.device, dtype=xf.dtype).view(1, 3, 3, 1, 1)
            db = 0.75 * color_params[:, 9:12].tanh()
            dq = 0.75 * color_params[:, 12:15].tanh()
            i_color = ((eye3 + da) * xf[:, None]).sum(dim=2) + db + dq * xf * (1.0 - xf)

            g_phys_raw, g_det_raw = gates_raw.split(3, dim=1)
            g_phys = torch.sigmoid(g_phys_raw) if (self.use_cre and i_phys is not None) else torch.zeros_like(xf)
            g_detail = torch.sigmoid(g_det_raw)

            base = (1.0 - g_phys) * i_color + g_phys * (i_phys.float() if i_phys is not None else xf)
            out = base + g_detail * (0.5 * detail_res.tanh())
        return out, i_color, g_phys, g_detail


class CRGNet(nn.Module):
    """Unified Channel-Reliability-Guided Network for Underwater Image Restoration (~0.92M params)."""

    def __init__(
        self,
        c0: int = 32,
        c1: int = 56,
        c2: int = 88,
        c3: int = 120,
        enc_blocks=(2, 2, 2),
        mid_blocks: int = 2,
        dec_blocks=(2, 2, 2),
        ref_blocks: int = 2,
        film_dim: int = 32,
        cre_hidden: int = 24,
        ffn_expand: int = 1,
        use_cre: bool = True,
        use_rcr: bool = True,
        use_aesc: bool = True,
        use_coarse_fft: bool = True,
    ):
        super().__init__()
        self.use_cre = use_cre
        self.use_rcr = use_rcr and use_cre
        self.use_aesc = use_aesc
        self.use_coarse_fft = use_coarse_fft

        self.water_enc = WaterStatsEncoder(film_dim=film_dim)
        if use_cre:
            self.cre = ChannelReliabilityEstimator(hidden=cre_hidden, film_dim=film_dim)

        # Reliability-Weighted Dual-Stream Stem:
        # When use_cre: [x_in (3), x_in * r (3), i_phys (3), (i_phys - x_in) * (1 - r) (3), r (3)] = 15 ch
        stem_in = 15 if use_cre else 3
        self.stem = nn.Conv2d(stem_in, c0, 3, padding=1)

        # Encoder (H -> H/2 -> H/4 -> H/8)
        self.enc0 = nn.ModuleList([RCRSpatialBlock(c0, film_dim, ffn_expand, self.use_rcr) for _ in range(enc_blocks[0])])
        self.down0 = nn.Conv2d(c0, c1, 2, stride=2)

        self.enc1 = nn.ModuleList([RCRSpatialBlock(c1, film_dim, ffn_expand, self.use_rcr) for _ in range(enc_blocks[1])])
        self.down1 = nn.Conv2d(c1, c2, 2, stride=2)

        self.enc2 = nn.ModuleList([
            RCRCrossAttnBlock(c2, num_heads=4, film_dim=film_dim, ffn_expand=ffn_expand, use_reliability=self.use_rcr)
            for _ in range(enc_blocks[2])
        ])
        self.down2 = nn.Conv2d(c2, c3, 2, stride=2)

        # Bottleneck (H/8): Donor->Receiver Cross-Channel Attention + Global Spectral FFT
        self.mid = nn.ModuleList([
            RCRCrossAttnBlock(c3, num_heads=4, film_dim=film_dim, ffn_expand=ffn_expand, use_reliability=self.use_rcr)
            for _ in range(mid_blocks)
        ])
        self.mid_fft = CoarseFFTBlock(c3) if use_coarse_fft else nn.Identity()

        # Decoder (H/8 -> H/4 -> H/2 -> H)
        self.up2 = nn.Sequential(nn.Conv2d(c3, c2 * 4, 1, bias=False), nn.PixelShuffle(2))
        self.fuse2 = nn.Conv2d(2 * c2, c2, 1)
        self.dec2 = nn.ModuleList([
            RCRCrossAttnBlock(c2, num_heads=4, film_dim=film_dim, ffn_expand=ffn_expand, use_reliability=self.use_rcr)
            for _ in range(dec_blocks[0])
        ])

        self.up1 = nn.Sequential(nn.Conv2d(c2, c1 * 4, 1, bias=False), nn.PixelShuffle(2))
        self.fuse1 = nn.Conv2d(2 * c1, c1, 1)
        self.dec1 = nn.ModuleList([RCRSpatialBlock(c1, film_dim, ffn_expand, self.use_rcr) for _ in range(dec_blocks[1])])

        self.up0 = nn.Sequential(nn.Conv2d(c1, c0 * 4, 1, bias=False), nn.PixelShuffle(2))
        self.fuse0 = nn.Conv2d(2 * c0, c0, 1)
        self.dec0 = nn.ModuleList([RCRSpatialBlock(c0, film_dim, ffn_expand, self.use_rcr) for _ in range(dec_blocks[2])])

        # Full-Resolution Refinement
        self.refine = nn.ModuleList([RCRSpatialBlock(c0, film_dim, ffn_expand, self.use_rcr) for _ in range(ref_blocks)])

        # Module 3: Reliability-Aware Adaptive Enhancement Strength Controller (AESC)
        self.aesc = AdaptiveStrengthController(c0, use_aesc=use_aesc, use_cre=use_cre)

    @staticmethod
    def _run_stage(blocks: nn.ModuleList, x: torch.Tensor, r_s: torch.Tensor, w_emb: torch.Tensor) -> torch.Tensor:
        for blk in blocks:
            x = blk(x, r_s, w_emb)
        return x

    def forward(self, image: torch.Tensor, return_aux: bool = False):
        b, _, h0, w0 = image.shape
        pad_h = (-h0) % 8
        pad_w = (-w0) % 8
        x_in = F.pad(image, (0, pad_w, 0, pad_h), mode="reflect") if (pad_h or pad_w) else image

        w_emb = self.water_enc(x_in)

        if self.use_cre:
            r0, i_phys, b_veil, t_map, loc_sigma = self.cre(x_in, w_emb)
            r1 = F.avg_pool2d(r0, 2)
            r2 = F.avg_pool2d(r1, 2)
            r3 = F.avg_pool2d(r2, 2)

            rt = r0.to(x_in.dtype)
            pt = i_phys.to(x_in.dtype)
            stem_in = torch.cat(
                (
                    2.0 * x_in - 1.0,
                    (2.0 * x_in - 1.0) * rt,
                    2.0 * pt - 1.0,
                    (pt - x_in) * (1.0 - rt),
                    2.0 * rt - 1.0,
                ),
                dim=1,
            )
        else:
            r0 = r1 = r2 = r3 = None
            i_phys = b_veil = t_map = loc_sigma = None
            stem_in = 2.0 * x_in - 1.0

        # Encoder
        e0 = self._run_stage(self.enc0, self.stem(stem_in), r0, w_emb)
        e1 = self._run_stage(self.enc1, self.down0(e0), r1, w_emb)
        e2 = self._run_stage(self.enc2, self.down1(e1), r2, w_emb)
        m = self.mid_fft(self._run_stage(self.mid, self.down2(e2), r3, w_emb))

        # Decoder
        d2 = self._run_stage(self.dec2, self.fuse2(torch.cat((self.up2(m), e2), dim=1)), r2, w_emb)
        d1 = self._run_stage(self.dec1, self.fuse1(torch.cat((self.up1(d2), e1), dim=1)), r1, w_emb)
        d0 = self._run_stage(self.dec0, self.fuse0(torch.cat((self.up0(d1), e0), dim=1)), r0, w_emb)
        feat = self._run_stage(self.refine, d0, r0, w_emb)

        out, i_color, g_phys, g_detail = self.aesc(feat, x_in, i_phys, r0, loc_sigma)

        if pad_h or pad_w:
            out = out[:, :, :h0, :w0]
            if return_aux:
                if r0 is not None:
                    r0 = r0[:, :, :h0, :w0]
                if i_phys is not None:
                    i_phys = i_phys[:, :, :h0, :w0]
                if i_color is not None:
                    i_color = i_color[:, :, :h0, :w0]
                if g_phys is not None:
                    g_phys = g_phys[:, :, :h0, :w0]
                if g_detail is not None:
                    g_detail = g_detail[:, :, :h0, :w0]

        if return_aux:
            aux = {
                "r_map": r0,
                "i_phys": i_phys,
                "i_color": i_color,
                "g_phys": g_phys,
                "g_detail": g_detail,
            }
            return out, aux
        return out
