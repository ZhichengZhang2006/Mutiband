"""Exact evaluation metrics (matching baseline_a0/metrics_local.py) and efficiency profiling."""

import copy
import time
import numpy as np
import torch
from scipy import ndimage
from skimage.color import deltaE_ciede2000, rgb2lab
from skimage.metrics import structural_similarity


def paired_metrics(pred: np.ndarray, target: np.ndarray) -> dict:
    mse_01 = float(np.mean((pred.astype(np.float64) - target.astype(np.float64)) ** 2))
    mse_255 = float(np.mean((pred.astype(np.float64) * 255.0 - target.astype(np.float64) * 255.0) ** 2))
    return {
        "psnr": float(-10.0 * np.log10(max(mse_01, 1e-12))),
        "ssim": float(
            structural_similarity(
                pred,
                target,
                data_range=1,
                channel_axis=-1,
                gaussian_weights=True,
                sigma=1.5,
                use_sample_covariance=False,
                win_size=11,
            )
        ),
        "mse": mse_255,
        "deltae00": float(deltaE_ciede2000(rgb2lab(pred), rgb2lab(target)).mean()),
    }


def uiqm(pred: np.ndarray) -> float:
    image = pred.astype(np.float64) * 255.0
    differences = [image[..., 0] - image[..., 1], image[..., :2].mean(-1) - image[..., 2]]
    means, variances = [], []
    for value in differences:
        flat = np.sort(value.ravel())
        lo = int(np.ceil(len(flat) * 0.1)) + 1
        hi = len(flat) - int(np.floor(len(flat) * 0.1))
        denom = len(flat) - np.ceil(len(flat) * 0.1) - np.floor(len(flat) * 0.1)
        mean = flat[lo:hi].sum() / denom
        means.append(mean)
        variances.append(np.mean((value - mean) ** 2))
    color = -0.0268 * np.linalg.norm(means) + 0.1586 * np.sqrt(sum(variances))

    def extrema(value):
        h, w = value.shape[:2]
        blocks = value[: h // 10 * 10, : w // 10 * 10].reshape(h // 10, 10, w // 10, 10, -1)
        return blocks.max((1, 3, 4)), blocks.min((1, 3, 4))

    sharp = 0.0
    for channel, weight in zip(image.transpose(2, 0, 1), (0.299, 0.587, 0.144)):
        edge = np.hypot(ndimage.sobel(channel, 0), ndimage.sobel(channel, 1))
        high, low = extrema(channel * edge * 255.0 / max(float(edge.max()), 1e-12))
        sharp += weight * 2.0 * np.where(low > 0, np.log(np.maximum(high, 1e-12) / np.maximum(low, 1e-12)), 0.0).mean()
    high, low = extrema(image)
    ratio = (high - low) / np.maximum(high + low, 1e-12)
    contrast = -np.mean(ratio * np.log(np.maximum(ratio, 1e-12)))
    return float(0.0282 * color + 0.2953 * sharp + 3.5753 * contrast)


def nr_metrics(pred: np.ndarray) -> dict:
    lab = rgb2lab(pred)
    light, a, b = lab[..., 0] / 100.0, lab[..., 1] / 128.0, lab[..., 2] / 128.0
    chroma = np.hypot(a, b)
    sat = chroma / np.sqrt(chroma ** 2 + light ** 2 + 1e-12)
    uciqe = 0.468 * chroma.std() + 0.2745 * np.diff(np.percentile(light, [1, 99]))[0] + 0.2576 * sat.mean()
    gray = np.rint((pred * [0.2126, 0.7152, 0.0722]).sum(-1) * 255.0).astype(np.uint8)
    hist = np.bincount(gray.ravel(), minlength=256) / gray.size
    return {
        "uciqe": float(uciqe),
        "entropy": float(-(hist[hist > 0] * np.log2(hist[hist > 0])).sum()),
        "uiqm": uiqm(pred),
    }


def mambacue_metrics(pred: np.ndarray, target: np.ndarray = None) -> dict:
    """Exact MambaCue/utils/metrics.py protocol (SSIM win_size=5, /100 CIELab UCIQE, 8x8 UIQM)."""
    import cv2

    p01 = np.nan_to_num(np.clip(pred.astype(np.float64), 0.0, 1.0))
    lab = rgb2lab(p01)
    lum = lab[..., 0] / 100.0
    chroma = np.hypot(lab[..., 1], lab[..., 2]) / 100.0
    sorted_lum = np.sort(lum.reshape(-1))
    tail = max(1, sorted_lum.size // 100)
    contrast_lum = float(np.mean(sorted_lum[-tail:]) - np.mean(sorted_lum[:tail]))
    sat = chroma / np.sqrt(chroma ** 2 + lum ** 2 + 1e-12)
    uciqe_m = 0.4680 * float(np.std(chroma)) + 0.2745 * contrast_lum + 0.2576 * float(np.mean(sat))

    img255 = p01 * 255.0
    r, g, b = img255[..., 0], img255[..., 1], img255[..., 2]
    diff_rg = r - g
    diff_yb = 0.5 * (r + g) - b
    means, vars_ = [], []
    for v in (diff_rg, diff_yb):
        sv = np.sort(v.reshape(-1))
        tr = int(sv.size * 0.1)
        trimmed = sv[tr:-tr] if tr > 0 and 2 * tr < sv.size else sv
        m = float(np.mean(trimmed))
        means.append(m)
        vars_.append(float(np.mean((v - m) ** 2)))
    uicm = -0.0268 * float(np.hypot(means[0], means[1])) + 0.1586 * float(np.sqrt(vars_[0] + vars_[1]))

    h, w = img255.shape[:2]
    uism = 0.0
    for ch_idx, wt in enumerate((0.299, 0.587, 0.114)):
        ch = img255[..., ch_idx]
        gx = cv2.Sobel(ch, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(ch, cv2.CV_64F, 0, 1, ksize=3)
        edge_img = np.hypot(gx, gy) * ch
        eme_sum, blk_cnt = 0.0, 0
        for row in range(0, h, 8):
            for col in range(0, w, 8):
                blk = edge_img[row : min(row + 8, h), col : min(col + 8, w)]
                bmin, bmax = float(np.min(blk)), float(np.max(blk))
                blk_cnt += 1
                if bmax > bmin:
                    eme_sum += float(np.log(max(bmax, 1.0) / max(bmin, 1.0)))
        uism += wt * (2.0 * eme_sum / blk_cnt if blk_cnt else 0.0)

    uiconm_terms, blk_cnt = 0.0, 0
    for row in range(0, h, 8):
        for col in range(0, w, 8):
            blk = img255[row : min(row + 8, h), col : min(col + 8, w), :]
            bmin, bmax = float(np.min(blk)), float(np.max(blk))
            c = (bmax - bmin) / (bmax + bmin + 1e-12)
            blk_cnt += 1
            if c > 0.0:
                uiconm_terms += float(c * np.log(c + 1e-12))
    uiconm = -uiconm_terms / blk_cnt if blk_cnt else 0.0
    uiqm_m = float(0.0282 * uicm + 0.2953 * uism + 3.5753 * uiconm)

    out = {"uciqe_m": float(uciqe_m), "uiqm_m": uiqm_m}
    if target is not None:
        out["ssim5"] = float(
            structural_similarity(
                target,
                pred,
                data_range=1.0,
                channel_axis=-1,
                win_size=5,
            )
        )
    return out


def load_lpips(device: torch.device):
    try:
        import pyiqa

        return pyiqa.create_metric("lpips-vgg", device=device).eval()
    except Exception as exc:
        print(f"[WARN] pyiqa lpips-vgg unavailable offline ({exc}); trying fallback lpips or NaN.", flush=True)
        try:
            import sys
            extra = "/home/user/orm_v5_gold/extra_deps"
            if extra not in sys.path:
                sys.path.insert(0, extra)
            import lpips as lpips_pkg

            fn = lpips_pkg.LPIPS(net="vgg", verbose=False).to(device).eval()

            def _wrapped(pred, target):
                return fn(pred * 2.0 - 1.0, target * 2.0 - 1.0).mean()

            return _wrapped
        except Exception:
            return lambda pred, target: torch.tensor(float("nan"), device=pred.device)


@torch.no_grad()
def profile_model(model: torch.nn.Module, device: torch.device, size: int = 256) -> dict:
    model.eval()
    params = sum(p.numel() for p in model.parameters())
    x = torch.rand(1, 3, size, size, device=device)
    macs = None
    try:
        from thop import profile

        macs_val, _ = profile(copy.deepcopy(model), inputs=(x,), verbose=False)
        macs = float(macs_val)
    except Exception:
        macs = None

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for _ in range(30):
        _ = model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    n_runs = 100
    t0 = time.perf_counter()
    for _ in range(n_runs):
        _ = model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / n_runs
    peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2) if device.type == "cuda" else None
    return {
        "params": int(params),
        "params_M": round(params / 1e6, 4),
        "macs": macs,
        "gmacs": round(macs / 1e9, 4) if macs is not None else None,
        "runtime_s_per_img": round(dt, 6),
        "throughput_fps": round(1.0 / max(dt, 1e-9), 2),
        "peak_vram_mb": peak_vram_mb,
    }
