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


def load_lpips(device: torch.device):
    import pyiqa

    return pyiqa.create_metric("lpips-vgg", device=device).eval()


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
    return {
        "params": int(params),
        "params_M": round(params / 1e6, 4),
        "macs": macs,
        "gmacs": round(macs / 1e9, 4) if macs is not None else None,
        "runtime_s_per_img": round(dt, 6),
    }
