"""Smoke test for DM-OBNet V2: identity init, params/MACs budget, VGG offline load, CutMix + BF16."""

import json
import numpy as np
import torch

from src.fft_ops import irfft2_ortho, rfft2_ortho
from src.losses import PhaseOperatorLoss
from src.metrics import profile_model
from src.models import DMOBNet
from src.train_exp import apply_paired_cutmix


def test_variant(width: int, width_hi: int, device: torch.device):
    model = DMOBNet(
        width=width,
        width_hi=width_hi,
        num_bins=8,
        norm_film=True,
        use_quad_tone=True,
        bound_ops=True,
        use_half_res_bridge=True,
        use_micro_res=True,
    ).to(device)
    model.eval()
    x = torch.rand(2, 3, 256, 256, device=device)
    with torch.no_grad():
        out, aux = model(x, return_aux=True)
    init_diff = (out - x).abs().max().item()
    j1_diff = (aux["j1"] - x).abs().max().item()
    eff = profile_model(model, device, size=256)
    print(f"[width={width}, width_hi={width_hi}] init_diff={init_diff:.2e}, j1_diff={j1_diff:.2e}, eff={json.dumps(eff)}")
    assert init_diff < 1e-5, f"Expected identity init, got {init_diff}"
    return model, eff


def main():
    x_cpu = torch.randn(2, 8, 32, 32)
    ref = torch.fft.rfft2(x_cpu, norm="ortho")
    re, im = rfft2_ortho(x_cpu)
    fft_err = max((re - ref.real).abs().max().item(), (im - ref.imag).abs().max().item())
    inv_err = (irfft2_ortho(re, im, 32, 32) - x_cpu).abs().max().item()
    print(f"rfft2_ortho check: max_fft_err={fft_err:.2e}, max_inv_err={inv_err:.2e}")
    assert fft_err < 5e-5 and inv_err < 5e-5

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    _, eff56 = test_variant(56, 32, device)
    model, eff60 = test_variant(60, 32, device)

    # Test CutMix + VGG offline perceptual loss + BF16 forward/backward
    model.train()
    crit = PhaseOperatorLoss(w_perc=0.05).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    rng = np.random.default_rng(42)
    x = torch.rand(2, 3, 256, 256, device=device)
    tgt = torch.rand(2, 3, 256, 256, device=device)
    x_cm, tgt_cm = apply_paired_cutmix(x, tgt, rng)

    opt.zero_grad()
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        pred, aux = model(x_cm, return_aux=True)
    loss = crit(pred, tgt_cm, x_cm, aux)
    assert torch.isfinite(loss), f"Non-finite loss: {loss}"
    loss.backward()
    for name, p in model.named_parameters():
        if p.grad is not None and not torch.isfinite(p.grad).all():
            raise FloatingPointError(f"Non-finite grad in {name}")
    opt.step()
    print(f"V2 Smoke forward+backward (with VGG offline + CutMix) OK! loss={loss.item():.4f}")


if __name__ == "__main__":
    main()
