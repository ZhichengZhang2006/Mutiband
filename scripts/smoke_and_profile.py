"""Smoke test for DM-OBNet V3: identity init, params/MACs budget for width=60 & 64, and BF16 forward/backward."""

import json
import torch

from src.fft_ops import irfft2_ortho, rfft2_ortho
from src.losses import PhaseOperatorLoss
from src.metrics import profile_model
from src.models import DMOBNet


def test_v3(width: int, refiner_width: int, device: torch.device):
    model = DMOBNet(
        width=width,
        num_bins=8,
        norm_film=False,
        use_quad_tone=True,
        bound_ops=False,
        soft_bound_ops=True,
        use_half_res_bridge=False,
        use_micro_res=False,
        use_parallel_refiner=True,
        refiner_width=refiner_width,
    ).to(device)
    model.eval()
    x = torch.rand(2, 3, 256, 256, device=device)
    with torch.no_grad():
        out, aux = model(x, return_aux=True)
    init_diff = (out - x).abs().max().item()
    j1_diff = (aux["j1"] - x).abs().max().item()
    eff = profile_model(model, device, size=256)
    print(f"[V3 width={width}, refiner_width={refiner_width}] init_diff={init_diff:.2e}, j1_diff={j1_diff:.2e}, eff={json.dumps(eff)}")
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
    model60, eff60 = test_v3(60, 32, device)
    model64, eff64 = test_v3(64, 32, device)

    model = model64 if eff64["params"] < 500000 else model60
    model.train()
    crit = PhaseOperatorLoss(w_log_mse=1.0, log_eps=1e-4, w_mse=2.0, w_charb=2.0, w_ssim5=0.5, w_ssim11=1.0, w_edge=1.0, w_amp=0.05, w_phase=0.05, w_j1=0.15, w_op_tv=0.01, w_perc=0.0).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3)
    x = torch.rand(2, 3, 256, 256, device=device)
    tgt = torch.rand(2, 3, 256, 256, device=device)

    opt.zero_grad()
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        pred, aux = model(x, return_aux=True)
    loss = crit(pred, tgt, x, aux)
    assert torch.isfinite(loss), f"Non-finite loss: {loss}"
    loss.backward()
    for name, p in model.named_parameters():
        if p.grad is not None and not torch.isfinite(p.grad).all():
            raise FloatingPointError(f"Non-finite grad in {name}")
    opt.step()
    print(f"V3 Smoke forward+backward OK! loss={loss.item():.4f}")


if __name__ == "__main__":
    main()
