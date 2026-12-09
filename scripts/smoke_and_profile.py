"""Smoke test: identity initialization, parameter/MACs budget, BF16 forward/backward, and timing."""

import json
import torch

from src.losses import PhaseOperatorLoss
from src.metrics import profile_model
from src.models import DMOBNet


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = DMOBNet(width=56, num_bins=8).to(device)
    model.eval()

    x = torch.rand(2, 3, 256, 256, device=device)
    with torch.no_grad():
        out, aux = model(x, return_aux=True)
    init_diff = (out - x).abs().max().item()
    j1_diff = (aux["j1"] - x).abs().max().item()
    print(f"Identity init check: max |out - x| = {init_diff:.2e}, max |j1 - x| = {j1_diff:.2e}")
    assert init_diff < 1e-5, f"Expected identity init, got {init_diff}"

    eff = profile_model(model, device, size=256)
    print("Efficiency:", json.dumps(eff, indent=2))

    # Forward + backward under BF16 autocast
    model.train()
    crit = PhaseOperatorLoss().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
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
    print(f"Smoke forward+backward OK! loss={loss.item():.4f}")


if __name__ == "__main__":
    main()
