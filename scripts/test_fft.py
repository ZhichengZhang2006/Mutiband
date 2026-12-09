import os
import torch

print("torch:", torch.__version__, "cuda_version:", torch.version.cuda)
for mode in ["default", "no_plan_cache"]:
    if mode == "no_plan_cache":
        torch.backends.cuda.cufft_plan_cache.max_size = 0
    for shape in [(2, 56, 32, 32), (2, 3, 256, 256)]:
        try:
            x = torch.randn(*shape, device="cuda", dtype=torch.float32)
            y = torch.fft.rfft2(x, norm="ortho")
            z = torch.fft.irfft2(y, s=shape[-2:], norm="ortho")
            print(mode, shape, "OK", float((x - z).abs().max()))
        except Exception as e:
            print(mode, shape, "FAIL:", repr(e))
