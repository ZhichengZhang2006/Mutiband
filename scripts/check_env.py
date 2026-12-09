import hashlib
import importlib.util
import json
import torch

print("torch:", torch.__version__, "cuda:", torch.cuda.is_available(), "bf16:", torch.cuda.is_bf16_supported())
if torch.cuda.is_available():
    print("device:", torch.cuda.get_device_name(0))
print("pkgs:", {p: importlib.util.find_spec(p) is not None for p in ("scipy", "skimage", "pyiqa", "cv2", "thop", "fvcore", "lpips")})

p = "/home/user/multiband_research/manifests"
hashes = {}
for d in ("UIEB", "LSUI", "UFO", "EUVP-s", "EUVP-d"):
    hashes[d] = {}
    for s in ("train", "val", "test"):
        with open(f"{p}/{d}/{s}.csv", "rb") as f:
            hashes[d][s] = hashlib.sha256(f.read()).hexdigest()
print("MANIFEST_HASHES=" + json.dumps(hashes))
