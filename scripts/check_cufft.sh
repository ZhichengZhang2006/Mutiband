#!/usr/bin/env bash
env | grep -E 'CUDA|LD_LIBRARY' || true
for py in /home/user/Conda/*/bin/python; do
  echo "=== $py ==="
  "$py" -c 'import torch; x=torch.randn(2,4,32,32,device="cuda"); print(torch.__version__, torch.fft.rfft2(x).shape)' 2>&1 | head -n 3
done
