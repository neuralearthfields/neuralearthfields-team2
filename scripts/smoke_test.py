"""Check that a MARVIN job sees Python, PyTorch and (if requested) a GPU. Writes $OUT_DIR/metrics.json."""

import json
import os
import platform
import time

import torch

out = os.environ.get("OUT_DIR", ".")
info = {
    "run_id": os.environ.get("RUN_ID"),
    "host": platform.node(),
    "python": platform.python_version(),
    "torch": torch.__version__,
    "torch_cuda": torch.version.cuda,
    "cuda_available": torch.cuda.is_available(),
    "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
}
device = "cuda" if info["cuda_available"] else "cpu"
x = torch.randn(4096, 4096, device=device)
start = time.time()
for _ in range(10):
    y = x @ x
if device == "cuda":
    torch.cuda.synchronize()
info["matmul_10x_4096_seconds"] = round(time.time() - start, 3)
info["checksum_finite"] = bool(torch.isfinite(y).all())
print(json.dumps(info, indent=2))
with open(os.path.join(out, "metrics.json"), "w") as f:
    json.dump(info, f, indent=2)
