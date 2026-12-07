"""ONNX export for the interpolator students, with the grid tables optionally stored as float16.

float16 tables halve the file, so a student twice as large fits under the 2 GiB ONNX limit. The graph reads
table rows with Gather and casts only those rows to float32 (standard ONNX ops; still a learned grid model).

Run: python -m interp_andrea.export --init <student run out dir> [--half]
Writes model.onnx and submission.zip into $OUT_DIR and reports the agreement with the PyTorch model.
"""

import argparse
import copy
import json
import os
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch import nn

from overfit.models import PRIMES, build
from overfit.train import strip


class HalfGrid(nn.Module):
    """overfit.models.HashGrid with float16 tables (inference only). Same indices and weights."""

    def __init__(self, enc):
        super().__init__()
        self.res, self.size, self.dense, self.out_dim = enc.res, enc.size, enc.dense, enc.out_dim
        for i, t in enumerate(enc.tables):
            self.register_buffer(f"table{i}", t.detach().half())

    def forward(self, coords):
        u = (coords[:, 0] + 180) / 360
        v = (coords[:, 1] + 90) / 180
        out = []
        for i, (r, size, dense) in enumerate(zip(self.res, self.size, self.dense)):
            x, y = u * (2 * r), v * r
            x0, y0 = x.floor(), y.floor()
            fx, fy = (x - x0)[:, None], (y - y0)[:, None]
            xi, yi = x0.long(), y0.long().clamp(0, r - 1)
            cx = (torch.stack((xi, xi + 1, xi, xi + 1), dim=1)) % (2 * r)
            cy = torch.stack((yi, yi, yi + 1, yi + 1), dim=1)
            idx = cy * (2 * r) + cx if dense else (cx * PRIMES[0] + cy * PRIMES[1]) % size
            w = torch.cat(((1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy), dim=1)
            f = torch.nn.functional.embedding(idx, getattr(self, f"table{i}")).float()  # Gather, then Cast
            out.append((w[:, :, None] * f).sum(1))
        return torch.cat(out, dim=1)


def export(model, out, half=False, zip_level=1, check_points=None):
    """Write out/model.onnx and out/submission.zip. Returns sizes and the agreement with `model` on check_points."""
    cpu = copy.deepcopy(model).cpu().eval()
    ref = cpu
    if half:
        ref = copy.deepcopy(cpu)
        cpu.encoder = HalfGrid(cpu.encoder)
    path = out / "model.onnx"
    torch.onnx.export(
        cpu, (torch.zeros(2, 2),), input_names=["coords"], output_names=["logits"],
        dynamic_shapes=({0: torch.export.Dim("batch", min=1)},), dynamo=True,
    ).save(path)
    assert not (out / "model.onnx.data").exists(), "the model was saved with external data: over 2 GiB?"
    strip(path)
    with zipfile.ZipFile(out / "submission.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=zip_level) as zf:
        zf.write(path, arcname="model.onnx")
    res = {"onnx_mb": path.stat().st_size / 1e6, "zip_mb": (out / "submission.zip").stat().st_size / 1e6, "half": half}
    if check_points is not None:
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
        sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        x = check_points.cpu().float()
        got = torch.from_numpy(sess.run(["logits"], {"coords": x.numpy()})[0])
        with torch.inference_mode():
            want = ref(x)
        res["onnx_agreement"] = float((got.argmax(1) == want.argmax(1)).float().mean())
        res["onnx_max_logit_diff"] = float((got - want).abs().max())
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True, help="student run out dir with model.pt and metrics.json")
    ap.add_argument("--half", action="store_true")
    ap.add_argument("--zip-level", type=int, default=1)
    a = ap.parse_args()
    init = Path(a.init).expanduser()
    out = Path(os.environ.get("OUT_DIR", "outputs"))
    out.mkdir(parents=True, exist_ok=True)
    margs = argparse.Namespace(**json.loads((init / "metrics.json").read_text())["args"])
    model = build(margs)
    model.load_state_dict(torch.load(init / "model.pt", map_location="cpu"))
    g = torch.Generator().manual_seed(0)
    pts = torch.stack((torch.rand(200_000, generator=g) * 360 - 180, torch.rand(200_000, generator=g) * 140 - 60), dim=1)
    res = {"run_id": os.environ.get("RUN_ID"), "init": str(init), **export(model, out, a.half, a.zip_level, pts)}
    print(json.dumps(res, indent=2))
    (out / "metrics.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
