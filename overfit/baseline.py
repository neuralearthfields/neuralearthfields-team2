"""Organizers' starter baseline (Wrap encoder + MLP, ~1 M params), as a plain script.

Same model and settings as starter.ipynb (5000 steps, batch 4096, Adam 1e-3, seed 0),
without Lightning. Writes model.onnx, submission.zip and metrics.json to $OUT_DIR.

Run: python -m overfit.baseline [--steps N]
"""

import argparse
import copy
import json
import os
import time
import zipfile
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from torch import nn

CLASS_CODES = np.array([10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100], dtype="uint8")


def load(path):
    table = pq.read_table(path, columns=["worldcover", "geometry"])
    lon = pc.struct_field(table["geometry"], "x").to_numpy()
    lat = pc.struct_field(table["geometry"], "y").to_numpy()
    coords = torch.from_numpy(np.column_stack((lon, lat)).astype("float32"))
    targets = torch.from_numpy(np.searchsorted(CLASS_CODES, table["worldcover"].to_numpy()))
    return coords, targets


class Wrap(nn.Module):
    def forward(self, coords):
        radians = coords * (torch.pi / 180)
        return torch.stack((radians.cos(), radians.sin()), dim=-1).flatten(1)


def make_model(a=992, b=496, c=992):
    return nn.Sequential(
        Wrap(), nn.Linear(4, a), nn.ReLU(), nn.Linear(a, b), nn.ReLU(),
        nn.Linear(b, c), nn.ReLU(), nn.Linear(c, 11),
    )


@torch.inference_mode()
def predict(model, coords, device, chunk=2**18):
    return torch.cat([model(x.to(device)).argmax(1).cpu() for x in coords.split(chunk)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    data = Path(os.environ.get("DATA_DIR", "data"))
    out = Path(os.environ.get("OUT_DIR", "outputs"))
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")

    train_x, train_y = load(data / "worldcover_train.parquet")
    test_x, test_y = load(data / "worldcover_test.parquet")
    gx, gy = train_x.to(device), train_y.to(device)
    model = make_model().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    t0 = time.time()
    for step in range(1, args.steps + 1):
        idx = torch.randint(0, len(gy), (args.batch,), device=device)
        loss = F.cross_entropy(model(gx[idx]), gy[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 500 == 0:
            print(f"step {step} loss {loss.item():.4f} {time.time() - t0:.0f}s", flush=True)
    model.eval()

    errors = int((predict(model, train_x, device) != train_y).sum())
    test_acc = float((predict(model, test_x, device) == test_y).float().mean())

    torch.onnx.export(
        copy.deepcopy(model).cpu().eval(), (torch.zeros(2, 2),),
        input_names=["coords"], output_names=["logits"],
        dynamic_shapes=({0: torch.export.Dim("batch", min=1)},), dynamo=True,
    ).save(out / "model.onnx")
    with zipfile.ZipFile(out / "submission.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.write(out / "model.onnx", arcname="model.onnx")

    metrics = {
        "run_id": os.environ.get("RUN_ID"),
        "args": vars(args),
        "params": sum(p.numel() for p in model.parameters()),
        "errors_5km": errors,
        "acc_5km": 1 - errors / len(train_y),
        "acc_test_2655": test_acc,
        "onnx_mb": (out / "model.onnx").stat().st_size / 1e6,
        "zip_mb": (out / "submission.zip").stat().st_size / 1e6,
        "train_seconds": round(time.time() - t0, 1),
    }
    print(json.dumps(metrics, indent=2))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
