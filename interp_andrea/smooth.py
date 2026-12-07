"""Interpolator tests: smooth models that vote over nearby 5 km labels (ideas I9, I10).

I9  --jitter-km S: every batch, each training point is moved by Gaussian noise (std S km) and keeps
    its label. The best answer at a location is then the Gaussian-weighted vote of the labels around
    it, so the network learns the vote directly. No neighbour search, and the ONNX is a plain network.
I10 --tta-km S --tta-n K: score the mean of the class probabilities at K shifted coordinates around
    each query (a fixed pattern, std S km). --export-tta-km / --export-tta-n put that into the ONNX.

Run: python -m interp_andrea.smooth --jitter-km 5 --encoder hashgrid --log2t 20 --finest 8192
     python -m interp_andrea.smooth --init <run out dir> --steps 0 --tta-km 2 3 5 8 --tta-n 16
Outputs in $OUT_DIR: model.pt (last step), model.onnx, submission.zip, metrics.json.
Accuracy is on the 2,655 test points (about +-0.9 %): rank ideas with it, confirm on the leaderboard.
"""

import argparse
import copy
import json
import math
import os
import time
import zipfile
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from overfit.baseline import load
from overfit.models import build
from overfit.train import strip

KM_PER_DEG = 111.195


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", choices=["fourier", "hashgrid"], default="hashgrid")
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--fourier-n", type=int, default=512)
    ap.add_argument("--fourier-scales", type=float, nargs="+", default=[1, 4, 16, 64, 256, 1024])
    ap.add_argument("--levels", type=int, default=16)
    ap.add_argument("--feats", type=int, default=2)
    ap.add_argument("--log2t", type=int, default=20)
    ap.add_argument("--base", type=int, default=8)
    ap.add_argument("--finest", type=int, default=8192)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=65536)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-enc", type=float, default=1e-2)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--jitter-km", type=float, nargs="+", default=[0.0],
                    help="std of the coordinate noise in km; several values = each sample draws one")
    ap.add_argument("--init", default=None, help="run out dir with model.pt + metrics.json (its model args are used)")
    ap.add_argument("--tta-km", type=float, nargs="*", default=[], help="score averaging over shifted points with these stds")
    ap.add_argument("--tta-n", type=int, nargs="*", default=[16], help="numbers of shifted points to try")
    ap.add_argument("--export-tta-km", type=float, default=0.0, help="put the averaging (this std) into the exported ONNX")
    ap.add_argument("--export-tta-n", type=int, default=16)
    ap.add_argument("--no-export", action="store_true")
    ap.add_argument("--fold", type=int, default=None, help="prior for the X2 teacher: leave out the teacher's held-out 10 %% and, if >= 0, this fold of the rest (-1 = no fold)")
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--train-file", default="worldcover_train.parquet")
    ap.add_argument("--test-file", default="worldcover_test.parquet")
    return ap.parse_args()


def shift(coords, east_km, north_km):
    """Move (lon, lat) points by km offsets; shapes broadcast. Longitude wraps, latitude is clamped."""
    lon, lat = coords[..., 0], coords[..., 1]
    c = (lat * (math.pi / 180)).cos().clamp(min=0.02)
    lon = lon + east_km / (KM_PER_DEG * c)
    lon = lon - 360 * ((lon + 180) / 360).floor()
    lat = (lat + north_km / KM_PER_DEG).clamp(-90, 90)
    return torch.stack((lon, lat), dim=-1)


def pattern(k, std_km):
    """K fixed offsets [K, 2] (east, north km) that sample a 2D Gaussian evenly (sunflower spiral)."""
    i = torch.arange(k, dtype=torch.float32)
    r = std_km * torch.sqrt(-2 * torch.log(1 - (i + 0.5) / k))
    a = i * (math.pi * (3 - math.sqrt(5)))
    return torch.stack((r * a.cos(), r * a.sin()), dim=1)


class Smoothed(nn.Module):
    """Mean class probability of `model` over K shifted copies of each query; returns log-probabilities."""

    def __init__(self, model, k, std_km):
        super().__init__()
        self.model = model
        self.k = k
        self.register_buffer("off", pattern(k, std_km))

    def forward(self, coords):
        pts = shift(coords[:, None, :], self.off[None, :, 0], self.off[None, :, 1])  # [B, K, 2]
        p = self.model(pts.reshape(-1, 2)).softmax(1).reshape(-1, self.k, 11).mean(1)
        return (p + 1e-9).log()


@torch.inference_mode()
def accuracy(model, x, y, chunk=2**15):
    return sum(int((model(a).argmax(1) == b).sum()) for a, b in zip(x.split(chunk), y.split(chunk))) / len(y)


def main():
    args = parse()
    data = Path(os.environ.get("DATA_DIR", "data"))
    out = Path(os.environ.get("OUT_DIR", "outputs"))
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")

    x, y = (t.to(dev) for t in load(data / args.train_file))
    tx, ty = (t.to(dev) for t in load(data / args.test_file))

    margs = args
    if args.init:
        init = Path(args.init).expanduser()
        margs = argparse.Namespace(**json.loads((init / "metrics.json").read_text())["args"])
    model = build(margs).to(dev)
    if args.init:
        model.load_state_dict(torch.load(init / "model.pt", map_location=dev))
    params = sum(p.numel() for p in model.parameters()) + sum(b.numel() for b in model.buffers())
    print(f"{params:,} stored values", flush=True)

    sig = torch.tensor(args.jitter_km, device=dev)
    pool_idx = None
    if args.fold is not None:  # same split as interp_andrea.sat_teacher
        perm = torch.randperm(len(y), generator=torch.Generator().manual_seed(args.split_seed)).to(dev)
        rest = perm[int(len(y) * args.val_frac):]
        pool_idx = rest if args.fold < 0 else rest[torch.arange(len(rest), device=dev) % args.folds != args.fold]
        print(f'training on {len(pool_idx):,} of {len(y):,} points (fold {args.fold} of {args.folds})', flush=True)
    log, t0 = [], time.time()
    if args.steps > 0:
        opt = torch.optim.Adam(
            [{"params": model.encoder.parameters(), "lr": args.lr_enc}, {"params": model.head.parameters(), "lr": args.lr}],
            betas=(0.9, 0.99), eps=1e-15,
        )
        warm = min(500, args.steps // 10)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(s / args.steps * math.pi))
        )
        fwd = torch.compile(model) if args.compile else model
        for step in range(1, args.steps + 1):
            idx = torch.randint(0, len(y), (args.batch,), device=dev)
            if pool_idx is not None:
                idx = pool_idx[torch.randint(0, len(pool_idx), (args.batch,), device=dev)]
            xb = x[idx]
            if sig.max() > 0:
                s = sig[torch.randint(0, len(sig), (args.batch,), device=dev)]
                n = torch.randn(args.batch, 2, device=dev) * s[:, None]
                xb = shift(xb, n[:, 0], n[:, 1])
            loss = F.cross_entropy(fwd(xb), y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            if step % args.eval_every == 0 or step == args.steps:
                model.eval()
                log.append({"step": step, "loss": round(loss.item(), 5), "acc_test": round(accuracy(model, tx, ty), 4),
                            "acc_5km": round(accuracy(model, x, y, 2**18), 4), "sec": round(time.time() - t0, 1)})
                model.train()
                print(log[-1], flush=True)
        torch.save(model.state_dict(), out / "model.pt")

    model.eval()
    if args.fold is not None:  # log-probabilities at every 5 km point and test point, for interp_andrea.sat_prior
        import numpy as np
        with torch.inference_mode():
            for name, pts in (('prior_train.npy', x), ('prior_test.npy', tx)):
                lp = torch.cat([model(a).log_softmax(1) for a in pts.split(2**18)])
                np.save(out / name, lp.half().cpu().numpy())
    acc_test = accuracy(model, tx, ty)
    acc_5km = accuracy(model, x, y, 2**18)
    tta = {}
    for s in args.tta_km:
        for k in args.tta_n:
            tta[f"std{s:g}km_n{k}"] = round(accuracy(Smoothed(model, k, s).to(dev), tx, ty), 4)
            print("tta", f"std {s:g} km, n {k}:", tta[f"std{s:g}km_n{k}"], flush=True)

    metrics = {
        "run_id": os.environ.get("RUN_ID"), "args": vars(args), "model_args": vars(margs), "stored_values": params,
        "acc_test_2655": acc_test, "acc_5km": acc_5km, "errors_5km": round((1 - acc_5km) * len(y)), "tta_acc_test_2655": tta,
        "train_seconds": round(time.time() - t0, 1), "log": log,
    }
    if not args.no_export:
        cpu = copy.deepcopy(model).cpu().eval()
        if args.export_tta_km > 0:
            cpu = Smoothed(cpu, args.export_tta_n, args.export_tta_km).eval()
            metrics["exported"] = f"smoothed std {args.export_tta_km:g} km n {args.export_tta_n}"
            metrics["acc_test_2655_exported"] = accuracy(cpu, tx.cpu(), ty.cpu())
        torch.onnx.export(
            cpu, (torch.zeros(2, 2),), input_names=["coords"], output_names=["logits"],
            dynamic_shapes=({0: torch.export.Dim("batch", min=1)},), dynamo=True,
        ).save(out / "model.onnx")
        (out / "model.onnx.data").unlink(missing_ok=True)
        strip(out / "model.onnx")
        with zipfile.ZipFile(out / "submission.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            z.write(out / "model.onnx", arcname="model.onnx")
        metrics["zip_mb"] = (out / "submission.zip").stat().st_size / 1e6
    print(json.dumps({k: v for k, v in metrics.items() if k != "log"}, indent=2))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
