"""Student for idea X2: a coordinate network trained on the teacher's labels of the 1 km grid.

Training set: every HEALPix grid point labelled by interp_andrea.sat_label, plus the true 5 km labels.
The teacher's held-out 10 % of the 5 km points keep the teacher's label here, so the student's accuracy
on them is an honest estimate of the 1 km score (neither teacher nor student saw their true labels).

Run: python -m interp_andrea.sat_student --teacher <run out dir> --log2t 24 --finest 32768
Outputs in $OUT_DIR: model.pt, model.onnx, submission.zip, metrics.json.
"""

import argparse
import copy
import json
import math
import os
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from overfit.baseline import load
from overfit.models import build
from interp_andrea.smooth import shift
from overfit.train import strip


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True, help="teacher run out dir (for its seed and held-out share)")
    ap.add_argument("--nside", type=int, default=6520)
    ap.add_argument("--tag", default="", help="label set from interp_andrea.sat_label --tag (empty = the first set)")
    ap.add_argument("--encoder", default="hashgrid")
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--levels", type=int, default=16)
    ap.add_argument("--feats", type=int, default=2)
    ap.add_argument("--log2t", type=int, default=24)
    ap.add_argument("--base", type=int, default=16)
    ap.add_argument("--finest", type=int, default=32768)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=2**19)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-enc", type=float, default=1e-2)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--true-frac", type=float, default=0.1, help="share of each batch drawn from the true 5 km labels")
    ap.add_argument("--use-val-labels", action="store_true", help="final model: also train on the held-out true labels (no honest check then)")
    ap.add_argument("--min-conf", type=float, default=0.0, help="drop grid labels the teacher is less sure of than this")
    ap.add_argument("--jitter-km", type=float, default=0.0, help="Gaussian noise on training coordinates (km): smoother between grid points")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--no-export", action="store_true")
    ap.add_argument("--zip-level", type=int, default=1)
    return ap.parse_args()


@torch.inference_mode()
def accuracy(model, x, y, chunk=2**18):
    return sum(int((model(a).argmax(1) == b).sum()) for a, b in zip(x.split(chunk), y.split(chunk))) / max(len(y), 1)


def main():
    import healpy as hp

    args = parse()
    data = Path(os.environ.get("DATA_DIR", "data"))
    out = Path(os.environ.get("OUT_DIR", "outputs"))
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    t0 = time.time()

    # True labels, split exactly as the teacher split them.
    x5, y5 = load(data / "worldcover_train.parquet")
    tx, ty = (t.to(dev) for t in load(data / "worldcover_test.parquet"))
    ta = torch.load(Path(args.teacher).expanduser() / "teacher.pt", map_location="cpu")["args"]
    perm = torch.randperm(len(y5), generator=torch.Generator().manual_seed(ta.get("split_seed", ta["seed"])))
    n_val = int(len(y5) * ta["val_frac"])
    va, tr = perm[:n_val], perm[n_val:]
    if args.use_val_labels:
        tr = perm
    ipix5 = hp.ang2pix(args.nside, x5[:, 0].double().numpy(), x5[:, 1].double().numpy(), lonlat=True)

    # Teacher labels on the grid; drop the grid points whose true label we train on.
    parts = sorted((data / "aef").glob(f"grid_{args.nside}_{args.tag + '_' if args.tag else ''}part*.npz"))
    assert parts, "no label files for this nside and tag"
    z = [np.load(p) for p in parts]
    ipix = np.concatenate([q["ipix"] for q in z]).astype(np.int64)
    lab = np.concatenate([q["label"] for q in z])
    conf = np.concatenate([q["conf"] for q in z])
    keep = ~np.isin(ipix, ipix5[tr.numpy()])
    if args.min_conf > 0:
        keep &= conf >= args.min_conf * 255
    in_grid_val = float(np.isin(ipix5[va.numpy()], ipix).mean())
    ipix, lab = ipix[keep], lab[keep]
    lon, lat = hp.pix2ang(args.nside, ipix, lonlat=True)
    lon = np.where(lon > 180, lon - 360, lon)
    xg = torch.from_numpy(np.column_stack((lon, lat)).astype("float32")).to(dev)
    yg = torch.from_numpy(lab.astype(np.int64)).to(dev)
    del lon, lat, ipix, lab, conf, z
    xt, yt = x5[tr].to(dev), y5[tr].to(dev)
    xv, yv = x5[va].to(dev), y5[va].to(dev)
    print(f"grid points {len(yg):,} from {len(parts)} parts; true 5 km labels {len(yt):,}; held-out {len(yv):,} "
          f"({in_grid_val:.4f} of them have a teacher label); load {time.time() - t0:.0f} s", flush=True)

    model = build(args).to(dev)
    params = sum(p.numel() for p in model.parameters())
    print(f"{params:,} stored values", flush=True)
    opt = torch.optim.Adam(
        [{"params": model.encoder.parameters(), "lr": args.lr_enc}, {"params": model.head.parameters(), "lr": args.lr}],
        betas=(0.9, 0.99), eps=1e-15,
    )
    warm = min(500, args.steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(s / args.steps * math.pi)))
    fwd = torch.compile(model) if args.compile else model
    k = int(args.batch * args.true_frac)
    sub = torch.randint(0, len(yg), (2_000_000,), device=dev)
    log, t0 = [], time.time()
    for step in range(1, args.steps + 1):
        ig = torch.randint(0, len(yg), (args.batch - k,), device=dev)
        it = torch.randint(0, len(yt), (k,), device=dev)
        xb = torch.cat((xg[ig], xt[it]))
        if args.jitter_km > 0:
            n = torch.randn(len(xb), 2, device=dev) * args.jitter_km
            xb = shift(xb, n[:, 0], n[:, 1])
        loss = F.cross_entropy(fwd(xb), torch.cat((yg[ig], yt[it])))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % args.eval_every == 0 or step == args.steps:
            model.eval()
            log.append({"step": step, "loss": round(loss.item(), 4),
                        "acc_heldout_5km": round(accuracy(model, xv, yv), 4),
                        "acc_test_2655": round(accuracy(model, tx, ty), 4),
                        "fidelity_grid": round(accuracy(model, xg[sub], yg[sub]), 4),
                        "acc_true_5km_train": round(accuracy(model, xt[:500_000], yt[:500_000]), 4),
                        "sec": round(time.time() - t0, 1)})
            model.train()
            print(log[-1], flush=True)
    torch.save(model.state_dict(), out / "model.pt")
    model.eval()
    acc5 = accuracy(model, x5.to(dev), y5.to(dev))
    metrics = {
        "run_id": os.environ.get("RUN_ID"), "args": vars(args), "stored_values": params, "grid_points": len(yg),
        "acc_heldout_5km": accuracy(model, xv, yv), "heldout_points": len(yv), "heldout_is_honest": not args.use_val_labels,
        "acc_test_2655": accuracy(model, tx, ty), "fidelity_grid": accuracy(model, xg[sub], yg[sub]),
        "acc_5km": acc5, "errors_5km": round((1 - acc5) * len(y5)), "train_seconds": round(time.time() - t0, 1), "log": log,
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    if not args.no_export:
        cpu = copy.deepcopy(model).cpu().eval()
        torch.onnx.export(
            cpu, (torch.zeros(2, 2),), input_names=["coords"], output_names=["logits"],
            dynamic_shapes=({0: torch.export.Dim("batch", min=1)},), dynamo=True,
        ).save(out / "model.onnx")
        (out / "model.onnx.data").unlink(missing_ok=True)
        strip(out / "model.onnx")
        with zipfile.ZipFile(out / "submission.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=args.zip_level) as zf:
            zf.write(out / "model.onnx", arcname="model.onnx")
        metrics["onnx_mb"] = (out / "model.onnx").stat().st_size / 1e6
        metrics["zip_mb"] = (out / "submission.zip").stat().st_size / 1e6
        (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({k_: v for k_, v in metrics.items() if k_ != "log"}, indent=2))


if __name__ == "__main__":
    main()
