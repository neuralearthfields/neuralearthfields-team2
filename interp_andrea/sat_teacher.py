"""Teacher for idea X2: classify land cover from AlphaEarth embeddings (+ coordinates), trained on the 5 km labels.

Needs $DATA_DIR/aef/feat_L<level>_{train,test}.npz from interp_andrea.sat_sample.
Held-out check: a random 10 % of the 5 km points (never trained on) and the 2,655 test points.

Run: python -m interp_andrea.sat_teacher --level 5 [--pools 0 1 2] [--no-coords] [--no-emb]
Outputs in $OUT_DIR: teacher.pt (weights + settings), metrics.json.
"""

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from overfit.baseline import load
from overfit.models import unit_xyz


class Teacher(nn.Module):
    def __init__(self, pools=(0, 1, 2), coords=True, emb=True, width=1024, depth=4, n_freq=96, seed=0, dropout=0.0, n_extra=0):
        super().__init__()
        self.pools, self.coords, self.emb, self.n_extra = tuple(pools), coords, emb, n_extra
        g = torch.Generator().manual_seed(seed)
        scales = torch.tensor([1.0, 4.0, 16.0, 64.0]).repeat_interleave(n_freq // 4)
        self.register_buffer("B", torch.randn(n_freq, 3, generator=g) * scales[:, None])
        d = (64 * len(self.pools) + 1 if emb else 0) + (3 + 2 * n_freq if coords else 0) + n_extra
        layers = []
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.ReLU()] + ([nn.Dropout(dropout)] if dropout > 0 else [])
            d = width
        self.net = nn.Sequential(*layers, nn.Linear(d, 11))

    def forward(self, feat, valid, coords, extra=None):
        """feat [N, 192] (any float type), valid [N] bool, coords [N, 2] lon/lat degrees."""
        parts = []
        if self.emb:
            f = feat.float().reshape(len(feat), -1, 64)[:, list(self.pools)].flatten(1) * 8
            parts += [f, valid.float()[:, None]]
        if self.coords:
            p = unit_xyz(coords)
            q = p @ self.B.T
            parts += [p, q.sin(), q.cos()]
        if self.n_extra:
            parts.append(extra.float())
        return self.net(torch.cat(parts, dim=1))


@torch.inference_mode()
def probs(model, feat, valid, coords, extra=None, chunk=2**17):
    return torch.cat([model(feat[i:i + chunk], valid[i:i + chunk], coords[i:i + chunk],
                            None if extra is None else extra[i:i + chunk]).softmax(1) for i in range(0, len(feat), chunk)])


def from_checkpoint(path, dev):
    """Rebuild a saved teacher. Returns (model, its saved settings)."""
    ck = torch.load(Path(path).expanduser() / "teacher.pt", map_location=dev)
    a = ck["args"]
    model = Teacher(a["pools"], not a["no_coords"], not a["no_emb"], a["width"], a["depth"], seed=a["seed"],
                    dropout=a.get("dropout", 0.0), n_extra=11 if a.get("prior") else 0).to(dev)
    model.load_state_dict(ck["state"])
    return model.eval(), a


def prior_features(prior_dir, perm, n_val, folds=4):
    """Label-vote log-probabilities from interp_andrea.smooth --fold runs: out-of-fold at the training points,
    the all-folds model at the held-out and test points. Returns (train [N, 11], test [M, 11]) float16."""
    d = Path(prior_dir).expanduser()
    p = np.load(d / "all" / "prior_train.npy").copy()
    rest = perm[n_val:]
    for k in range(folds):
        idx = rest[np.arange(len(rest)) % folds == k]
        p[idx] = np.load(d / f"f{k}" / "prior_train.npy")[idx]
    return p, np.load(d / "all" / "prior_test.npy")


@torch.inference_mode()
def predict(model, feat, valid, coords, extra=None, chunk=2**17):
    return probs(model, feat, valid, coords, extra, chunk).argmax(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", type=int, default=5)
    ap.add_argument("--sets", nargs="+", default=None, help='feature sets to join, 3 groups of 64 each: "L5" "L4" "L3" (2021) or "2020_L5"')
    ap.add_argument("--pools", type=int, nargs="+", default=None, help="which feature groups to use (per level: own pixel, 3x3 mean, 9x9 mean); default all")
    ap.add_argument("--no-coords", action="store_true")
    ap.add_argument("--no-emb", action="store_true")
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=16384)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0, help="model init and batch order")
    ap.add_argument("--split-seed", type=int, default=0, help="which 10 %% is held out: keep it fixed across runs")
    ap.add_argument("--prior", default=None, help="out dir of an interp_andrea.smooth --fold job (f0..f3, all): label-vote log-probabilities as 11 extra inputs")
    ap.add_argument("--prior-folds", type=int, default=4)
    args = ap.parse_args()
    args.sets = args.sets or [f"L{args.level}"]
    args.pools = args.pools if args.pools is not None else list(range(3 * len(args.sets)))
    data = Path(os.environ.get("DATA_DIR", "data"))
    out = Path(os.environ.get("OUT_DIR", "outputs"))
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")

    def get(name):
        x, y = load(data / f"worldcover_{name}.parquet")
        zs = [np.load(data / "aef" / f"feat_{key}_{name}.npz") for key in args.sets]
        feat = torch.cat([torch.from_numpy(z["feat"]).to(dev) for z in zs], dim=1)
        valid = torch.from_numpy(np.all([z["valid"] for z in zs], axis=0)).to(dev)
        return feat, valid, x.to(dev), y.to(dev)

    f, v, x, y = get("train")
    tf, tv, tx, ty = get("test")
    perm = torch.randperm(len(y), generator=torch.Generator().manual_seed(args.split_seed)).to(dev)
    n_val = int(len(y) * args.val_frac)
    va, tr = perm[:n_val], perm[n_val:]
    e = te = None
    if args.prior:
        e, te = (torch.from_numpy(q).to(dev) for q in prior_features(args.prior, perm.cpu().numpy(), n_val, args.prior_folds))
    ex = lambda i: None if e is None else e[i]
    print(f"train {len(tr):,} val {len(va):,}; data coverage train {v.float().mean():.4f} test {tv.float().mean():.4f}", flush=True)

    model = Teacher(args.pools, not args.no_coords, not args.no_emb, args.width, args.depth, seed=args.seed, dropout=args.dropout,
                    n_extra=11 if args.prior else 0).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    warm = 500
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(s / args.steps * math.pi)))
    best, log, t0 = 0.0, [], time.time()
    for step in range(1, args.steps + 1):
        i = tr[torch.randint(0, len(tr), (args.batch,), device=dev)]
        loss = F.cross_entropy(model(f[i], v[i], x[i], ex(i)), y[i], label_smoothing=args.label_smoothing)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % args.eval_every == 0 or step == args.steps:
            model.eval()
            acc_val = float((predict(model, f[va], v[va], x[va], ex(va)) == y[va]).float().mean())
            acc_test = float((predict(model, tf, tv, tx, te) == ty).float().mean())
            model.train()
            log.append({"step": step, "loss": round(loss.item(), 4), "acc_val": round(acc_val, 4),
                        "acc_test": round(acc_test, 4), "sec": round(time.time() - t0, 1)})
            print(log[-1], flush=True)
            if acc_val > best:
                best = acc_val
                torch.save({"state": model.state_dict(), "args": vars(args)}, out / "teacher.pt")

    model.load_state_dict(torch.load(out / "teacher.pt")["state"])
    model.eval()
    pp = probs(model, f[va], v[va], x[va], ex(va))
    np.save(out / "val_probs.npy", pp.half().cpu().numpy())  # for ensembles: same seed-0 split in every run
    np.save(out / "test_probs.npy", probs(model, tf, tv, tx, te).half().cpu().numpy())
    pv = pp.argmax(1)
    ok = pv == y[va]
    vv = v[va]
    per_class = {int(c): [int((y[va] == c).sum()), round(float(ok[y[va] == c].float().mean()), 4)] for c in y[va].unique()}
    metrics = {
        "run_id": os.environ.get("RUN_ID"), "args": vars(args),
        "acc_val_5km_heldout": float(ok.float().mean()), "val_points": int(n_val),
        "acc_val_with_data": float(ok[vv].float().mean()), "acc_val_no_data": float(ok[~vv].float().mean()) if (~vv).any() else None,
        "coverage_train": float(v.float().mean()), "coverage_test": float(tv.float().mean()),
        "acc_test_2655": float((predict(model, tf, tv, tx, te) == ty).float().mean()),
        "per_class_val_count_acc": per_class, "train_seconds": round(time.time() - t0, 1), "log": log,
    }
    print(json.dumps({k: v_ for k, v_ in metrics.items() if k != "log"}, indent=2))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
