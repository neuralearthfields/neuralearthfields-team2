"""Feature-bottleneck student (Ananda's lane, idea X3; the stronger form of "option A").

The class has to come THROUGH the predicted AlphaEarth features:
    (lon, lat) -> hash grid -> ResMLP -> e = predicted AlphaEarth features (128) -> g(e, coarse coordinates) -> 11 logits
Training signals:
  * e must match the AlphaEarth features at ~99 M random points between the 5 km points (interp.rand_feat:
    features only, no label, no teacher output) and at the 5 km training points;
  * g(e) must match 90 % teacher probabilities + 10 % true labels, at the 5 km training points only;
  * g is first pre-trained on the TRUE features at the 5 km training points (a small 128-dim teacher), then
    fine-tuned on e at a low learning rate.
  * --detach-class: the class loss trains g only; the location network learns from the feature losses alone, so it
    cannot memorise labels at the 5 km points (the two parts train side by side, as two stages would).
So the location network learns WHERE each kind of landscape is (from the dense features) and g turns any landscape
into a class, also between the labelled points. val5 (the teacher's held-out 10 %) is never trained on: no label,
no teacher target, no feature target at those points (random points may fall near them, as near any test point).
Inference: the ONNX takes (lon, lat) only: hash tables and two small MLPs, no satellite data, no lookup.

Run: python -m interp.bottleneck --teacher <sat_teacher out> --rand-tag f1 [--finest-km 1.25 --log2t 23]
Outputs in $OUT_DIR: best.pt, model.onnx, submission.zip, metrics.json.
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
from torch import nn

from interp.b1_hash import K, HashGrid3D, ResMLP, jitter, lonlat_to_unit, scores
from interp.distill import teacher_probs
from overfit.baseline import load
from overfit.train import strip


class CoarseFourier(nn.Module):
    """Unit vector + random Fourier features at large scales (regional prior only; detail must come through e)."""

    def __init__(self, n_freq=48, scales=(1.0, 4.0, 16.0), seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        s = torch.tensor(scales).repeat_interleave(n_freq // len(scales))
        self.register_buffer("B", torch.randn(len(s), 3, generator=g) * s[:, None])
        self.out_dim = 3 + 2 * len(s)

    def forward(self, u):
        z = u @ self.B.T
        return torch.cat((u, z.sin(), z.cos()), 1)


class G(nn.Module):
    """Classifier from (AlphaEarth features, coarse coordinates) to 11 logits."""

    def __init__(self, d_feat, d_coord, width, depth):
        super().__init__()
        layers, d = [], d_feat + d_coord
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.ReLU()]
            d = width
        self.net = nn.Sequential(*layers, nn.Linear(d, K))

    def forward(self, e, c):
        return self.net(torch.cat((e, c), 1))


class Bottleneck(nn.Module):
    def __init__(self, a):
        super().__init__()
        self.enc = HashGrid3D(a.levels, a.log2t, a.feats, a.coarsest_km, a.finest_km)
        self.trunk = ResMLP(self.enc.out_dim, a.width, a.depth, a.feat_dims)
        self.coord = CoarseFourier(a.n_freq, seed=a.seed)
        self.g = G(a.feat_dims, self.coord.out_dim, a.g_width, a.g_depth)

    def feats(self, coords):
        return self.trunk(self.enc(lonlat_to_unit(coords)))

    def both(self, coords):
        u = lonlat_to_unit(coords)
        e = self.trunk(self.enc(u))
        return e, self.g(e, self.coord(u))

    def forward(self, coords):  # what is exported
        return self.both(coords)[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True, help="sat_teacher out dir: soft targets at the 5 km points and the val5 split")
    ap.add_argument("--rand-tag", nargs="+", required=True, help="interp.rand_feat sets (features at random points)")
    ap.add_argument("--feat-set", default="L5")
    ap.add_argument("--feat-dims", type=int, default=128, help="first dims of the 192 features (128 = own pixel + 3 x 3 mean)")
    ap.add_argument("--alpha", type=float, default=0.9, help="teacher share of the class target (rest: true label)")
    ap.add_argument("--beta", type=float, default=1.0, help="feature loss at the 5 km training points")
    ap.add_argument("--delta", type=float, default=1.0, help="feature loss at the random points")
    ap.add_argument("--levels", type=int, default=16)
    ap.add_argument("--log2t", type=int, default=23, help="2^23 x 4 features x 16 levels = 1.24 GB ONNX; 2^24 x 4 would pass the 2 GB single-file ONNX limit")
    ap.add_argument("--feats", type=int, default=4)
    ap.add_argument("--coarsest-km", type=float, default=2000.0)
    ap.add_argument("--finest-km", type=float, default=1.25)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--n-freq", type=int, default=48)
    ap.add_argument("--g-width", type=int, default=256)
    ap.add_argument("--g-depth", type=int, default=2)
    ap.add_argument("--g-steps", type=int, default=3000, help="pre-training of g on the true features")
    ap.add_argument("--g-lr", type=float, default=1e-4, help="learning rate of g in the main phase (0 = frozen)")
    ap.add_argument("--detach-class", action="store_true", help="no class gradient into the location network (features only)")
    ap.add_argument("--jitter-km", type=float, default=0.0, help="jitter of the 5 km class points (0: the feature loss there uses the same points)")
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=32768, help="5 km points per step")
    ap.add_argument("--rand-batch", type=int, default=65536, help="random feature points per step")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--lr-table", type=float, default=1e-2)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-rand", type=int, default=0, help="use at most this many random points (0 = all)")
    a = ap.parse_args()
    assert not (a.detach_class and a.g_lr <= 0), "--detach-class needs --g-lr > 0 (otherwise the class loss trains nothing)"
    data = Path(os.environ.get("DATA_DIR", "data"))
    out = Path(os.environ.get("OUT_DIR", "outputs"))
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed)
    torch.set_float32_matmul_precision("high")
    t0 = time.time()

    # 5 km points, teacher targets and the teacher's held-out split.
    x, y = (t.to(dev) for t in load(data / "worldcover_train.parquet"))
    tx, ty = (t.to(dev) for t in load(data / "worldcover_test.parquet"))
    pt, _, ta = teacher_probs(a.teacher, data, dev)
    pt = pt.to(dev).float()
    perm = torch.randperm(len(y), generator=torch.Generator().manual_seed(ta.get("split_seed", ta.get("seed", 0)))).to(dev)
    n_val = int(len(y) * ta["val_frac"])
    va, tr = perm[:n_val], perm[n_val:]
    target = a.alpha * pt + (1 - a.alpha) * F.one_hot(y, K).float()
    z = np.load(data / "aef" / f"feat_{a.feat_set}_train.npz")
    f5 = (torch.from_numpy(z["feat"][:, :a.feat_dims]).to(dev) * 8).half()
    v5 = torch.from_numpy(z["valid"]).to(dev)
    tr_f = tr[v5[tr]]  # training points with features (for the feature loss and g's pre-training)

    # Features at random points, part by part straight to the GPU.
    rx, rf = [], []
    for tag in a.rand_tag:
        for f in sorted((data / "aef").glob(f"randfeat_{tag}_part*.npz")):
            q = np.load(f)
            rx.append(torch.from_numpy(np.column_stack((q["lon"], q["lat"]))).to(dev))
            rf.append((torch.from_numpy(q["feat"][:, :a.feat_dims]).to(dev) * 8).half())
    assert rx, f"no randfeat files for {a.rand_tag}"
    RX, RF = torch.cat(rx), torch.cat(rf)
    del rx, rf
    if a.max_rand and len(RX) > a.max_rand:
        RX, RF = RX[:a.max_rand], RF[:a.max_rand]
    # A fixed slice of the random points held out for the feature fit (never trained on).
    n_rh = min(200_000, len(RX) // 100)
    RXh, RFh, RX, RF = RX[:n_rh], RF[:n_rh], RX[n_rh:], RF[n_rh:]
    print(f"5 km points {len(y):,} (val5 {n_val:,}, train with features {len(tr_f):,}); random feature points {len(RX):,} "
          f"(+{n_rh:,} held out); load {time.time() - t0:.0f} s", flush=True)

    model = Bottleneck(a).to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"{n_par:,} parameters ({4 * n_par / 1e6:.0f} MB as float32)", flush=True)

    @torch.inference_mode()
    def acc_true_feats(idx, chunk=2**17):  # g on the TRUE features: what the student could reach with perfect features
        model.eval()
        ok = sum(int((model.g(f5[i].float(), model.coord(lonlat_to_unit(x[i]))).argmax(1) == y[i]).sum()) for i in idx.split(chunk))
        model.train()
        return ok / len(idx)

    # Phase 0: g on the true features at the 5 km training points.
    opt_g = torch.optim.AdamW(model.g.parameters(), lr=1e-3, weight_decay=a.weight_decay)
    for step in range(1, a.g_steps + 1):
        i = tr_f[torch.randint(0, len(tr_f), (16384,), device=dev)]
        lo = model.g(f5[i].float(), model.coord(lonlat_to_unit(x[i])))
        loss = -(target[i] * lo.log_softmax(1)).sum(1).mean()
        opt_g.zero_grad(set_to_none=True)
        loss.backward()
        opt_g.step()
    g_true_val5 = acc_true_feats(va[v5[va]])
    print(f"g pre-trained ({a.g_steps} steps): val5 accuracy on the TRUE features {g_true_val5:.4f} (ceiling for the student)", flush=True)

    # Phase 1: everything together.
    groups = [{"params": model.enc.parameters(), "lr": a.lr_table, "weight_decay": 0.0},
              {"params": model.trunk.parameters(), "lr": a.lr, "weight_decay": a.weight_decay}]
    if a.g_lr > 0:
        groups.append({"params": model.g.parameters(), "lr": a.g_lr, "weight_decay": a.weight_decay})
    else:
        model.g.requires_grad_(False)
    opt = torch.optim.AdamW(groups)
    warm = 500
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * (0.05 + 0.95 * 0.5 * (1 + math.cos(s / a.steps * math.pi))))

    @torch.inference_mode()
    def pred(xx, chunk=2**18):
        model.eval()
        p = torch.cat([model(c).argmax(1) for c in xx.split(chunk)])
        model.train()
        return p

    @torch.inference_mode()
    def feat_r2(xx, ff, chunk=2**18):
        model.eval()
        e = torch.cat([model.feats(c) for c in xx.split(chunk)])
        model.train()
        ff = ff.float()
        return 1 - float(((e - ff) ** 2).sum() / ((ff - ff.mean(0)) ** 2).sum())

    best, since, log, t0 = -1.0, 0, [], time.time()
    for step in range(1, a.steps + 1):
        ir = torch.randint(0, len(RX), (a.rand_batch,), device=dev)
        loss_rand = F.mse_loss(model.feats(RX[ir]).float(), RF[ir].float())
        i = tr[torch.randint(0, len(tr), (a.batch,), device=dev)]
        xi = jitter(x[i], a.jitter_km)
        e, lo = model.both(xi)
        if a.detach_class:  # g learns to classify the network's own predicted features; no class gradient into the network
            lo = model.g(e.detach(), model.coord(lonlat_to_unit(xi)))
        loss_cls = -(target[i] * lo.float().log_softmax(1)).sum(1).mean()
        loss = loss_cls + a.delta * loss_rand
        if a.beta > 0:
            if a.jitter_km > 0:
                e = model.feats(x[i])
            fv = v5[i]
            loss_f5 = F.mse_loss(e[fv].float(), f5[i][fv].float())
            loss = loss + a.beta * loss_f5
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % a.eval_every == 0 or step == a.steps:
            pv, ptt = pred(x[va]), pred(tx)
            r = {"step": step, "loss_cls": round(loss_cls.item(), 4), "loss_rand": round(loss_rand.item(), 4),
                 "val5_OA": round(scores(y[va], pv)[0], 5), "test_OA": round(scores(ty, ptt)[0], 5),
                 "feat_r2_heldout_rand": round(feat_r2(RXh, RFh), 4), "sec": round(time.time() - t0)}
            log.append(r)
            print(r, flush=True)
            if r["val5_OA"] > best:
                best, since = r["val5_OA"], 0
                torch.save(model.state_dict(), out / "best.pt")
            else:
                since += 1
                if a.patience and since >= a.patience:
                    print(f"early stop at step {step}", flush=True)
                    break

    model.load_state_dict(torch.load(out / "best.pt"))
    model.eval()
    b = max(log, key=lambda r: r["val5_OA"])
    e5 = int((pred(x) != y).sum())
    cpu = copy.deepcopy(model).cpu().eval()
    torch.onnx.export(cpu, (torch.zeros(2, 2),), input_names=["coords"], output_names=["logits"],
                      dynamic_shapes=({0: torch.export.Dim("batch", min=1)},), dynamo=True).save(out / "model.onnx")
    (out / "model.onnx.data").unlink(missing_ok=True)
    strip(out / "model.onnx")
    with zipfile.ZipFile(out / "submission.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.write(out / "model.onnx", arcname="model.onnx")
    metrics = {"run_id": os.environ.get("RUN_ID"), "args": vars(a), "parameters": n_par, "g_true_feats_val5": g_true_val5,
               "best": b, "val5_OA": b["val5_OA"], "acc_test_2655": b["test_OA"], "errors_5km_all": e5,
               "zip_mb": (out / "submission.zip").stat().st_size / 1e6, "stopped_at": log[-1]["step"],
               "train_seconds": round(time.time() - t0, 1), "log": log}
    print(json.dumps({k: v for k, v in metrics.items() if k != "log"}, indent=2))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
