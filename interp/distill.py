"""Teacher-guided coordinate network trained only at the 5 km points (Ananda's lane, idea X2 without the 1 km grid).

The student is our best label-only model (interp.b1_hash: 3D hash grid + ResMLP, Gaussian coordinate jitter).
It sees only the 5,504,940 coarse points and gets two kinds of guidance from the AlphaEarth teacher there:
  1. soft targets: the teacher's class probabilities at each 5 km point (--alpha), next to the true labels;
  3. feature targets: an extra output predicts the AlphaEarth features at the point (--beta, MSE);
  3b. contrastive alignment (--gamma): another output, projected with a training-only head, must match the
     AlphaEarth embedding of its own point against the other points in the batch (symmetric InfoNCE, as SatCLIP).
  3c. feature targets between the 5 km points (--rand-tag, --delta): the same feature output must also match the
     AlphaEarth features at random points from interp.rand_feat (features only: no label, no teacher output there).
  Training only: the exported ONNX keeps the 11 class logits and still takes nothing but (lon, lat).
No point of the 1 km grid is used. Selection on val5 (the teacher's held-out 10 %). By default the student never
sees the val5 points at all (no true label, no teacher target), so val5 measures interpolation to unseen places.
With --teacher-on-val (the first runs, up to 1208-0337) the student trained on the teacher's targets at the val5
points: val5 then partly measures how well it copies the teacher there, and rises as jitter shrinks (not honest).
The 2,655 test points are off the 5 km grid, so they measure interpolation either way.

Run: python -m interp.distill --teacher <sat_teacher or interp.ctx out dir> [--alpha 0.7 --beta 0.1 --jitter-km 6]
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
from overfit.baseline import load
from overfit.train import strip

N_FEAT = 192  # sat_sample features: own pixel, 3 x 3 and 9 x 9 means, 64 each


class Student(nn.Module):
    def __init__(self, a):
        super().__init__()
        self.enc = HashGrid3D(a.levels, a.log2t, a.feats, a.coarsest_km, a.finest_km)
        nf = getattr(a, "feat_dims", N_FEAT) if a.beta > 0 or getattr(a, "delta", 0) > 0 else 0
        self.net = ResMLP(self.enc.out_dim, a.width, a.depth, K + nf + (a.con_dim if getattr(a, "gamma", 0) > 0 else 0))

    def forward(self, coords):
        return self.net(self.enc(lonlat_to_unit(coords)))


class Logits(nn.Module):
    """What is exported: the class logits only."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, coords):
        return self.m(coords)[:, :K]


@torch.inference_mode()
def teacher_probs(path, data, dev, key="L5", chunk=2**15):
    """Teacher class probabilities at all 5 km and test points. Works for interp_andrea.sat_teacher (teacher.pt with
    'pools') and interp.ctx (teacher.pt with 'patch') run dirs."""
    ck = torch.load(Path(path).expanduser() / "teacher.pt", map_location="cpu")
    out = []
    if "patch" in ck["args"]:
        from interp import ctx

        model, a = ctx.from_checkpoint(path, dev)
        k = f"{a.get('set') or 'L%d' % a['level']}_P{a['patch']}"
        for name in ("train", "test"):
            x, _ = load(data / f"worldcover_{name}.parquet")
            q = torch.from_numpy(np.load(data / "aef" / f"patch_{k}_{name}.npy", mmap_mode="r")[:])
            m = np.load(data / "aef" / f"patch_{k}_{name}_meta.npz")
            out.append(ctx.probs(model, q, torch.from_numpy(m["off"]), x).half().cpu())
            del q
    else:
        from interp_andrea import sat_teacher

        model, a = sat_teacher.from_checkpoint(path, dev)
        sets = a.get("sets") or [f"L{a['level']}"]
        for name in ("train", "test"):
            x, _ = load(data / f"worldcover_{name}.parquet")
            zs = [np.load(data / "aef" / f"feat_{s}_{name}.npz") for s in sets]
            f = torch.cat([torch.from_numpy(z["feat"]) for z in zs], 1)
            v = torch.from_numpy(np.all([z["valid"] for z in zs], axis=0))
            extra = None
            assert not a.get("prior"), "prior teachers are not supported here"
            out.append(torch.cat([sat_teacher.probs(model, f[i:i + chunk].to(dev), v[i:i + chunk].to(dev), x[i:i + chunk].to(dev), extra)
                                  for i in range(0, len(x), chunk)]).half().cpu())
    return out[0], out[1], ck["args"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True, help="sat_teacher or interp.ctx run out dir")
    ap.add_argument("--alpha", type=float, default=0.7, help="weight of the teacher's soft targets (1 - alpha: true labels)")
    ap.add_argument("--temp", type=float, default=1.0, help="softmax temperature applied to the teacher's probabilities")
    ap.add_argument("--beta", type=float, default=0.1, help="weight of the feature-prediction loss (0 = off)")
    ap.add_argument("--gamma", type=float, default=0.0, help="weight of the contrastive loss (0 = off)")
    ap.add_argument("--con-dim", type=int, default=128)
    ap.add_argument("--con-batch", type=int, default=8192, help="points per contrastive batch (the negatives)")
    ap.add_argument("--tau", type=float, default=0.07)
    ap.add_argument("--feat-set", default="L5", help="sat_sample features used as feature / contrastive targets")
    ap.add_argument("--feat-dims", type=int, default=N_FEAT, help="feature targets = the first dims of the features (128: own pixel + 3 x 3)")
    ap.add_argument("--rand-tag", nargs="*", default=[], help="interp.rand_feat sets: feature targets at random points between the 5 km points")
    ap.add_argument("--delta", type=float, default=0.0, help="weight of the feature loss at the random points")
    ap.add_argument("--rand-batch", type=int, default=65536)
    ap.add_argument("--levels", type=int, default=12)
    ap.add_argument("--log2t", type=int, default=20)
    ap.add_argument("--feats", type=int, default=4)
    ap.add_argument("--coarsest-km", type=float, default=2000.0)
    ap.add_argument("--finest-km", type=float, default=10.0)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--jitter-km", type=float, default=6.0)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=65536)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--lr-table", type=float, default=1e-2)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--teacher-on-val", action="store_true",
                    help="also train on the teacher's targets at the val5 points (old behaviour; val5 is then not honest)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    data = Path(os.environ.get("DATA_DIR", "data"))
    out = Path(os.environ.get("OUT_DIR", "outputs"))
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed)
    torch.set_float32_matmul_precision("high")
    t0 = time.time()

    x, y = (t.to(dev) for t in load(data / "worldcover_train.parquet"))
    tx, ty = (t.to(dev) for t in load(data / "worldcover_test.parquet"))
    pt, pt_test, ta = teacher_probs(a.teacher, data, dev)
    pt = pt.to(dev).float()
    if a.temp != 1.0:
        pt = (pt.clamp(min=1e-6).log() / a.temp).softmax(1)
    # Same held-out 10 % as the teacher: its true labels are never trained on, here or in the teacher.
    perm = torch.randperm(len(y), generator=torch.Generator().manual_seed(ta.get("split_seed", ta.get("seed", 0)))).to(dev)
    n_val = int(len(y) * ta["val_frac"])
    va = perm[:n_val]
    is_tr = torch.ones(len(y), dtype=torch.bool, device=dev)
    is_tr[va] = False
    pool = torch.arange(len(y), device=dev) if a.teacher_on_val else torch.nonzero(is_tr)[:, 0]
    teacher_val = float((pt[va].argmax(1) == y[va]).float().mean())
    teacher_test = float((pt_test.to(dev).float().argmax(1) == ty).float().mean())
    feat = None
    if a.beta > 0 or a.gamma > 0:
        z = np.load(data / "aef" / f"feat_{a.feat_set}_train.npz")
        feat = (torch.from_numpy(z["feat"]).to(dev) * 8).half()
        fvalid = torch.from_numpy(z["valid"]).to(dev)
    RX = RF = None
    if a.delta > 0:  # features at random points, part by part straight to the GPU (little host memory)
        rx, rf = [], []
        for tag in a.rand_tag:
            for f in sorted((data / "aef").glob(f"randfeat_{tag}_part*.npz")):
                z = np.load(f)
                rx.append(torch.from_numpy(np.column_stack((z["lon"], z["lat"]))).to(dev))
                rf.append((torch.from_numpy(z["feat"][:, :a.feat_dims]).to(dev) * 8).half())
        assert rx, f"no randfeat files for {a.rand_tag}"
        RX, RF = torch.cat(rx), torch.cat(rf)
        del rx, rf
        print(f"random feature points {len(RX):,} ({RF.shape[1]} dims)", flush=True)
    print(f"points {len(y):,} (val {n_val:,}); teacher on val5 {teacher_val:.4f}, test {teacher_test:.4f}; load {time.time() - t0:.0f} s", flush=True)

    model = Student(a).to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    groups = [{"params": model.enc.parameters(), "lr": a.lr_table, "weight_decay": 0.0},
              {"params": model.net.parameters(), "lr": a.lr, "weight_decay": a.weight_decay}]
    fproj = None
    if a.gamma > 0:  # training-only projection of the AlphaEarth features; not part of the exported model
        fproj = nn.Sequential(nn.LayerNorm(N_FEAT), nn.Linear(N_FEAT, 256), nn.GELU(), nn.Linear(256, a.con_dim)).to(dev)
        groups.append({"params": fproj.parameters(), "lr": a.lr, "weight_decay": a.weight_decay})
    opt = torch.optim.AdamW(groups)
    fd = a.feat_dims if a.beta > 0 or a.delta > 0 else 0
    c0 = K + fd
    warm = 500
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * (0.05 + 0.95 * 0.5 * (1 + math.cos(s / a.steps * math.pi))))

    @torch.inference_mode()
    def pred(xx, chunk=2**18):
        model.eval()
        p = torch.cat([model(c)[:, :K].argmax(1) for c in xx.split(chunk)])
        model.train()
        return p

    best, since, log, t0 = -1.0, 0, [], time.time()
    for step in range(1, a.steps + 1):
        i = pool[torch.randint(0, len(pool), (a.batch,), device=dev)]
        o = model(jitter(x[i], a.jitter_km))
        logp = o[:, :K].float().log_softmax(1)
        loss_soft = -(pt[i] * logp).sum(1).mean()
        m = is_tr[i]
        loss_true = F.nll_loss(logp[m], y[i][m]) if m.any() else logp.sum() * 0
        loss = a.alpha * loss_soft + (1 - a.alpha) * loss_true
        if a.beta > 0:
            fv = fvalid[i]
            loss_feat = F.mse_loss(o[fv, K:K + fd].float(), feat[i][fv][:, :fd].float())
            loss = loss + a.beta * loss_feat
        if a.delta > 0:
            ir = torch.randint(0, len(RX), (a.rand_batch,), device=dev)
            loss_rand = F.mse_loss(model(RX[ir])[:, K:K + fd].float(), RF[ir].float())
            loss = loss + a.delta * loss_rand
        if a.gamma > 0:
            j = torch.nonzero(fvalid[i])[:a.con_batch, 0]
            s_ = F.normalize(o[j, c0:c0 + a.con_dim].float(), dim=1)
            f_ = F.normalize(fproj(feat[i[j]].float()), dim=1)
            lg = s_ @ f_.T / a.tau
            tgt = torch.arange(len(j), device=dev)
            loss_con = 0.5 * (F.cross_entropy(lg, tgt) + F.cross_entropy(lg.T, tgt))
            loss = loss + a.gamma * loss_con
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % a.eval_every == 0 or step == a.steps:
            pv, ptt = pred(x[va]), pred(tx)
            r = {"step": step, "loss": round(loss.item(), 4), "val5_OA": round(scores(y[va], pv)[0], 5),
                 "val5_agree_teacher": round(float((pv == pt[va].argmax(1)).float().mean()), 5),
                 "test_OA": round(scores(ty, ptt)[0], 5), "sec": round(time.time() - t0)}
            if a.beta > 0:
                r["loss_feat"] = round(loss_feat.item(), 4)
            if a.gamma > 0:
                r["loss_con"] = round(loss_con.item(), 4)
            if a.delta > 0:
                r["loss_rand"] = round(loss_rand.item(), 4)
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
    e = int((pred(x) != y).sum())
    cpu = Logits(copy.deepcopy(model).cpu().eval())
    torch.onnx.export(cpu, (torch.zeros(2, 2),), input_names=["coords"], output_names=["logits"],
                      dynamic_shapes=({0: torch.export.Dim("batch", min=1)},), dynamo=True).save(out / "model.onnx")
    (out / "model.onnx.data").unlink(missing_ok=True)
    strip(out / "model.onnx")
    with zipfile.ZipFile(out / "submission.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        z.write(out / "model.onnx", arcname="model.onnx")
    metrics = {"run_id": os.environ.get("RUN_ID"), "args": vars(a), "parameters": n_par, "teacher_val5": teacher_val,
               "teacher_test_2655": teacher_test, "best": b, "val5_OA": b["val5_OA"], "acc_test_2655": b["test_OA"],
               "errors_5km_all": e, "zip_mb": (out / "submission.zip").stat().st_size / 1e6,
               "stopped_at": log[-1]["step"], "train_seconds": round(time.time() - t0, 1), "log": log}
    print(json.dumps({k: v for k, v in metrics.items() if k != "log"}, indent=2))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
