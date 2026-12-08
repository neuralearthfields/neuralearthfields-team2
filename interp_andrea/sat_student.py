"""Student for idea X2: a coordinate network trained on the teacher's labels of random points.

Training set: the random points labelled by interp_andrea.sat_label, plus the true 5 km labels.
No point is placed on the hidden 1 km grid (organizers' request, 7 Dec). The teacher's held-out 10 % of
the 5 km points are never trained on, so the accuracy on them is an honest estimate of the 1 km score.

Run: python -m interp_andrea.sat_student --teacher <run out dir> --tag r5a --log2t 24 --finest 32768
Outputs in $OUT_DIR: model.pt, model.onnx, submission.zip, metrics.json.
"""

import argparse
import gc
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from overfit.baseline import load
from interp_andrea.export import Frozen, export, kmeans16, load_packed
from interp_andrea.models import build_region, build_sparse
from overfit.models import build
from interp_andrea.smooth import shift


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True, help="teacher run out dir (for its seed and held-out share)")
    ap.add_argument("--tag", required=True, nargs="+", help="label set(s) from interp_andrea.sat_label --tag (files rand_<tag>_part*.npz)")
    ap.add_argument("--soft", action="store_true", help="train on the teacher's top-2 probabilities, not only its best class")
    ap.add_argument("--thin", type=int, default=1, help="use every k-th labelled point (density test)")
    ap.add_argument("--keep", type=float, default=1.0, help="use this share of each label file (they are in random order): "
                    "to fit several sets and a big model on one GPU")
    ap.add_argument("--gpu-points", type=float, default=0, help="at most this many labelled points on the GPU at a time; "
                    "the rest waits in RAM and the GPU set moves on every --refresh steps (0 = all on the GPU)")
    ap.add_argument("--refresh", type=int, default=2000)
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
    ap.add_argument("--focal", type=float, default=0.0, help="focal loss exponent: points the model already gets right weigh "
                    "less, so the hashed tables serve the mixed areas (hard labels only)")
    ap.add_argument("--base-zip", help="submission.zip of a finished int8 student: its logits are added, fixed, to this "
                    "model's, so this model learns only what the first one gets wrong. Pack the pair with interp_andrea.ensemble")
    ap.add_argument("--base-finest", type=int, default=65536, help="--finest of the --base-zip student")
    ap.add_argument("--base-weight", type=float, default=1.0, help="factor on the --base-zip student's logits")
    ap.add_argument("--box", type=float, nargs=2, metavar=("LON0", "LON1"), help="regional model: train and score only "
                    "longitudes LON0 <= lon < LON1. interp_andrea.ensemble --boxes packs the regional models into one ONNX")
    ap.add_argument("--box-pad", type=float, default=0.05, help="degrees of longitude trained beyond each side of --box")
    ap.add_argument("--snap-at", type=float, default=0, help="with --bits4: at this share of the training, set the hashed "
                    "tables to their 16 stored values per column and freeze them; the other levels and the MLP train on, so "
                    "they fit the values the file will hold (0 = round only at the export)")
    ap.add_argument("--minutes", type=float, default=0, help="train for this many minutes instead of --steps (the rate "
                    "follows the share of the time used): the run ends on time whatever a step costs")
    ap.add_argument("--init", help="run out dir of a student with the same grid options: start from its model.pt "
                    "(a second round, for example on more label sets at a lower rate)")
    ap.add_argument("--init-zip", help="submission.zip of a student with the same grid options: start from the values "
                    "it stores (for a run that kept no model.pt)")
    ap.add_argument("--dense-max", type=float, default=0, help="with --box: a level is hashed when its slice has more "
                    "corners than this (default 2^log2t)")
    ap.add_argument("--bits4", action="store_true", help="store the hashed tables as 4-bit codes (with --int8, two "
                    "features): half the bytes per entry")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--no-export", action="store_true")
    ap.add_argument("--half", action="store_true", help="store the grid tables as float16 in the ONNX (half the file)")
    ap.add_argument("--int8", action="store_true", help="store the grid tables as int8 in the ONNX (a quarter of the file)")
    ap.add_argument("--sparse", action="store_true", help="sparse table gradients and SparseAdam: for very large tables")
    ap.add_argument("--lean", action="store_true", help="write no model.pt and keep only submission.zip of the export "
                    "(big models: the home quota on MARVIN is 100 GB)")
    ap.add_argument("--zip-level", type=int, default=1)
    return ap.parse_args()


@torch.inference_mode()
def accuracy(model, x, y, chunk=2**18):
    return sum(int((model(a).argmax(1) == b).sum()) for a, b in zip(x.split(chunk), y.split(chunk))) / max(len(y), 1)


def main():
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
    if args.box:  # regional model: keep its longitude slice (training points with a small margin on both sides)
        lo, hi = args.box
        va = va[(x5[va, 0] >= lo) & (x5[va, 0] < hi)]
        tr = tr[(x5[tr, 0] >= lo - args.box_pad) & (x5[tr, 0] < hi + args.box_pad)]
        keep5 = ((x5[:, 0] >= lo) & (x5[:, 0] < hi)).to(dev)
        tx, ty = tx[(tx[:, 0] >= lo) & (tx[:, 0] < hi)], ty[(tx[:, 0] >= lo) & (tx[:, 0] < hi)]
    if args.use_val_labels:
        tr = perm

    # Teacher labels on random points (interp_andrea.sat_label). Every 1024th point is never trained on.
    parts = sorted(q for tag in args.tag for q in (data / "aef").glob(f"rand_{tag}_part*.npz"))
    assert parts, f"no label files for {args.tag}"
    step_ = max(1, args.thin)
    cpu = []  # per label file: coordinates, best class and (for --soft) second class with both probabilities
    for q in parts:
        z = np.load(q)
        ok = np.arange(0, len(z["label"]), step_) if args.min_conf <= 0 else np.nonzero(z["conf"] >= args.min_conf * 255)[0][::step_]
        ok = ok[:int(len(ok) * args.keep)]
        if args.box:
            lon_ = z["lon"]
            ok = ok[(lon_[ok] >= args.box[0] - args.box_pad) & (lon_[ok] < args.box[1] + args.box_pad)]
        if args.soft and "top" in z.files:
            t_ = z["top"][ok][:, 1:]  # second class, p1, p2
        elif args.soft:  # older label sets hold only the best class and its probability
            c = z["conf"][ok]
            t_ = np.column_stack((z["label"][ok], c, np.zeros_like(c)))
        cpu.append((torch.from_numpy(np.column_stack((z["lon"][ok], z["lat"][ok]))), torch.from_numpy(z["label"][ok]),
                    torch.from_numpy(t_) if args.soft else None))
    n_all = sum(len(c[1]) for c in cpu)
    share = min(1.0, args.gpu_points / n_all) if args.gpu_points > 0 else 1.0
    if share < 1:  # whole blocks of 1024, so "every 1024th point is never trained on" survives each refresh
        cpu = [tuple(None if a is None else a[:len(c[1]) // 1024 * 1024] for a in c) for c in cpu]
    win = [len(c[1]) if share == 1 else int(len(c[1]) * share) // 1024 * 1024 for c in cpu]
    n_g = sum(win)
    xg, yg = torch.empty((n_g, 2), device=dev), torch.empty(n_g, dtype=torch.uint8, device=dev)  # labels stay uint8
    tg = torch.empty((n_g, 3), dtype=torch.uint8, device=dev) if args.soft else None

    def fill(k):
        """Put window k of every label file on the GPU (file by file: never two full copies in memory)."""
        at = 0
        for c, w in zip(cpu, win):
            n = len(c[1])
            o = (k * w) % n if n > w else 0
            first = min(w, n - o)
            for src, dst in zip(c, (xg, yg, tg)):
                if src is not None:
                    dst[at:at + first] = src[o:o + first].to(dev)
                    if first < w:
                        dst[at + first:at + w] = src[:w - first].to(dev)
            at += w

    fill(0)
    if share == 1:
        cpu = None
    hold = torch.arange(0, len(yg), 1024, device=dev)
    xt, yt = x5[tr].to(dev), y5[tr].to(dev)
    xv, yv = x5[va].to(dev), y5[va].to(dev)
    print(f"random points {n_all:,} from {len(parts)} parts, {len(yg):,} on the GPU at a time; true 5 km labels {len(yt):,}; "
          f"held-out {len(yv):,}; load {time.time() - t0:.0f} s", flush=True)

    assert not args.box or args.sparse, "--box needs --sparse"
    model = (build_region(args) if args.box else build_sparse(args) if args.sparse else build(args)).to(dev)
    print("levels (resolution, entries, hashed): " + ", ".join(
        f"{r}:{n:,}{'' if d else 'h'}" for r, n, d in zip(model.encoder.res, model.encoder.size, model.encoder.dense)), flush=True)
    params = sum(p.numel() for p in model.parameters())
    print(f"{params:,} stored values", flush=True)
    if args.init:
        model.load_state_dict(torch.load(Path(args.init).expanduser() / "model.pt", map_location=dev))
        print(f"start from {args.init}: held-out {accuracy(model, xv, yv):.4f}", flush=True)
    if args.init_zip:
        load_packed(model, Path(args.init_zip).expanduser())
        print(f"start from {args.init_zip}: held-out {accuracy(model, xv, yv):.4f}", flush=True)
    base, full = None, model  # full: what is scored, this model alone or first stage + this model
    if args.base_zip:
        base = Frozen(Path(args.base_zip).expanduser(), args.base_finest).to(dev).eval()
        print(f"first stage {args.base_zip}: held-out {accuracy(base, xv, yv):.4f}", flush=True)

        def full(a):
            return model(a) + args.base_weight * base(a)
    kw = {"betas": (0.9, 0.99), "eps": 1e-15}
    if args.sparse:  # the tables get sparse gradients: only the rows a batch reads are updated
        opts = [torch.optim.SparseAdam(list(model.encoder.parameters()), lr=args.lr_enc, **kw),
                torch.optim.Adam(model.head.parameters(), lr=args.lr, **kw)]
    else:
        opts = [torch.optim.Adam([{"params": model.encoder.parameters(), "lr": args.lr_enc},
                                  {"params": model.head.parameters(), "lr": args.lr}], **kw)]
    warm = min(500, args.steps // 10)
    scheds = [torch.optim.lr_scheduler.LambdaLR(
        o, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(s / args.steps * math.pi))) for o in opts]
    budget = args.minutes * 60
    base_lr = [[g["initial_lr"] for g in o.param_groups] for o in opts]
    fwd = torch.compile(model) if args.compile else model
    k = int(args.batch * args.true_frac)
    sub = torch.randint(0, len(yg), (2_000_000,), device=dev)
    sub = sub + (sub % 1024 == 0).long() * (sub + 1 < len(yg)).long()
    snapped = False
    log, t0 = [], time.time()
    for step in range(1, args.steps + 1):
        if cpu is not None and step % args.refresh == 0:
            fill(step // args.refresh)
        if args.snap_at > 0 and not snapped and (
                (time.time() - t0) / budget if budget else step / args.steps) >= args.snap_at:
            snapped = True
            with torch.no_grad():
                for t, d in zip(model.encoder.tables, model.encoder.dense):
                    if d:
                        continue
                    for c in range(t.shape[1]):
                        col = t.data[:, c]
                        book = kmeans16(col[torch.randint(len(col), (2_000_000,), device=dev)].cpu()).to(dev)
                        mid = (book[1:] + book[:-1]) / 2
                        for i0 in range(0, len(col), 2**25):
                            col[i0:i0 + 2**25] = book[torch.bucketize(col[i0:i0 + 2**25].contiguous(), mid)]
                    t.requires_grad_(False)
            print(f"step {step}: hashed tables set to 16 values per column and frozen", flush=True)
        if budget:  # the rate follows the time used, not the step count
            f = min(1, step / warm) * 0.5 * (1 + math.cos(min(1.0, (time.time() - t0) / budget) * math.pi))
            for o, bl in zip(opts, base_lr):
                for g, b in zip(o.param_groups, bl):
                    g["lr"] = b * f
        ig = torch.randint(0, len(yg), (args.batch - k,), device=dev)
        ig = ig + (ig % 1024 == 0).long() * (ig + 1 < len(yg)).long()  # skip the never-trained points
        it = torch.randint(0, len(yt), (k,), device=dev)
        xb = torch.cat((xg[ig], xt[it]))
        if args.jitter_km > 0:
            n = torch.randn(len(xb), 2, device=dev) * args.jitter_km
            xb = shift(xb, n[:, 0], n[:, 1])
        lg = fwd(xb)
        if base is not None:  # the first stage's logits are a fixed offset: no gradient reaches it
            lg = lg + args.base_weight * base(xb)
        if args.soft:
            c1, t3 = yg[ig].long(), tg[ig]
            p1, p2 = t3[:, 1].float() / 255, t3[:, 2].float() / 255
            tgt = torch.zeros(args.batch, 11, device=dev)
            tgt[:len(ig)] = ((1 - p1 - p2).clamp(min=0) / 9)[:, None]
            tgt[:len(ig)].scatter_(1, t3[:, :1].long(), p2[:, None])
            tgt[:len(ig)].scatter_(1, c1[:, None], p1[:, None])
            tgt[:len(ig)] /= tgt[:len(ig)].sum(1, keepdim=True)
            tgt[len(ig):].scatter_(1, yt[it][:, None], 1.0)
            loss = -(tgt * lg.log_softmax(1)).sum(1).mean()
        elif args.focal > 0:
            ce = F.cross_entropy(lg, torch.cat((yg[ig].long(), yt[it])), reduction="none")
            loss = ((1 - torch.exp(-ce.detach())) ** args.focal * ce).mean()
        else:
            loss = F.cross_entropy(lg, torch.cat((yg[ig].long(), yt[it])))
        for o in opts:
            o.zero_grad(set_to_none=True)
        loss.backward()
        for o in opts:
            o.step()
        if not budget:
            for sc in scheds:
                sc.step()
        last = step == args.steps or (budget and time.time() - t0 >= budget)
        if step % args.eval_every == 0 or last:
            model.eval()
            log.append({"step": step, "loss": round(loss.item(), 4),
                        "acc_heldout_5km": round(accuracy(full, xv, yv), 4),
                        "acc_test_2655": round(accuracy(full, tx, ty), 4),
                        "fidelity_seen": round(accuracy(full, xg[sub], yg[sub]), 4),
                        "fidelity_unseen": round(accuracy(full, xg[hold], yg[hold]), 4),
                        "acc_true_5km_train": round(accuracy(full, xt[:500_000], yt[:500_000]), 4),
                        "sec": round(time.time() - t0, 1)})
            model.train()
            print(log[-1], flush=True)
        if last:
            break
    if not args.lean:
        torch.save(model.state_dict(), out / "model.pt")
    model.eval()
    x5, y5 = x5.to(dev), y5.to(dev)
    if args.box:
        x5, y5 = x5[keep5], y5[keep5]
    acc5 = accuracy(full, x5, y5)
    metrics = {
        "run_id": os.environ.get("RUN_ID"), "args": vars(args), "stored_values": params, "random_points": n_all,
        "scored": "first stage + this model (the export below is this model alone)" if base is not None else "this model",
        "acc_heldout_5km": accuracy(full, xv, yv), "heldout_points": len(yv), "heldout_is_honest": not args.use_val_labels,
        "acc_test_2655": accuracy(full, tx, ty), "fidelity_seen": accuracy(full, xg[sub], yg[sub]),
        "fidelity_unseen": accuracy(full, xg[hold], yg[hold]),
        "acc_5km": acc5, "errors_5km": round((1 - acc5) * len(y5)), "train_seconds": round(time.time() - t0, 1), "log": log,
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    if not args.no_export:
        # Free the label arrays first (9 bytes per point, in RAM and on the GPU): the export copies the tables on
        # the CPU, and a run that kept 80 GB of labels was killed here at its memory limit (1208-0050-af-sat-stu-all8).
        cpu = xg = yg = tg = None
        gc.collect()
        torch.cuda.empty_cache()
        metrics.update(export(model, out, args.half, args.zip_level, xv, int8=args.int8, labels=yv, bits4=args.bits4))
        if args.lean:
            (out / "model.onnx").unlink()  # submission.zip holds it
        (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({k_: v for k_, v in metrics.items() if k_ != "log"}, indent=2))


if __name__ == "__main__":
    main()
