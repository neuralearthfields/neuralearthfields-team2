"""Spatial-context teacher for idea X2 (Ananda's lane): a small CNN over a P x P patch of AlphaEarth embeddings.

Andrea's teacher (interp_andrea.sat_teacher) sees the embedding of the point's own pixel and two box means
(3 x 3, 9 x 9). This one sees the whole patch, so it can use layout (a field next to a river, a road through
forest), where the point sits inside its pixel, and still gets the same pixel features and coordinates.
Same 90 / 10 split as sat_teacher (--split-seed 0), so held-out numbers compare directly with Andrea's.

Steps (data from interp_andrea.sat_fetch in $DATA_DIR/aef/<year>_L<level>/):
  python -m interp.ctx sample --level 5 --patch 9          # -> $DATA_DIR/aef/patch_L5_P9_{train,test}.npy (+ _meta.npz)
  python -m interp.ctx train  --level 5 --patch 9          # -> $OUT_DIR/teacher.pt, val_probs.npy, test_probs.npy, metrics.json
  python -m interp.ctx label  ...                          # DISABLED: it labels HEALPix grid centres; the organizers ruled
                                                           # out labels at the hidden 1 km coordinates (7 Dec 22:08, docs/challenge.md)
Students: interp.distill (5 km points only).
"""

import argparse
import json
import math
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from interp_andrea import sat_sample
from overfit.baseline import load
from overfit.models import unit_xyz

_META = _ROOT = _P = None


# ---------------------------------------------------------------- patches at points (CPU, multiprocessing)

def _init(root, P):
    global _META, _ROOT, _P
    torch.set_num_threads(1)
    _ROOT, _META, _P = root, sat_sample.load_meta(root), P


def _patch_at(a, row, col, P):
    """a int8 [64, h, w] (row 0 = south) -> int8 [n, 64, P, P] centred on (row, col); outside the file = -128."""
    h, w = a.shape[1:]
    d = np.arange(P) - P // 2
    rr, cc = np.broadcast_arrays(row[:, None, None] + d[None, :, None], col[:, None, None] + d[None, None, :])
    inside = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
    q = a[:, rr.clip(0, h - 1), cc.clip(0, w - 1)]  # [64, n, P, P]
    q = np.where(inside[None], q, np.int8(-128))
    return np.ascontiguousarray(q.transpose(1, 0, 2, 3))


def _zone(job):
    """job = (zone, lon, lat, part, parts). Returns (local idx, patches int8 [m, 64, P, P], offsets float16 [m, 2])
    for the points whose own pixel has data in this zone's files part::parts."""
    from rasterio.warp import transform

    zone, lon, lat, part, parts = job
    P, n = _P, len(lon)
    files = _META.get(zone, [])[part::parts]
    empty = (np.zeros(0, np.int64), np.zeros((0, 64, P, P), np.int8), np.zeros((0, 2), np.float16))
    if not files or n == 0:
        return empty
    e, nn_ = transform("EPSG:4326", files[0]["crs"], lon.tolist(), lat.tolist())
    e, nn_ = np.asarray(e), np.asarray(nn_)
    done = np.zeros(n, bool)
    ids, pats, offs = [], [], []
    for m in files:
        px, h, w = m["px"], m["h"], m["w"]
        cf, rf = (e - m["west"]) / px, (nn_ - m["south"]) / px
        col, row = np.floor(cf).astype(np.int64), np.floor(rf).astype(np.int64)
        idx = np.nonzero((col >= 0) & (col < w) & (row >= 0) & (row < h) & ~done)[0]
        if len(idx) == 0:
            continue
        a = np.load(_ROOT / m["file"])
        for j in np.array_split(idx, max(1, len(idx) // 4000)):
            p = _patch_at(a, row[j], col[j], P)
            good = p[:, 0, P // 2, P // 2] != -128
            jj = j[good]
            if len(jj) == 0:
                continue
            ids.append(jj)
            pats.append(p[good])
            offs.append(np.stack((cf[jj] - col[jj], rf[jj] - row[jj]), 1).astype(np.float16))
            done[jj] = True
    if not ids:
        return empty
    return np.concatenate(ids), np.concatenate(pats), np.concatenate(offs)


def patches(lon, lat, P, pool, passes=4, log=print):
    """Patches for points (float64 degrees): own UTM zone first, then neighbours (as sat_sample.features).
    Returns (int8 [n, 64, P, P], float16 offsets [n, 2] = position inside the own pixel, bool valid [n])."""
    n = len(lon)
    pat = np.full((n, 64, P, P), -128, np.int8)
    off = np.zeros((n, 2), np.float16)
    valid = np.zeros(n, bool)
    for shift, flip in ((0, False), (0, True), (-1, False), (1, False))[:passes]:
        todo = np.nonzero(~valid)[0]
        if len(todo) == 0:
            break
        zones = sat_sample.zone_of(lon[todo], lat[todo], shift, flip)
        order = np.argsort(zones, kind="stable")
        names, starts = np.unique(zones[order], return_index=True)
        groups = np.split(todo[order], starts[1:])
        parts = 6
        jobs = [(z, lon[g], lat[g], k, parts) for z, g in zip(names, groups) for k in range(parts)]
        owner = [g for g in groups for _ in range(parts)]
        for g, (ii, p, o) in zip(owner, pool.imap(_zone, jobs)):
            gi = g[ii]
            pat[gi], off[gi], valid[gi] = p, o, True
        log(f"pass shift {shift} flip {flip}: {valid.mean():.5f} of points have data", flush=True)
    return pat, off, valid


def cmd_sample(a):
    data = Path(os.environ.get("DATA_DIR", "data"))
    root = sat_sample.root_of(data, a.set or f"L{a.level}")
    key = f"{a.set or f'L{a.level}'}_P{a.patch}"
    metrics = {"run_id": os.environ.get("RUN_ID"), "args": vars(a)}
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    with Pool(a.workers, initializer=_init, initargs=(root, a.patch)) as pool:
        for name in ("test", "train"):
            t = pq.read_table(data / f"worldcover_{name}.parquet", columns=["geometry"])
            lon = pc.struct_field(t["geometry"], "x").to_numpy()
            lat = pc.struct_field(t["geometry"], "y").to_numpy()
            t0 = time.time()
            pat, off, valid = patches(lon, lat, a.patch, pool)
            np.save(data / "aef" / f"patch_{key}_{name}.npy", pat)
            np.savez(data / "aef" / f"patch_{key}_{name}_meta.npz", off=off, valid=valid)
            metrics[name] = {"points": len(lon), "valid": float(valid.mean()), "gb": round(pat.nbytes / 1e9, 2),
                             "seconds": round(time.time() - t0, 1)}
            print(name, metrics[name], flush=True)
            del pat
    out = Path(os.environ.get("OUT_DIR", "outputs"))
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))


# ---------------------------------------------------------------- model

def dequant(q):
    """int8 [N, 64, P, P] -> (x float [N, 64, P, P], ok float [N, 1, P, P]); same de-quantization as sat_sample."""
    qf = q.float()
    ok = (q[:, :1] != -128).float()
    return (qf / 127.5) ** 2 * qf.sign() * ok, ok


def pixel_feats(x, ok):
    """Andrea's 192 pixel features (own pixel, 3 x 3 and 9 x 9 means skipping no-data) from a patch (P >= 9)."""
    c, out = x.shape[-1] // 2, []
    for k in sat_sample.POOLS:
        s = slice(c - k // 2, c + k // 2 + 1)
        out.append(x[:, :, s, s].sum((2, 3)) / ok[:, :, s, s].sum((2, 3)).clamp(min=1e-6))
    return torch.cat(out, 1)


class Block(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, ch), nn.Conv2d(ch, ch, 3, padding=1)
        self.n2, self.c2 = nn.GroupNorm(8, ch), nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, h):
        return h + self.c2(F.gelu(self.n2(self.c1(F.gelu(self.n1(h))))))


class CtxTeacher(nn.Module):
    def __init__(self, P=9, ch=128, blocks=2, width=1024, depth=3, n_freq=96, seed=0, dropout=0.1, coords=True, pixel=True):
        super().__init__()
        self.P, self.coords, self.pixel = P, coords, pixel
        g = torch.Generator().manual_seed(seed)
        scales = torch.tensor([1.0, 4.0, 16.0, 64.0]).repeat_interleave(n_freq // 4)
        self.register_buffer("B", torch.randn(n_freq, 3, generator=g) * scales[:, None])
        self.stem = nn.Conv2d(65, ch, 1)
        self.pos = nn.Parameter(torch.zeros(1, ch, P, P))
        self.blocks = nn.Sequential(*[Block(ch) for _ in range(blocks)])
        self.norm = nn.GroupNorm(8, ch)
        self.attn = nn.Conv2d(ch, 1, 1)
        d = 3 * ch + 2 + (64 * 3 + 1 if pixel else 0) + (3 + 2 * n_freq if coords else 0)
        layers = []
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.ReLU()] + ([nn.Dropout(dropout)] if dropout > 0 else [])
            d = width
        self.net = nn.Sequential(*layers, nn.Linear(d, 11))

    def forward(self, q, off, coords):
        """q int8 [N, 64, P, P], off [N, 2] position inside the own pixel (0-1), coords [N, 2] lon/lat degrees."""
        x, ok = dequant(q)
        h = self.stem(torch.cat((x * 8, ok), 1)) + self.pos
        h = F.gelu(self.norm(self.blocks(h)))
        c = self.P // 2
        hf, okf = h.flatten(2), ok.flatten(2)
        mean = (hf * okf).sum(2) / okf.sum(2).clamp(min=1)
        w = self.attn(h).flatten(2).float().masked_fill(okf == 0, -1e4).softmax(2).to(hf.dtype)
        parts = [h[:, :, c, c], mean, (hf * w).sum(2), off.float()]
        if self.pixel:
            parts += [pixel_feats(x, ok) * 8, ok[:, 0, c, c, None]]
        if self.coords:
            p = unit_xyz(coords.float())
            z = p @ self.B.T
            parts += [p, z.sin(), z.cos()]
        return self.net(torch.cat([t.to(hf.dtype) for t in parts], 1))


def augment(q, off):
    """Random flips and transposes (8 symmetries of the square), offsets moved with the patch."""
    n = len(q)
    fx = torch.rand(n, device=q.device) < 0.5
    fy = torch.rand(n, device=q.device) < 0.5
    tr = torch.rand(n, device=q.device) < 0.5
    q, off = q.clone(), off.float().clone()
    q[fx] = q[fx].flip(3)
    off[fx, 0] = 1 - off[fx, 0]
    q[fy] = q[fy].flip(2)
    off[fy, 1] = 1 - off[fy, 1]
    q[tr] = q[tr].transpose(2, 3)
    off[tr] = off[tr].flip(1)
    return q, off


def build(a):
    return CtxTeacher(a["patch"], a["ch"], a["blocks"], a["width"], a["depth"], seed=a["seed"], dropout=a["dropout"],
                      coords=not a["no_coords"], pixel=not a["no_pixel"])


def from_checkpoint(path, dev):
    ck = torch.load(Path(path).expanduser() / "teacher.pt", map_location=dev)
    model = build(ck["args"]).to(dev)
    model.load_state_dict(ck["state"])
    return model.eval(), ck["args"]


@torch.inference_mode()
def probs(model, Q, O, X, idx=None, chunk=2**14):
    """Softmax over points (all, or idx); Q, O, X on any device, computed on the model's device in bf16."""
    dev = next(model.parameters()).device
    n = len(X) if idx is None else len(idx)
    out = []
    for s in range(0, n, chunk):
        i = slice(s, s + chunk) if idx is None else idx[s:s + chunk]
        with torch.autocast("cuda", torch.bfloat16, enabled=dev.type == "cuda"):
            lo = model(Q[i].to(dev, non_blocking=True), O[i].to(dev), X[i].to(dev))
        out.append(lo.float().softmax(1))
    return torch.cat(out)


# ---------------------------------------------------------------- train

def cmd_train(a):
    data = Path(os.environ.get("DATA_DIR", "data"))
    out = Path(os.environ.get("OUT_DIR", "outputs"))
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed)
    torch.set_float32_matmul_precision("high")
    key = f"{a.set or f'L{a.level}'}_P{a.patch}"
    t0 = time.time()

    def get(name, store):
        x, y = load(data / f"worldcover_{name}.parquet")
        q = torch.from_numpy(np.load(data / "aef" / f"patch_{key}_{name}.npy"))
        m = np.load(data / "aef" / f"patch_{key}_{name}_meta.npz")
        if a.patch_crop and a.patch_crop < q.shape[-1]:
            c, k = q.shape[-1] // 2, a.patch_crop // 2
            q = q[:, :, c - k:c + k + 1, c - k:c + k + 1].contiguous()
        return q.to(store), torch.from_numpy(m["off"]).to(store), x.to(store), y.to(store), torch.from_numpy(m["valid"])

    store = dev
    try:
        Q, O, X, Y, V = get("train", dev)
    except torch.OutOfMemoryError:
        store = torch.device("cpu")
        Q, O, X, Y, V = get("train", store)
    TQ, TO, TX, TY, TV = get("test", store)
    P = Q.shape[-1]
    perm = torch.randperm(len(Y), generator=torch.Generator().manual_seed(a.split_seed)).to(store)
    n_val = int(len(Y) * a.val_frac)
    va, tr = perm[:n_val], perm[n_val:]
    print(f"patches {tuple(Q.shape)} on {store}; train {len(tr):,} val {len(va):,}; coverage {V.float().mean():.5f}; "
          f"load {time.time() - t0:.0f} s", flush=True)

    args = vars(a) | {"patch": P}
    model = build(args).to(dev)
    print(f"{sum(p.numel() for p in model.parameters()):,} parameters", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    warm = min(500, a.steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(s / a.steps * math.pi)))
    fwd = torch.compile(model) if a.compile else model
    yv, yt = Y[va].to(dev), TY.to(dev)
    ens = [(np.load(Path(d).expanduser() / "val_probs.npy"), np.load(Path(d).expanduser() / "test_probs.npy")) for d in a.ens_with]
    best, since, log, t0 = 0.0, 0, [], time.time()
    for step in range(1, a.steps + 1):
        i = tr[torch.randint(0, len(tr), (a.batch,), device=store)]
        q, o = Q[i].to(dev, non_blocking=True), O[i].to(dev)
        if a.aug:
            q, o = augment(q, o)
        with torch.autocast("cuda", torch.bfloat16, enabled=dev.type == "cuda"):
            loss = F.cross_entropy(fwd(q, o, X[i].to(dev)).float(), Y[i].to(dev), label_smoothing=a.label_smoothing)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % a.eval_every == 0 or step == a.steps:
            model.eval()
            pv, pt = probs(model, Q, O, X, va), probs(model, TQ, TO, TX)
            model.train()
            r = {"step": step, "loss": round(loss.item(), 4), "acc_val": round(float((pv.argmax(1) == yv).float().mean()), 5),
                 "acc_test": round(float((pt.argmax(1) == yt).float().mean()), 4), "sec": round(time.time() - t0, 1)}
            for k, (ev, et) in enumerate(ens):  # average with other teachers on the same split
                r[f"acc_val_ens{k}"] = round(float(((pv + torch.from_numpy(ev).to(dev).float()).argmax(1) == yv).float().mean()), 5)
            log.append(r)
            print(r, flush=True)
            if r["acc_val"] > best:
                best, since = r["acc_val"], 0
                torch.save({"state": model.state_dict(), "args": args}, out / "teacher.pt")
                np.save(out / "val_probs.npy", pv.half().cpu().numpy())
                np.save(out / "test_probs.npy", pt.half().cpu().numpy())
            else:
                since += 1
                if a.patience and since >= a.patience:
                    print(f"early stop at step {step}", flush=True)
                    break
    b = max(log, key=lambda r: r["acc_val"])
    metrics = {"run_id": os.environ.get("RUN_ID"), "args": args, "acc_val_5km_heldout": b["acc_val"], "best_step": b["step"],
               "acc_test_2655": b["acc_test"], "val_points": n_val, "ens_with": a.ens_with,
               "train_seconds": round(time.time() - t0, 1), "log": log}
    if ens:
        pv = torch.from_numpy(np.load(out / "val_probs.npy")).float()
        for k, (ev, et) in enumerate(ens):
            metrics[f"acc_val_ens{k}"] = float(((pv + torch.from_numpy(ev).float()).argmax(1) == yv.cpu()).float().mean())
    print(json.dumps({k: v for k, v in metrics.items() if k != "log"}, indent=2))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))


# ---------------------------------------------------------------- label the 1 km grid

def cmd_label(a):
    raise SystemExit("disabled: no synthetic labels at the hidden 1 km grid (organizers, 7 Dec 22:08; docs/challenge.md)")
    import healpy as hp

    from interp_andrea import sat_teacher

    data = Path(os.environ.get("DATA_DIR", "data"))
    out = Path(os.environ.get("OUT_DIR", "outputs"))
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ctx = [from_checkpoint(t, dev) for t in a.teacher]
    P = max(c["patch"] for _, c in ctx)
    keys = {c.get("set") or f"L{c['level']}" for _, c in ctx}
    assert len(keys) == 1, keys
    key = keys.pop()
    pix = [sat_teacher.from_checkpoint(t, dev) for t in a.pixel_teacher]
    for _, pa in pix:  # pixel features are rebuilt from the patch: same data, all three pools
        assert (pa.get("sets") or [f"L{pa['level']}"]) == [key] and list(pa["pools"]) == [0, 1, 2] and not pa.get("prior"), pa
    root = sat_sample.root_of(data, key)

    first = int(hp.ang2pix(a.nside, 0.0, a.lat_max, lonlat=True))
    last = int(hp.ang2pix(a.nside, 0.0, a.lat_min, lonlat=True))
    starts = np.arange(first, last, a.chunk)
    mine = starts[a.part::a.parts]
    if a.limit_chunks:
        mine = mine[:a.limit_chunks]
    print(f"nside {a.nside}: pixels {first:,}..{last:,}, {len(starts)} chunks, this part {len(mine)}; "
          f"{len(ctx)} context + {len(pix)} pixel teachers", flush=True)
    ipix_all, label_all, conf_all, t0 = [], [], [], time.time()
    with Pool(a.workers, initializer=_init, initargs=(root, P)) as pool:
        for k, s in enumerate(mine):
            ipix = np.arange(s, min(s + a.chunk, last), dtype=np.int64)
            lon, lat = hp.pix2ang(a.nside, ipix, lonlat=True)
            lon = np.where(lon > 180, lon - 360, lon)
            pat, off, valid = patches(lon, lat, P, pool, passes=1, log=lambda *x, **y: None)
            idx = np.nonzero(valid)[0]
            if len(idx):
                Q, O = torch.from_numpy(pat[idx]), torch.from_numpy(off[idx])
                X = torch.from_numpy(np.column_stack((lon[idx], lat[idx])).astype("float32"))
                p = sum(probs(m, Q[..., (P - c["patch"]) // 2:(P + c["patch"]) // 2 + 1, (P - c["patch"]) // 2:(P + c["patch"]) // 2 + 1],
                              O, X) for m, c in ctx)
                if pix:
                    with torch.inference_mode():
                        for j in range(0, len(idx), 2**15):
                            x, ok = dequant(Q[j:j + 2**15].to(dev))
                            f, v, c_ = pixel_feats(x, ok), ok[:, 0, P // 2, P // 2] > 0, X[j:j + 2**15].to(dev)
                            p[j:j + 2**15] += sum(sat_teacher.probs(m, f, v, c_) for m, _ in pix)
                conf, lab = (p / (len(ctx) + len(pix))).max(1)
                ipix_all.append(ipix[idx].astype(np.uint32 if a.nside < 18000 else np.int64))
                label_all.append(lab.cpu().numpy().astype(np.uint8))
                conf_all.append((conf * 255).round().cpu().numpy().astype(np.uint8))
            n = sum(len(x) for x in ipix_all)
            print(f"chunk {k + 1}/{len(mine)}: {len(idx):,} of {len(ipix):,} with data; total {n:,}; {time.time() - t0:.0f} s", flush=True)

    ipix = np.concatenate(ipix_all) if ipix_all else np.zeros(0, np.uint32)
    label = np.concatenate(label_all) if label_all else np.zeros(0, np.uint8)
    conf = np.concatenate(conf_all) if conf_all else np.zeros(0, np.uint8)
    dst = data / "aef" / f"grid_{a.nside}_{a.tag}_part{a.part}of{a.parts}.npz"
    np.savez(dst, ipix=ipix, label=label, conf=conf)
    metrics = {"run_id": os.environ.get("RUN_ID"), "args": vars(a), "labelled_points": int(len(ipix)),
               "class_counts": np.bincount(label, minlength=11).tolist(), "mean_conf": float(conf.mean() / 255) if len(conf) else None,
               "seconds": round(time.time() - t0, 1), "file": str(dst)}
    print(json.dumps(metrics, indent=2))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("sample", "train"):
        s = sub.add_parser(name)
        s.add_argument("--level", type=int, default=5)
        s.add_argument("--set", default=None, help='feature set key as in sat_sample ("L4", "2020_L5"); default L<level>')
        s.add_argument("--patch", type=int, default=9, help="patch side in pixels (odd, >= 9 for the pixel features)")
    s = sub.choices["sample"]
    s.add_argument("--workers", type=int, default=90)
    t = sub.choices["train"]
    t.add_argument("--patch-crop", type=int, default=0, help="train on the central crop of the sampled patch (odd)")
    t.add_argument("--ch", type=int, default=128)
    t.add_argument("--blocks", type=int, default=2)
    t.add_argument("--width", type=int, default=1024)
    t.add_argument("--depth", type=int, default=3)
    t.add_argument("--dropout", type=float, default=0.1)
    t.add_argument("--no-coords", action="store_true")
    t.add_argument("--no-pixel", action="store_true", help="without Andrea's 192 pixel features as extra inputs")
    t.add_argument("--aug", action=argparse.BooleanOptionalAction, default=True, help="random flips / transposes")
    t.add_argument("--steps", type=int, default=15000)
    t.add_argument("--batch", type=int, default=8192)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--wd", type=float, default=1e-4)
    t.add_argument("--label-smoothing", type=float, default=0.0)
    t.add_argument("--eval-every", type=int, default=1000)
    t.add_argument("--patience", type=int, default=0)
    t.add_argument("--val-frac", type=float, default=0.1)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--split-seed", type=int, default=0, help="keep 0: the held-out 10 %% of sat_teacher")
    t.add_argument("--ens-with", nargs="*", default=[], help="other teacher out dirs (val_probs.npy, same split): report averaged accuracy")
    t.add_argument("--compile", action="store_true")
    s = sub.add_parser("label")
    s.add_argument("--teacher", nargs="+", required=True, help="interp.ctx train out dir(s)")
    s.add_argument("--pixel-teacher", nargs="*", default=[], help="interp_andrea.sat_teacher out dir(s) to average in")
    s.add_argument("--tag", required=True)
    s.add_argument("--nside", type=int, default=6520)
    s.add_argument("--chunk", type=int, default=1_000_000)
    s.add_argument("--workers", type=int, default=24)
    s.add_argument("--part", type=int, default=0)
    s.add_argument("--parts", type=int, default=1)
    s.add_argument("--lat-min", type=float, default=-60.0)
    s.add_argument("--lat-max", type=float, default=83.0)
    s.add_argument("--limit-chunks", type=int, default=0)
    a = ap.parse_args()
    {"sample": cmd_sample, "train": cmd_train, "label": cmd_label}[a.cmd](a)


if __name__ == "__main__":
    main()
