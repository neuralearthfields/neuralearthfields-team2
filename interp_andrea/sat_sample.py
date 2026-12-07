"""Sample the coarse AlphaEarth embeddings (from interp_andrea.sat_fetch) at points (idea X2).

For each point: the embedding of its own pixel, and the mean over the 3 x 3 and 9 x 9 pixels around it
(64 values each, de-quantized). Points with no data get zeros and valid = False.

Run: python -m interp_andrea.sat_sample --level 5          # train + test points -> $DATA_DIR/aef/feat_L5_{train,test}.npz
Other code calls features(lon, lat, root, workers) for any point set (for example the 1 km grid).
"""

import argparse
import json
import os
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

POOLS = (1, 3, 9)


def root_of(data, key):
    """Feature-set key -> folder: "L5" = 2021 at level 5, "2020_L5" = another year."""
    year, lvl = key.split("_L") if "_" in key else ("2021", key[1:])
    return data / "aef" / f"{year}_L{lvl}"
DIM = 64 * len(POOLS)
_META = _ROOT = None


def load_meta(root):
    by_zone = defaultdict(list)
    for mp in sorted(root.glob("meta*.jsonl")):
        for line in mp.read_text().splitlines():
            m = json.loads(line)
            by_zone[m["zone"]].append(m)
    return by_zone


def _init(root):
    global _META, _ROOT
    import torch

    torch.set_num_threads(1)
    _ROOT, _META = root, load_meta(root)


def _pooled(a):
    """int8 [64, h, w] -> float32 [len(POOLS) * 64, h, w]: de-quantized, box means that skip no-data pixels."""
    import torch
    import torch.nn.functional as F

    q = torch.from_numpy(a).float()
    ok = (q[:1] != -128).float()
    x = (q / 127.5) ** 2 * q.sign() * ok
    out = []
    for k in POOLS:
        if k == 1:
            out.append(x)
            continue
        num = F.avg_pool2d(x[None], k, 1, k // 2, count_include_pad=True)[0]
        den = F.avg_pool2d(ok[None], k, 1, k // 2, count_include_pad=True)[0]
        out.append(num / den.clamp(min=1e-6))
    return torch.cat(out).numpy(), ok[0].numpy() > 0


def _at(a, row, col, pools=POOLS):
    """Same values as _pooled(a) read at (row, col), but computed only there: fast when a file holds few points.
    a int8 [64, h, w]. Returns (float32 [n, DIM], ok bool [n])."""
    h, w = a.shape[1:]
    out, ok = [], None
    for k in pools:
        d = np.arange(-(k // 2), k // 2 + 1)
        rr = (row[:, None, None] + d[None, :, None]).repeat(k, 2).reshape(len(row), k * k)
        cc = (col[:, None, None] + d[None, None, :]).repeat(k, 1).reshape(len(row), k * k)
        inside = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
        q = a[:, rr.clip(0, h - 1), cc.clip(0, w - 1)].astype(np.float32)  # [64, n, k * k]
        good = (q[0] != -128) & inside
        x = (q / 127.5) ** 2 * np.sign(q) * good[None]
        out.append((x.sum(2) / np.maximum(good.sum(1), 1e-6)[None]).T)
        if k == 1:
            ok = good[:, 0]
    return np.concatenate(out, axis=1), ok


def _zone(job):
    """job = (zone, lon, lat, part, parts): this zone's files part::parts.
    Returns (index of the points with data, their feat float16 [m, DIM]): only those rows travel back."""
    from rasterio.warp import transform

    zone, lon, lat, part, parts = job
    n = len(lon)
    feat, valid = np.zeros((n, DIM), np.float16), np.zeros(n, bool)
    files = _META.get(zone, [])[part::parts]
    if not files or n == 0:
        return np.zeros(0, np.int64), feat[:0]
    e, nn = transform("EPSG:4326", files[0]["crs"], lon.tolist(), lat.tolist())
    e, nn = np.asarray(e), np.asarray(nn)
    for m in files:
        px, h, w = m["px"], m["h"], m["w"]
        col = np.floor((e - m["west"]) / px).astype(np.int64)
        row = np.floor((nn - m["south"]) / px).astype(np.int64)
        idx = np.nonzero((col >= 0) & (col < w) & (row >= 0) & (row < h) & ~valid)[0]
        if len(idx) == 0:
            continue
        a = np.load(_ROOT / m["file"])
        if len(idx) * 100 > h * w:  # many points in this file: pool the whole raster once, then read it
            maps, ok = _pooled(a)
            good = ok[row[idx], col[idx]]
            idx = idx[good]
            feat[idx] = maps[:, row[idx], col[idx]].T
            valid[idx] = True
            continue
        for j in np.array_split(idx, max(1, len(idx) // 4000)):  # bounded memory on dense point sets
            f, good = _at(a, row[j], col[j])
            feat[j[good]] = f[good]
            valid[j[good]] = True
    hit = np.nonzero(valid)[0]
    return hit, feat[hit]


def zone_of(lon, lat, shift=0, flip=False):
    z = (np.floor((lon + 180) / 6).astype(int) + shift) % 60 + 1
    north = (lat >= 0) ^ flip
    return np.char.add(z.astype(str), np.where(north, "N", "S"))


def features(lon, lat, root, workers=32, log=print, passes=4):
    """Embedding features for points (float64 degrees). Tries the point's UTM zone, then its neighbours
    (`passes` = how many of: own zone, other hemisphere, zone to the west, zone to the east)."""
    n = len(lon)
    feat, valid = np.zeros((n, DIM), np.float16), np.zeros(n, bool)
    with Pool(workers, initializer=_init, initargs=(root,)) as pool:
        for shift, flip in ((0, False), (0, True), (-1, False), (1, False))[:passes]:
            todo = np.nonzero(~valid)[0]
            if len(todo) == 0:
                break
            # zone as a number (strings are slow to sort for millions of points): 2 * zone + (1 if north)
            code = ((np.floor((lon[todo] + 180) / 6).astype(np.int64) + shift) % 60 + 1) * 2 + ((lat[todo] >= 0) ^ flip)
            order = np.argsort(code, kind="stable")
            codes, starts = np.unique(code[order], return_index=True)
            names = [f"{c // 2}{'N' if c % 2 else 'S'}" for c in codes.tolist()]
            groups = np.split(todo[order], starts[1:])
            parts = 6  # split each zone's files over several workers: zones are few and uneven
            jobs = [(z, lon[g], lat[g], k, parts) for z, g in zip(names, groups) for k in range(parts)]
            owner = [g for g in groups for _ in range(parts)]
            for g, (hit, f) in zip(owner, pool.imap(_zone, jobs)):
                feat[g[hit]] = f
                valid[g[hit]] = True
            log(f"pass shift {shift} flip {flip}: {valid.mean():.4f} of points have data", flush=True)
    return feat, valid


def main():
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default=None, help='feature set: "L4" (2021, level 4) or "2020_L5"')
    ap.add_argument("--level", type=int, default=5)
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()
    key = args.set or f"L{args.level}"
    data = Path(os.environ.get("DATA_DIR", "data"))
    root = root_of(data, key)
    metrics = {"run_id": os.environ.get("RUN_ID"), "args": vars(args)}
    for name in ("test", "train"):
        t = pq.read_table(data / f"worldcover_{name}.parquet", columns=["worldcover", "geometry"])
        lon = pc.struct_field(t["geometry"], "x").to_numpy()
        lat = pc.struct_field(t["geometry"], "y").to_numpy()
        t0 = time.time()
        feat, valid = features(lon, lat, root, args.workers)
        np.savez(data / "aef" / f"feat_{key}_{name}.npz", feat=feat, valid=valid)
        metrics[name] = {"points": len(lon), "valid": float(valid.mean()), "seconds": round(time.time() - t0, 1)}
        print(name, metrics[name], flush=True)
    out = Path(os.environ.get("OUT_DIR", "outputs"))
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
