"""Use AlphaEarth levels that are too big to store (idea X2): level 2 = 40 m is ~9 TB as rasters.

Per file: read the overview into memory, sample it at our points, keep only the samples.
Points: every HEALPix nside-6520 centre in the file (the 1 km grid), the 5 km training points
(nside-1304 centres) and the 2,655 test points. Features per point: own pixel and the means over
3 x 3, 9 x 9 and 27 x 27 pixels (64 values each, float16), as interp_andrea.sat_sample computes them.

Run:  python -m interp_andrea.sat_stream --level 2 --shard k --shards n     # CPU job(s), safe to rerun
      python -m interp_andrea.sat_stream --level 2 --merge                  # -> feat_S2_{train,test}.npz
Writes $DATA_DIR/aef/stream_<year>_L<level>/<zone>/<name>.npz: grid_ipix (int64, RING), grid_feat,
train_ipix (nside 1304), train_feat, test_row, test_feat.  Feature-set key for the teacher: "S<level>".
"""

import argparse
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from interp_andrea.sat_fetch import ENV, S3
from interp_andrea.sat_sample import _at

POOLS = (1, 3, 9, 27)
DIM = 64 * len(POOLS)
NSIDE_GRID, NSIDE_TRAIN = 6520, 1304
MARGIN_M = 3000.0  # the tile outline is not made of great circles: search a little wider, then test exactly
LEVEL = OUT = TEST = None


def stream_root(data, key, year=2021):
    """Feature-set key "S2" -> folder of the per-file samples."""
    return data / "aef" / f"stream_{year}_L{key[1:]}"


def init(level, out, test):
    global LEVEL, OUT, TEST
    LEVEL, OUT, TEST = level, out, test


def sample(a, crs, west, south, px, lon, lat, chunk=1500):
    """Features of points (degrees) from raster a [64, h, w]. Returns (index of the points with data, feat float16)."""
    from rasterio.warp import transform

    if len(lon) == 0:
        return np.zeros(0, np.int64), np.zeros((0, DIM), np.float16)
    e, n = transform("EPSG:4326", crs, np.asarray(lon).tolist(), np.asarray(lat).tolist())
    h, w = a.shape[1:]
    with np.errstate(invalid="ignore"):
        colf, rowf = np.floor((np.asarray(e) - west) / px), np.floor((np.asarray(n) - south) / px)
    inside = np.isfinite(colf) & np.isfinite(rowf) & (colf >= 0) & (colf < w) & (rowf >= 0) & (rowf < h)
    idx = np.nonzero(inside)[0]
    if len(idx) == 0:
        return np.zeros(0, np.int64), np.zeros((0, DIM), np.float16)
    row, col = rowf[idx].astype(np.int64), colf[idx].astype(np.int64)
    keep, feats = [], []
    for j in np.array_split(np.arange(len(idx)), max(1, len(idx) // chunk)):
        f, ok = _at(a, row[j], col[j], POOLS)
        keep.append(idx[j][ok])
        feats.append(f[ok].astype(np.float16))
    return np.concatenate(keep), np.concatenate(feats)


def work(key):
    try:
        return _work(key)
    except Exception as e:  # noqa: BLE001 (one bad file must not stop the job)
        return {"file": key, "error": f"{type(e).__name__}: {e}"[:300]}


def _work(key):
    """key: 'tge-labs/aef/v1/annual/2021/32N/<name>.tiff'. Returns a small report dict."""
    import healpy as hp
    import rasterio
    from rasterio.warp import transform

    zone, name = key.split("/")[-2], key.split("/")[-1][:-5]
    dst = OUT / zone / f"{name}.npz"
    if dst.exists():
        return {"file": f"{zone}/{name}", "skipped": True}
    t0, err = time.time(), None
    for attempt in range(3):
        try:
            with rasterio.Env(**ENV), rasterio.open(S3 + key, OVERVIEW_LEVEL=LEVEL - 1) as ds:
                tr, crs = ds.transform, str(ds.crs)
                if tr.b != 0 or tr.d != 0 or tr.e <= 0:
                    raise ValueError(f"unexpected transform {tuple(tr)[:6]}")
                a = ds.read()
            break
        except Exception as e:  # noqa: BLE001
            err, a = f"{type(e).__name__}: {e}", None
            time.sleep(2 * (attempt + 1))
    if a is None:
        return {"file": f"{zone}/{name}", "error": err[:300]}
    t1 = time.time()
    west, south, px = tr.c, tr.f, tr.a
    h, w = a.shape[1:]
    x0, x1, y0, y1 = west - MARGIN_M, west + w * px + MARGIN_M, south - MARGIN_M, south + h * px + MARGIN_M
    clon, clat = transform(crs, "EPSG:4326", [x0, x1, x1, x0], [y0, y0, y1, y1])
    corners = hp.ang2vec(np.asarray(clon), np.asarray(clat), lonlat=True)
    res = {}
    for tag, nside in (("grid", NSIDE_GRID), ("train", NSIDE_TRAIN)):
        ipix = hp.query_polygon(nside, corners, inclusive=True).astype(np.int64)
        lon, lat = hp.pix2ang(nside, ipix, lonlat=True)
        lon = np.where(lon > 180, lon - 360, lon)
        keep, feat = sample(a, crs, west, south, px, lon, lat)
        res[f"{tag}_ipix"], res[f"{tag}_feat"] = ipix[keep], feat
    centre = corners.mean(0)
    near = np.nonzero(TEST["xyz"] @ (centre / np.linalg.norm(centre)) > np.cos(150e3 / 6371e3))[0]
    keep, feat = sample(a, crs, west, south, px, TEST["lon"][near], TEST["lat"][near])
    res["test_row"], res["test_feat"] = near[keep].astype(np.int64), feat
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(f".tmp{os.getpid()}.npz")
    np.savez(tmp, **res)
    tmp.rename(dst)
    return {"file": f"{zone}/{name}", "grid": int(len(res["grid_ipix"])), "train": int(len(res["train_ipix"])),
            "test": int(len(res["test_row"])), "fetch_s": round(t1 - t0, 2), "sample_s": round(time.time() - t1, 2)}


def lonlat(path):
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    t = pq.read_table(path, columns=["geometry"])
    return pc.struct_field(t["geometry"], "x").to_numpy(), pc.struct_field(t["geometry"], "y").to_numpy()


def merge(data, root, key):
    """Collect the per-file samples of the 5 km and test points into feat_<key>_{train,test}.npz."""
    import healpy as hp

    lon, lat = lonlat(data / "worldcover_train.parquet")
    ip = hp.ang2pix(NSIDE_TRAIN, lon, lat, lonlat=True)
    order = np.argsort(ip)
    ips = ip[order]
    n_test = len(lonlat(data / "worldcover_test.parquet")[0])
    ftr, vtr = np.zeros((len(lon), DIM), np.float16), np.zeros(len(lon), bool)
    fte, vte = np.zeros((n_test, DIM), np.float16), np.zeros(n_test, bool)
    files = sorted(root.glob("*/*.npz"))
    for k, p in enumerate(files):
        z = np.load(p)
        pos = np.searchsorted(ips, z["train_ipix"]).clip(0, len(ips) - 1)
        hit = ips[pos] == z["train_ipix"]
        rows = order[pos[hit]]
        ftr[rows], vtr[rows] = z["train_feat"][hit], True
        fte[z["test_row"]], vte[z["test_row"]] = z["test_feat"], True
        if (k + 1) % 2000 == 0:
            print(f"{k + 1}/{len(files)} files, train coverage {vtr.mean():.4f}", flush=True)
    np.savez(data / "aef" / f"feat_{key}_train.npz", feat=ftr, valid=vtr)
    np.savez(data / "aef" / f"feat_{key}_test.npz", feat=fte, valid=vte)
    return {"files": len(files), "train_valid": float(vtr.mean()), "test_valid": float(vte.mean())}


def main():
    import pyarrow.parquet as pq

    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2021)
    ap.add_argument("--level", type=int, default=2, help="overview level: pixel = 10 m * 2^level")
    ap.add_argument("--workers", type=int, default=90)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()
    data = Path(os.environ.get("DATA_DIR", "data"))
    out_dir = Path(os.environ.get("OUT_DIR", "outputs"))
    out_dir.mkdir(parents=True, exist_ok=True)
    key = f"S{args.level}"
    root = stream_root(data, key, args.year)
    root.mkdir(parents=True, exist_ok=True)
    if args.merge:
        metrics = {"run_id": os.environ.get("RUN_ID"), "args": vars(args), **merge(data, root, key)}
        print(json.dumps(metrics, indent=2))
        (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
        return

    hrefs = [a["data"]["href"] for a in pq.read_table(data / "aef" / "index_stac.parquet", columns=["assets"])["assets"].to_pylist()]
    keys = sorted(h.split("source.coop/", 1)[1] for h in hrefs if f"/annual/{args.year}/" in h)
    if args.limit:
        keys = keys[::args.every][:args.limit]
    keys = keys[args.shard::args.shards]
    todo = [k for k in keys if not (root / k.split("/")[-2] / (k.split("/")[-1][:-5] + ".npz")).exists()]
    tlon, tlat = lonlat(data / "worldcover_test.parquet")
    r = np.radians(np.column_stack((tlon, tlat)))
    test = {"lon": tlon, "lat": tlat,
            "xyz": np.column_stack((np.cos(r[:, 1]) * np.cos(r[:, 0]), np.cos(r[:, 1]) * np.sin(r[:, 0]), np.sin(r[:, 1])))}
    print(f"{len(keys)} files, {len(todo)} to do, level {args.level}, {args.workers} workers", flush=True)
    t0, n, errors, tot = time.time(), 0, [], {"grid": 0, "train": 0, "test": 0, "fetch_s": 0.0, "sample_s": 0.0}
    with Pool(args.workers, initializer=init, initargs=(args.level, root, test)) as pool:
        for m in pool.imap_unordered(work, todo, chunksize=1):
            n += 1
            if "error" in m:
                errors.append(m)
            for k in tot:
                tot[k] += m.get(k, 0)
            if n % 200 == 0 or n == len(todo):
                el = time.time() - t0
                print(f"{n}/{len(todo)} in {el:.0f} s ({n / el:.2f} files/s), {len(errors)} errors, grid {tot['grid']:,} "
                      f"train {tot['train']:,}, fetch {tot['fetch_s'] / n:.1f} s sample {tot['sample_s'] / n:.1f} s per file, "
                      f"eta {(len(todo) - n) / max(n / el, 1e-9) / 60:.1f} min", flush=True)
    el = time.time() - t0
    metrics = {"run_id": os.environ.get("RUN_ID"), "args": vars(args), "files": len(keys), "done": n - len(errors),
               "errors": len(errors), "first_errors": errors[:5], "seconds": round(el, 1),
               "files_per_s": round(n / max(el, 1e-9), 2), **{k: round(v, 1) for k, v in tot.items()}, "out": str(root)}
    print(json.dumps(metrics, indent=2))
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
