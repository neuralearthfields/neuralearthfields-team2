"""Download a coarse version of the AlphaEarth Foundations 2021 embeddings (idea X2, rule 2 allows them).

Source: public COGs at source.coop/tge-labs/aef (no account). Each file is 8192 x 8192 px at 10 m with
64 int8 bands and mean overviews. We read one overview level per file with HTTP range requests:
level 5 = 320 m (256 x 256 px), level 6 = 640 m (128 x 128 px).

Run: python -m interp_andrea.sat_fetch --level 6 [--workers 96] [--limit 100]
Writes $DATA_DIR/aef/<year>_L<level>/<zone>/<name>.npy (int8 [64, h, w], row 0 = south, -128 = no data)
and meta.jsonl (one line per file: path, crs, west, south, pixel size, shape). Safe to rerun: skips done files.
"""

import argparse
import json
import os
import time
import urllib.request
from multiprocessing import Pool
from pathlib import Path

import numpy as np

S3 = "https://s3.us-west-2.amazonaws.com/us-west-2.opendata.source.coop/"
INDEX = "tge-labs/aef/v1/annual/aef_index_stac_geoparquet.parquet"
ENV = dict(
    GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tiff",
    GDAL_HTTP_MULTIRANGE="YES", GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES",
    GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="1", VSI_CACHE="FALSE",
    GDAL_INGESTED_BYTES_AT_OPEN="400000", GDAL_NUM_THREADS="1",
)
LEVEL = OUT = None


def init(level, out):
    global LEVEL, OUT
    LEVEL, OUT = level, out


def fetch(key):
    """key: 'tge-labs/aef/v1/annual/2021/32N/<name>.tiff'. Returns a meta dict (with 'error' on failure)."""
    import rasterio

    zone, name = key.split("/")[-2], key.split("/")[-1][:-5]
    dst = OUT / zone / f"{name}.npy"
    t0, err = time.time(), None
    for attempt in range(3):
        try:
            with rasterio.Env(**ENV), rasterio.open(S3 + key, OVERVIEW_LEVEL=LEVEL - 1) as ds:
                tr, crs = ds.transform, str(ds.crs)
                if tr.b != 0 or tr.d != 0 or tr.e <= 0:
                    raise ValueError(f"unexpected transform {tuple(tr)[:6]}")  # files are bottom-up: e > 0
                meta = {"file": f"{zone}/{name}.npy", "zone": zone, "crs": crs, "west": tr.c, "south": tr.f,
                        "px": tr.a, "h": ds.height, "w": ds.width}
                if not dst.exists():
                    a = ds.read()
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    tmp = dst.with_suffix(f".tmp{os.getpid()}")
                    with open(tmp, "wb") as f:
                        np.save(f, a)
                    tmp.rename(dst)
                    meta["valid"] = round(float((a[0] != -128).mean()), 4)
            meta["sec"] = round(time.time() - t0, 2)
            return meta
        except Exception as e:  # noqa: BLE001 (network errors of many kinds: retry, then report)
            err = f"{type(e).__name__}: {e}"
            time.sleep(2 * (attempt + 1))
    return {"file": f"{zone}/{name}.npy", "error": err[:300]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2021)
    ap.add_argument("--level", type=int, default=6, help="overview level: pixel = 10 m * 2^level")
    ap.add_argument("--workers", type=int, default=96)
    ap.add_argument("--limit", type=int, default=0, help="only the first N files (speed test)")
    ap.add_argument("--every", type=int, default=1, help="with --limit: take every k-th file")
    ap.add_argument("--shard", type=int, default=0, help="this job takes files shard, shard + shards, ...")
    ap.add_argument("--shards", type=int, default=1)
    args = ap.parse_args()

    import pyarrow.parquet as pq

    data = Path(os.environ.get("DATA_DIR", "data"))
    out = data / "aef" / f"{args.year}_L{args.level}"
    out.mkdir(parents=True, exist_ok=True)
    idx = data / "aef" / "index_stac.parquet"
    if not idx.exists():
        urllib.request.urlretrieve(S3 + INDEX, idx)
    hrefs = [a["data"]["href"] for a in pq.read_table(idx, columns=["assets"])["assets"].to_pylist()]
    keys = sorted(h.split("source.coop/", 1)[1] for h in hrefs if f"/annual/{args.year}/" in h)
    if args.limit:
        keys = keys[::args.every][:args.limit]
    keys = keys[args.shard::args.shards]

    done = {}
    meta_path = out / ("meta.jsonl" if args.shards == 1 else f"meta_{args.shard}of{args.shards}.jsonl")
    for mp in out.glob("meta*.jsonl"):  # each shard writes its own list, so parallel jobs never share a file
        for line in mp.read_text().splitlines():
            m = json.loads(line)
            done[m["file"]] = m
    todo = [k for k in keys if "/".join(k.split("/")[-2:])[:-5] + ".npy" not in done]
    print(f"{len(keys)} files, {len(todo)} to do, level {args.level}, {args.workers} workers", flush=True)

    t0, n, errors, secs = time.time(), 0, [], []
    with Pool(args.workers, initializer=init, initargs=(args.level, out)) as pool, open(meta_path, "a") as mf:
        for m in pool.imap_unordered(fetch, todo, chunksize=1):
            n += 1
            if "error" in m:
                errors.append(m)
            else:
                secs.append(m["sec"])
                mf.write(json.dumps(m) + "\n")
                mf.flush()
            if n % 500 == 0 or n == len(todo):
                el = time.time() - t0
                print(f"{n}/{len(todo)} in {el:.0f} s ({n / el:.1f} files/s), {len(errors)} errors, "
                      f"eta {(len(todo) - n) / max(n / el, 1e-9) / 60:.1f} min", flush=True)
    el = time.time() - t0
    metrics = {
        "run_id": os.environ.get("RUN_ID"), "args": vars(args), "files": len(keys), "fetched": n - len(errors),
        "errors": len(errors), "first_errors": errors[:5], "seconds": round(el, 1),
        "files_per_s": round(n / max(el, 1e-9), 2), "median_file_s": float(np.median(secs)) if secs else None,
        "out": str(out),
    }
    print(json.dumps(metrics, indent=2))
    Path(os.environ.get("OUT_DIR", "outputs")).mkdir(parents=True, exist_ok=True)
    (Path(os.environ.get("OUT_DIR", "outputs")) / "metrics.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
