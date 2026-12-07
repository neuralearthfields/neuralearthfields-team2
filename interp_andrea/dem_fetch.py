"""Download the Copernicus DEM GLO-90 elevation tiles (allowed: organizers, 8 Dec, see docs/challenge.md rule 2).

Source: AWS Open Data bucket copernicus-dem-90m (public, no account). 26,475 tiles of 1 x 1 degree,
one float32 COG each (about 4 MB, 1200 rows; fewer columns towards the poles). Only the *_DEM.tif files.

Run: python -m interp_andrea.dem_fetch [--workers 64] [--limit 100]
Writes $DATA_DIR/dem/glo90/<tile>.tif and tiles.txt. Safe to rerun: skips files that are complete.
"""

import argparse
import json
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

S3 = "https://copernicus-dem-90m.s3.amazonaws.com/"


def fetch(tile, out):
    """Download one tile. Returns (tile, bytes, error or None)."""
    dst = out / f"{tile}.tif"
    url, err = f"{S3}{tile}/{tile}.tif", None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                size = int(r.headers["Content-Length"])
                if dst.exists() and dst.stat().st_size == size:
                    return tile, 0, None
                data = r.read()
            if len(data) != size:
                raise OSError(f"short read {len(data)} of {size}")
            tmp = dst.with_suffix(f".tmp{os.getpid()}")
            tmp.write_bytes(data)
            tmp.rename(dst)
            return tile, size, None
        except Exception as e:  # noqa: BLE001 (network errors of many kinds: retry, then report)
            err = f"{type(e).__name__}: {e}"
            time.sleep(2 * (attempt + 1))
    return tile, 0, err[:300]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0, help="only the first N tiles (speed test)")
    args = ap.parse_args()

    out = Path(os.environ.get("DATA_DIR", "data")) / "dem" / "glo90"
    out.mkdir(parents=True, exist_ok=True)
    lst = out / "tiles.txt"
    if not lst.exists():
        urllib.request.urlretrieve(S3 + "tileList.txt", lst)
    tiles = lst.read_text().split()
    if args.limit:
        tiles = tiles[:: max(1, len(tiles) // args.limit)][: args.limit]
    print(f"{len(tiles)} tiles, {args.workers} workers, to {out}", flush=True)

    t0, n, total, errors = time.time(), 0, 0, []
    with ThreadPoolExecutor(args.workers) as pool:
        for fut in as_completed([pool.submit(fetch, t, out) for t in tiles]):
            tile, size, err = fut.result()
            n += 1
            total += size
            if err:
                errors.append({"tile": tile, "error": err})
            if n % 1000 == 0 or n == len(tiles):
                el = time.time() - t0
                print(f"{n}/{len(tiles)} in {el:.0f} s, {total / 1e9:.1f} GB new ({total / 1e6 / el:.0f} MB/s), "
                      f"{len(errors)} errors, eta {(len(tiles) - n) / (n / el) / 60:.1f} min", flush=True)
    el = time.time() - t0
    have = sum(1 for t in tiles if (out / f"{t}.tif").exists())
    metrics = {
        "run_id": os.environ.get("RUN_ID"), "args": vars(args), "tiles": len(tiles), "on_disk": have,
        "new_gb": round(total / 1e9, 2), "errors": len(errors), "first_errors": errors[:5],
        "seconds": round(el, 1), "out": str(out),
    }
    print(json.dumps(metrics, indent=2))
    od = Path(os.environ.get("OUT_DIR", "outputs"))
    od.mkdir(parents=True, exist_ok=True)
    (od / "metrics.json").write_text(json.dumps(metrics, indent=2))
    if errors:
        raise SystemExit(f"{len(errors)} tiles failed; rerun to fetch them")


if __name__ == "__main__":
    main()
