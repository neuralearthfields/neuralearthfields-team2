"""AlphaEarth features at random points between the 5 km points (Ananda's lane, idea X3 option A).

No class labels and no teacher output here: only the embedding values, which interp.distill (--rand-tag) uses as
feature targets, so the location encoder learns where the landscape changes between the labelled 5 km points.
Points: uniform on the sphere, kept near land (interp_andrea.sat_label.land_mask: HEALPix 256 cells holding a public
5 km point, plus neighbours) and where AlphaEarth has data. Random positions, never the hidden 1 km grid
(organizers' ruling, 7 Dec 22:08, docs/challenge.md).

Run: python -m interp.rand_feat --tag f1 --per-band 1600000 --part k --parts 8
Writes $DATA_DIR/aef/randfeat_<tag>_part<k>of<n>.npz: lon, lat (float32 degrees), feat (float16 [n, dims],
de-quantized like sat_sample: own pixel, then the 3 x 3 mean, ...), in random order.
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from interp_andrea import sat_sample
from interp_andrea.sat_label import MASK_NSIDE, land_mask


def main():
    import healpy as hp

    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--set", default="L5", help="feature set (sat_sample key)")
    ap.add_argument("--dims", type=int, default=128, help="keep the first dims of the 192 features (128 = own pixel + 3 x 3 mean)")
    ap.add_argument("--bands", type=int, default=200, help="latitude bands (equal area); parts share them")
    ap.add_argument("--per-band", type=int, default=1_600_000, help="random candidates per band, before the land mask")
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--workers", type=int, default=46)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--lat-min", type=float, default=-60.0)
    ap.add_argument("--lat-max", type=float, default=83.0)
    a = ap.parse_args()
    data = Path(os.environ.get("DATA_DIR", "data"))
    out = Path(os.environ.get("OUT_DIR", "outputs"))
    out.mkdir(parents=True, exist_ok=True)
    root = sat_sample.root_of(data, a.set)
    dst = data / "aef" / f"randfeat_{a.tag}_part{a.part}of{a.parts}.npz"

    mask = land_mask(data, hp)
    z0, z1 = np.sin(np.radians(a.lat_min)), np.sin(np.radians(a.lat_max))
    edges = np.linspace(z1, z0, a.bands + 1)
    mine = np.arange(a.bands)[a.part::a.parts]
    lons, lats, feats, t0 = [], [], [], time.time()
    for k, b in enumerate(mine):
        rng = np.random.default_rng([a.seed, int(b)])
        lat = np.degrees(np.arcsin(rng.uniform(edges[b + 1], edges[b], a.per_band)))
        lon = rng.uniform(-180.0, 180.0, a.per_band)
        near = mask[hp.ang2pix(MASK_NSIDE, lon, lat, lonlat=True)]
        lon, lat = lon[near], lat[near]
        f, v = sat_sample.features(lon, lat, root, a.workers, log=lambda *x, **y: None, passes=1)
        lons.append(lon[v].astype(np.float32))
        lats.append(lat[v].astype(np.float32))
        feats.append(f[v, :a.dims])
        n = sum(len(x) for x in lons)
        print(f"band {k + 1}/{len(mine)}: {int(v.sum()):,} of {len(lon):,} near-land points have data; total {n:,}; {time.time() - t0:.0f} s", flush=True)

    lon, lat, feat = np.concatenate(lons), np.concatenate(lats), np.concatenate(feats)
    order = np.random.default_rng([a.seed, a.part, 7]).permutation(len(lon))
    tmp = dst.with_suffix(".tmp.npz")
    np.savez(tmp, lon=lon[order], lat=lat[order], feat=feat[order])
    tmp.rename(dst)
    metrics = {"run_id": os.environ.get("RUN_ID"), "args": vars(a), "points": int(len(lon)), "seconds": round(time.time() - t0, 1),
               "file": str(dst)}
    print(json.dumps(metrics, indent=2))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
