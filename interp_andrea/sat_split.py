"""Split the labelled random points into longitude slices, for the regional students (sat_student --box).

One job per part index reads that part of every label set, keeps the points the teacher is sure of, mixes
the sets and writes one file per slice: rand_<name>k<k>_part<p>of<parts>.npz. A regional student then loads
only its slice (--tag <name>k<k> --min-conf 0), in minutes instead of reading every set.

Run: python -m interp_andrea.sat_split --tags r4a r4b … --edges -180 -72.74 … 180 --name g6 --part 0 --parts 32
"""

import argparse
import os
import time
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True, help="label sets (files rand_<tag>_part<p>of<parts>.npz)")
    ap.add_argument("--edges", nargs="+", type=float, required=True, help="slice borders in degrees of longitude, K + 1 numbers")
    ap.add_argument("--name", required=True)
    ap.add_argument("--part", type=int, required=True)
    ap.add_argument("--parts", type=int, default=32)
    ap.add_argument("--min-conf", type=float, default=0.6)
    ap.add_argument("--pad", type=float, default=0.05, help="degrees kept beyond each side of a slice")
    ap.add_argument("--top", action="store_true", help="also keep the teacher's top-2 classes and probabilities "
                    "(for sat_student --soft; every set must have them)")
    a = ap.parse_args()
    aef = Path(os.environ.get("DATA_DIR", "data")) / "aef"
    t0 = time.time()
    lon, lat, lab, top = [], [], [], []
    for tag in a.tags:
        z = np.load(aef / f"rand_{tag}_part{a.part}of{a.parts}.npz")
        ok = z["conf"] >= a.min_conf * 255
        lon.append(z["lon"][ok])
        lat.append(z["lat"][ok])
        lab.append(z["label"][ok])
        if a.top:
            top.append(z["top"][ok])
    lon, lat, lab = np.concatenate(lon), np.concatenate(lat), np.concatenate(lab)
    order = np.random.default_rng([a.part, 11]).permutation(len(lab))  # mix the sets
    lon, lat, lab = lon[order], lat[order], lab[order]
    top = np.concatenate(top)[order] if a.top else None
    print(f"part {a.part}: {len(lab):,} points from {len(a.tags)} sets; {time.time() - t0:.0f} s", flush=True)
    for k in range(len(a.edges) - 1):
        m = (lon >= a.edges[k] - a.pad) & (lon < a.edges[k + 1] + a.pad)
        out = aef / f"rand_{a.name}k{k}_part{a.part}of{a.parts}.npz"
        tmp = out.with_name("tmp_" + out.name)
        n = int(m.sum())
        extra = {"top": top[m]} if a.top else {}
        np.savez(tmp, lon=lon[m], lat=lat[m], label=lab[m], conf=np.full(n, 255, np.uint8), **extra)
        tmp.rename(out)
        print(f"slice {k} [{a.edges[k]}, {a.edges[k + 1]}): {n:,} points; {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
