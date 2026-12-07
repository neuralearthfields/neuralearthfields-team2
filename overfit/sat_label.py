"""Label the 1 km grid with the teacher (idea X2).

The 5 km points are the centres of HEALPix nside 1304; the hidden 1 km grid is assumed to be nside 6520
(docs/challenge.md). For every nside-6520 pixel centre that has AlphaEarth data, store the teacher's class.

Run: python -m overfit.sat_label --teacher <run out dir> [--nside 6520] [--part 0 --parts 4]
Writes $DATA_DIR/aef/grid_<nside>_part<k>of<n>.npz: ipix (uint32, RING order), label (uint8, class index 0-10),
conf (uint8, top probability * 255).
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from overfit import sat_sample
from overfit.sat_teacher import Teacher


def main():
    import healpy as hp

    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True, help="run out dir with teacher.pt")
    ap.add_argument("--nside", type=int, default=6520)
    ap.add_argument("--year", type=int, default=2021)
    ap.add_argument("--chunk", type=int, default=3_000_000)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--lat-min", type=float, default=-60.0)
    ap.add_argument("--lat-max", type=float, default=83.0)
    ap.add_argument("--limit-chunks", type=int, default=0)
    args = ap.parse_args()
    data = Path(os.environ.get("DATA_DIR", "data"))
    out = Path(os.environ.get("OUT_DIR", "outputs"))
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ck = torch.load(Path(args.teacher).expanduser() / "teacher.pt", map_location=dev)
    a = ck["args"]
    model = Teacher(a["pools"], not a["no_coords"], not a["no_emb"], a["width"], a["depth"], seed=a["seed"],
                    dropout=a.get("dropout", 0.0)).to(dev)
    model.load_state_dict(ck["state"])
    model.eval()
    roots = [data / "aef" / f"{args.year}_L{lv}" for lv in (a.get("levels") or [a["level"]])]

    # RING order: pixel index grows from north to south, so an index range is a latitude band.
    first = int(hp.ang2pix(args.nside, 0.0, args.lat_max, lonlat=True))
    last = int(hp.ang2pix(args.nside, 0.0, args.lat_min, lonlat=True))
    starts = np.arange(first, last, args.chunk)
    mine = starts[args.part::args.parts]
    if args.limit_chunks:
        mine = mine[:args.limit_chunks]
    print(f"nside {args.nside}: pixels {first:,}..{last:,}, {len(starts)} chunks, this part {len(mine)}", flush=True)

    ipix_all, label_all, conf_all, t0 = [], [], [], time.time()
    for k, s in enumerate(mine):
        ipix = np.arange(s, min(s + args.chunk, last), dtype=np.int64)
        lon, lat = hp.pix2ang(args.nside, ipix, lonlat=True)
        lon = np.where(lon > 180, lon - 360, lon)
        fv = [sat_sample.features(lon, lat, r, args.workers, log=lambda *x, **y: None, passes=1) for r in roots]
        feat, valid = np.concatenate([f for f, _ in fv], axis=1), np.all([v for _, v in fv], axis=0)
        idx = np.nonzero(valid)[0]
        if len(idx):
            with torch.inference_mode():
                f = torch.from_numpy(feat[idx]).to(dev)
                c = torch.from_numpy(np.column_stack((lon[idx], lat[idx])).astype("float32")).to(dev)
                p = torch.cat([model(f[i:i + 2**17], torch.ones(len(f[i:i + 2**17]), dtype=torch.bool, device=dev),
                                     c[i:i + 2**17]).softmax(1) for i in range(0, len(f), 2**17)])
                conf, lab = p.max(1)
            ipix_all.append(ipix[idx].astype(np.uint32))
            label_all.append(lab.cpu().numpy().astype(np.uint8))
            conf_all.append((conf * 255).round().cpu().numpy().astype(np.uint8))
        n = sum(len(x) for x in ipix_all)
        print(f"chunk {k + 1}/{len(mine)}: {len(idx):,} of {len(ipix):,} with data; total {n:,}; {time.time() - t0:.0f} s", flush=True)

    ipix = np.concatenate(ipix_all) if ipix_all else np.zeros(0, np.uint32)
    label = np.concatenate(label_all) if label_all else np.zeros(0, np.uint8)
    conf = np.concatenate(conf_all) if conf_all else np.zeros(0, np.uint8)
    dst = data / "aef" / f"grid_{args.nside}_part{args.part}of{args.parts}.npz"
    np.savez(dst, ipix=ipix, label=label, conf=conf)
    metrics = {"run_id": os.environ.get("RUN_ID"), "args": vars(args), "labelled_points": int(len(ipix)),
               "class_counts": np.bincount(label, minlength=11).tolist(), "mean_conf": float(conf.mean() / 255) if len(conf) else None,
               "seconds": round(time.time() - t0, 1), "file": str(dst)}
    print(json.dumps(metrics, indent=2))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
