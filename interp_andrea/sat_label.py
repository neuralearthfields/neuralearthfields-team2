"""Label the 1 km grid with the teacher (idea X2).

The 5 km points are the centres of HEALPix nside 1304; the hidden 1 km grid is assumed to be nside 6520
(docs/challenge.md). For every nside-6520 pixel centre that has AlphaEarth data, store the teacher's class.

Run: python -m interp_andrea.sat_label --teacher <run out dir> [--nside 6520] [--part 0 --parts 4]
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

from interp_andrea import sat_sample
from overfit.models import build
from interp_andrea.sat_teacher import from_checkpoint, probs


def main():
    import healpy as hp

    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True, nargs="+", help="run out dir(s) with teacher.pt; several = average their probabilities")
    ap.add_argument("--tag", default="", help="name for this label set: files are grid_<nside>_<tag>_part...; empty = the first set (grid_<nside>_part...)")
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

    teachers = [from_checkpoint(t, dev) for t in args.teacher]
    sets = [a.get("sets") or [f"L{a['level']}"] for _, a in teachers]
    keys = list(dict.fromkeys(k for s in sets for k in s))
    roots = {key: sat_sample.root_of(data, key) for key in keys}
    prior = None
    pdirs = {a.get("prior") for _, a in teachers} - {None}
    if pdirs:  # the label-vote model trained on all folds gives the 11 extra inputs
        assert len(pdirs) == 1, pdirs
        pd = Path(pdirs.pop()).expanduser() / "all"
        prior = build(argparse.Namespace(**json.loads((pd / "metrics.json").read_text())["model_args"])).to(dev)
        prior.load_state_dict(torch.load(pd / "model.pt", map_location=dev))
        prior.eval()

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
        fv = {key: sat_sample.features(lon, lat, r, args.workers, log=lambda *x, **y: None, passes=1) for key, r in roots.items()}
        valid = np.all([v for _, v in fv.values()], axis=0)
        idx = np.nonzero(valid)[0]
        if len(idx):
            with torch.inference_mode():
                ft = {key: torch.from_numpy(f[idx]).to(dev) for key, (f, _) in fv.items()}
                c = torch.from_numpy(np.column_stack((lon[idx], lat[idx])).astype("float32")).to(dev)
                ok = torch.ones(len(c), dtype=torch.bool, device=dev)
                e = None if prior is None else torch.cat([prior(q).log_softmax(1) for q in c.split(2**18)])
                p = sum(probs(m, torch.cat([ft[key] for key in s], dim=1), ok, c, e) for (m, _), s in zip(teachers, sets))
                conf, lab = (p / len(teachers)).max(1)
            ipix_all.append(ipix[idx].astype(np.uint32 if args.nside < 18000 else np.int64))
            label_all.append(lab.cpu().numpy().astype(np.uint8))
            conf_all.append((conf * 255).round().cpu().numpy().astype(np.uint8))
        n = sum(len(x) for x in ipix_all)
        print(f"chunk {k + 1}/{len(mine)}: {len(idx):,} of {len(ipix):,} with data; total {n:,}; {time.time() - t0:.0f} s", flush=True)

    ipix = np.concatenate(ipix_all) if ipix_all else np.zeros(0, np.uint32)
    label = np.concatenate(label_all) if label_all else np.zeros(0, np.uint8)
    conf = np.concatenate(conf_all) if conf_all else np.zeros(0, np.uint8)
    dst = data / "aef" / f"grid_{args.nside}_{args.tag + '_' if args.tag else ''}part{args.part}of{args.parts}.npz"
    np.savez(dst, ipix=ipix, label=label, conf=conf)
    metrics = {"run_id": os.environ.get("RUN_ID"), "args": vars(args), "labelled_points": int(len(ipix)),
               "class_counts": np.bincount(label, minlength=11).tolist(), "mean_conf": float(conf.mean() / 255) if len(conf) else None,
               "seconds": round(time.time() - t0, 1), "file": str(dst)}
    print(json.dumps(metrics, indent=2))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
