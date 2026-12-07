"""Label random points with the teacher (idea X2).

The organizers asked us (7 Dec) not to place synthetic labels on the hidden 1 km test coordinates, so the
points here are random: uniform on the sphere, kept where a public 5 km training point is within ~25-50 km
and AlphaEarth has data. The student (interp_andrea.sat_student) trains on them.

Run: python -m interp_andrea.sat_label --teacher <run out dir> --tag r5a [--bands 200 --per-band 20000000] [--part 0 --parts 24]
Writes $DATA_DIR/aef/rand_<tag>_part<k>of<n>.npz: lon, lat (float32 degrees), label (uint8, class index 0-10),
conf (uint8, top probability * 255), top (uint8 [n, 4]: best class, second class, their probabilities * 255),
in random order.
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


MASK_NSIDE = 256  # ~23 km cells


def land_mask(data, hp):
    """Coarse cells (HEALPix nside 256) that hold a public 5 km training point, plus their neighbours."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    t = pq.read_table(data / "worldcover_train.parquet", columns=["geometry"])
    lon, lat = pc.struct_field(t["geometry"], "x").to_numpy(), pc.struct_field(t["geometry"], "y").to_numpy()
    cells = np.unique(hp.ang2pix(MASK_NSIDE, lon, lat, lonlat=True))
    mask = np.zeros(12 * MASK_NSIDE**2, bool)
    mask[cells] = True
    nb = hp.get_all_neighbours(MASK_NSIDE, cells).ravel()
    mask[nb[nb >= 0]] = True
    return mask


def main():
    import healpy as hp

    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True, nargs="+", help="run out dir(s) with teacher.pt; several = average their probabilities")
    ap.add_argument("--tag", required=True, help="name for this label set: files are rand_<tag>_part<k>of<n>.npz")
    ap.add_argument("--bands", type=int, default=200, help="latitude bands (equal area); parts share them")
    ap.add_argument("--per-band", type=int, default=20_000_000, help="random candidates per band, before the land mask")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--year", type=int, default=2021)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--lat-min", type=float, default=-60.0)
    ap.add_argument("--lat-max", type=float, default=83.0)
    ap.add_argument("--limit-chunks", type=int, default=0)
    ap.add_argument("--force", action="store_true", help="redo a part that exists or that another job claimed")
    args = ap.parse_args()
    data = Path(os.environ.get("DATA_DIR", "data"))
    out = Path(os.environ.get("OUT_DIR", "outputs"))
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dst = data / "aef" / f"rand_{args.tag}_part{args.part}of{args.parts}.npz"
    claim = dst.with_suffix(".claim")
    if not args.force and (dst.exists() or claim.exists()):  # several jobs share the parts
        print(f"{dst.name}: done or claimed by another job, skipping", flush=True)
        return
    claim.write_text(os.environ.get("RUN_ID", "?"))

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

    # Random points, uniform on the sphere, kept where land is near (mask from the public 5 km points).
    # One latitude band at a time, so each chunk reads only the files of that band.
    mask = land_mask(data, hp)
    z0, z1 = np.sin(np.radians(args.lat_min)), np.sin(np.radians(args.lat_max))
    edges = np.linspace(z1, z0, args.bands + 1)  # north to south, equal areas
    mine = np.arange(args.bands)[args.part::args.parts]
    if args.limit_chunks:
        mine = mine[:args.limit_chunks]
    print(f"{args.bands} latitude bands, this part {len(mine)}, {args.per_band:,} random candidates per band", flush=True)

    lon_all, lat_all, label_all, conf_all, top_all, t0 = [], [], [], [], [], time.time()
    for k, b in enumerate(mine):
        tb = time.time()
        rng = np.random.default_rng([args.seed, int(b)])
        lat = np.degrees(np.arcsin(rng.uniform(edges[b + 1], edges[b], args.per_band)))
        lon = rng.uniform(-180.0, 180.0, args.per_band)
        near_land = mask[hp.ang2pix(MASK_NSIDE, lon, lat, lonlat=True)]
        lon, lat = lon[near_land], lat[near_land]
        fv = {key: sat_sample.features(lon, lat, r, args.workers, log=lambda *x, **y: None, passes=1) for key, r in roots.items()}
        valid = np.all([v for _, v in fv.values()], axis=0)
        idx = np.nonzero(valid)[0]
        tf = time.time()
        if len(idx):
            with torch.inference_mode():
                ft = {key: torch.from_numpy(f[idx]).to(dev) for key, (f, _) in fv.items()}
                c = torch.from_numpy(np.column_stack((lon[idx], lat[idx])).astype("float32")).to(dev)
                ok = torch.ones(len(c), dtype=torch.bool, device=dev)
                e = None if prior is None else torch.cat([prior(q).log_softmax(1) for q in c.split(2**18)])
                p = sum(probs(m, torch.cat([ft[key] for key in s], dim=1), ok, c, e) for (m, _), s in zip(teachers, sets))
                pv, pi = (p / len(teachers)).topk(2, dim=1)
                conf, lab = pv[:, 0], pi[:, 0]
                top = torch.stack((pi[:, 0].float(), pi[:, 1].float(), (pv[:, 0] * 255).round(), (pv[:, 1] * 255).round()), dim=1)
            lon_all.append(lon[idx].astype(np.float32))
            lat_all.append(lat[idx].astype(np.float32))
            label_all.append(lab.cpu().numpy().astype(np.uint8))
            conf_all.append((conf * 255).round().cpu().numpy().astype(np.uint8))
            top_all.append(top.cpu().numpy().astype(np.uint8))
        n = sum(len(x) for x in label_all)
        print(f"band {k + 1}/{len(mine)}: {len(idx):,} of {len(lon):,} near-land points have data; total {n:,}; {time.time() - t0:.0f} s "
              f"(features {tf - tb:.0f} s, teacher {time.time() - tf:.0f} s)", flush=True)

    cat = lambda xs, t: np.concatenate(xs) if xs else np.zeros(0, t)
    lon, lat, label, conf = cat(lon_all, np.float32), cat(lat_all, np.float32), cat(label_all, np.uint8), cat(conf_all, np.uint8)
    top = np.concatenate(top_all) if top_all else np.zeros((0, 4), np.uint8)
    order = np.random.default_rng([args.seed, args.part, 7]).permutation(len(label))  # mix the bands
    tmp = dst.with_suffix(".tmp.npz")
    np.savez(tmp, lon=lon[order], lat=lat[order], label=label[order], conf=conf[order], top=top[order])
    tmp.rename(dst)
    claim.unlink(missing_ok=True)
    metrics = {"run_id": os.environ.get("RUN_ID"), "args": vars(args), "labelled_points": int(len(label)),
               "class_counts": np.bincount(label, minlength=11).tolist(), "mean_conf": float(conf.mean() / 255) if len(conf) else None,
               "seconds": round(time.time() - t0, 1), "file": str(dst)}
    print(json.dumps(metrics, indent=2))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
