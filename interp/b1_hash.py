"""B1, B2 and B4 (ported from Ananda's pre-event bench, pgdm/nef, configs/b1_hash.yaml, b2_hash_*.yaml) on the real 5 km grid,
for the Interpolator.

B2 (--frozen geoclip | satclip-l10 | satclip-l40): B1's hash features concatenated with LayerNorm + Linear(D -> 256) of a
frozen pretrained location encoder (interp/pretrained.py, weights in $DATA_DIR/weights), then the same ResMLP. The frozen
embeddings of all 5 km points are computed once (float16 on the GPU); the exported ONNX contains the frozen encoder.

B4 (--model fourier, pgdm/nef configs/b4_*.yaml): Fourier features of the unit-sphere point in 5 bands, wavelength
20000 -> 10 km (log-uniform per band, random direction, --per-band frequencies each; sin and cos) -> class network:
--mlp resmlp (B4: ResMLP 512 x 4), siren (B4-S: plain SIREN 512 x 4), resiren_avg (B4-RC: Climplicit ReSIREN 1024 x 12).
The bands stop at the 10 km Nyquist limit of the 5 km labels, so B4 is smooth by construction.

Model: (lon, lat) -> unit vector u -> 3D multiresolution hash grid on u * R in km (12 levels, cells geometric from 2000 km to
5 km, 2^20 entries x 4 features per level, 8 corners, trilinear) -> pre-norm residual MLP (width 256, 3 blocks, GELU) -> 11.
Training: AdamW (MLP lr 2e-3, weight decay 1e-4 on matrices; hash table lr 1e-2, no decay, eps 1e-15), warm-up 2 %, cosine to
1 %. A random 10 % of the 5 km points (seed 0) is held out as val5. Checkpoint selection on val5 only, among steps that fit
>= MIN_FIT of train5 (as in pgdm/nef): best (val5 OA), best_ba (val5 balanced accuracy); best_any = val5 OA over all steps.
The 2,655-point test file is only monitored, never used for selection. Exports the `best` checkpoint (or best_any) to ONNX.

Run: python -m interp.b1_hash [--log2t 20] [--steps 30000]
Outputs in $OUT_DIR: best.pt / best_ba.pt / best_any.pt / last.pt, model.onnx, submission.zip, curve.csv, metrics.json.
"""

import argparse
import copy
import json
import math
import os
import time
import zipfile
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from interp.pretrained import load_frozen
from overfit.baseline import load
from overfit.train import strip

EARTH_R_KM = 6371.0
KM_PER_DEG = EARTH_R_KM * math.pi / 180
PRIMES = (1, 2654435761, 805459861)
K = 11


def lonlat_to_unit(coords):
    r = coords * (math.pi / 180)  # plain multiply instead of deg2rad: exports cleanly
    lon, lat = r[:, 0], r[:, 1]
    return torch.stack((lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin()), dim=1)


def jitter(coords, std_km):
    """Move each (lon, lat) point by isotropic Gaussian noise of std_km km (as Andrea's overfit/smooth.py, idea I9):
    training on these points makes the network learn a Gaussian vote of the nearby labels. Longitude wraps."""
    if std_km <= 0:
        return coords
    east, north = torch.randn_like(coords).unbind(1)
    lon, lat = coords[:, 0], coords[:, 1]
    c = (lat * (math.pi / 180)).cos().clamp(min=0.02)
    lon = lon + std_km * east / (KM_PER_DEG * c)
    lon = lon - 360 * ((lon + 180) / 360).floor()
    lat = (lat + std_km * north / KM_PER_DEG).clamp(-90, 90)
    return torch.stack((lon, lat), 1)


class HashGrid3D(nn.Module):
    """As pgdm/nef model/encoders.py HashGrid3D (one table for all levels, dense levels where they fit)."""

    def __init__(self, levels=12, log2_t=20, features=4, coarsest_km=2000.0, finest_km=5.0, init=1e-4):
        super().__init__()
        self.levels, self.features, self.T, self.R = levels, features, 2**log2_t, EARTH_R_KM
        g = (finest_km / coarsest_km) ** (1.0 / max(levels - 1, 1))
        self.cell_km = [coarsest_km * g**l for l in range(levels)]
        self.res = [int(math.ceil(2 * self.R / c)) for c in self.cell_km]
        self.dense = [(r + 1) ** 3 <= self.T for r in self.res]
        sizes = [(r + 1) ** 3 if d else self.T for r, d in zip(self.res, self.dense)]
        self.offsets = [0]
        for s in sizes[:-1]:
            self.offsets.append(self.offsets[-1] + s)
        self.table = nn.Parameter(torch.empty(sum(sizes), features).uniform_(-init, init))
        self.out_dim = levels * features

    def forward(self, u):
        q = u * self.R + self.R  # km in [0, 2R]
        out = []
        for l, r in enumerate(self.res):
            p = q / (2 * self.R) * r
            p0 = torch.floor(p)
            w = p - p0
            i0 = p0.long().clamp(0, r - 1)
            corners, wts = [], []
            for dx in (0, 1):
                for dy in (0, 1):
                    for dz in (0, 1):
                        ix, iy, iz = i0[:, 0] + dx, i0[:, 1] + dy, i0[:, 2] + dz
                        if self.dense[l]:
                            idx = ix + (r + 1) * (iy + (r + 1) * iz)
                        else:
                            idx = torch.bitwise_xor(torch.bitwise_xor(ix * PRIMES[0], iy * PRIMES[1]), iz * PRIMES[2]) & (self.T - 1)
                        corners.append(idx + self.offsets[l])
                        wx = w[:, 0] if dx else 1 - w[:, 0]
                        wy = w[:, 1] if dy else 1 - w[:, 1]
                        wz = w[:, 2] if dz else 1 - w[:, 2]
                        wts.append(wx * wy * wz)
            f = self.table[torch.stack(corners, 1)]  # (N, 8, F): one Gather per level
            out.append((f * torch.stack(wts, 1).unsqueeze(-1)).sum(1))
        return torch.cat(out, 1)


FOURIER_BANDS = [[20000.0, 2500.0], [2500.0, 600.0], [600.0, 150.0], [150.0, 40.0], [40.0, 10.0]]


class FourierBands(nn.Module):
    """As pgdm/nef FourierBands: per band, sin / cos(2 pi b . u), |b| = R / lambda, lambda log-uniform, random direction."""

    def __init__(self, bands, per_band, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        bs = []
        for lmax, lmin in bands:
            lam = torch.exp(torch.empty(per_band).uniform_(math.log(lmin), math.log(lmax), generator=g))
            d = torch.randn(per_band, 3, generator=g)
            bs.append(d / d.norm(dim=1, keepdim=True) * (EARTH_R_KM / lam).unsqueeze(1))
        self.register_buffer("B", torch.cat(bs) * (2 * math.pi))  # 2 pi folded in
        self.out_dim = 2 * len(bands) * per_band

    def forward(self, u):
        a = u @ self.B.T
        return torch.cat((torch.sin(a), torch.cos(a)), 1)


class SineLayer(nn.Module):
    """sin(w0 (W x + b)); SIREN hidden-layer init W ~ U(+-sqrt(6 / in) / w0), b = 0 (pgdm/nef)."""

    def __init__(self, n_in, n_out, w0=1.0):
        super().__init__()
        self.w0, self.linear = w0, nn.Linear(n_in, n_out)
        with torch.no_grad():
            b = math.sqrt(6.0 / n_in) / w0
            self.linear.weight.uniform_(-b, b)
            self.linear.bias.zero_()

    def forward(self, x):
        return torch.sin(self.w0 * self.linear(x))


class SIREN(nn.Module):
    """B4-S: plain SIREN, first sine layer + `depth` hidden sine layers, linear head with the SIREN init."""

    def __init__(self, n_in, width, depth, n_out, w0=1.0):
        super().__init__()
        self.first = SineLayer(n_in, width, w0)
        self.hidden = nn.Sequential(*[SineLayer(width, width, w0) for _ in range(depth)])
        self.out = nn.Linear(width, n_out)
        with torch.no_grad():
            b = math.sqrt(6.0 / width) / w0
            self.out.weight.uniform_(-b, b)
            self.out.bias.zero_()

    def forward(self, x):
        return self.out(self.hidden(self.first(x)))


class AvgSineLayer(nn.Module):
    """Climplicit ReSIREN layer: z = (W x + b [+ z_prev]) / 2, returns (sin(w0 z), z); W, b ~ U(+-sqrt(6 / in) / w0)."""

    def __init__(self, n_in, n_out, w0=1.0):
        super().__init__()
        self.w0, self.linear = w0, nn.Linear(n_in, n_out)
        with torch.no_grad():
            b = math.sqrt(6.0 / n_in) / w0
            self.linear.weight.uniform_(-b, b)
            self.linear.bias.uniform_(-b, b)

    def forward(self, x, z_prev=None):
        z = self.linear(x)
        if z_prev is not None:
            z = (z + z_prev) / 2.0
        return torch.sin(self.w0 * z), z


class ReSIRENAvg(nn.Module):
    """B4-RC: Climplicit-style residual SIREN (skip on the averaged pre-activation), linear head with the same init."""

    def __init__(self, n_in, width, depth, n_out, w0=1.0):
        super().__init__()
        self.first = AvgSineLayer(n_in, width, w0)
        self.blocks = nn.ModuleList([AvgSineLayer(width, width, w0) for _ in range(depth)])
        self.out = nn.Linear(width, n_out)
        with torch.no_grad():
            b = math.sqrt(6.0 / width) / w0
            self.out.weight.uniform_(-b, b)
            self.out.bias.uniform_(-b, b)

    def forward(self, x):
        h, z = self.first(x)
        for blk in self.blocks:
            h, z = blk(h, z)
        return self.out(h)


class ResBlock(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, w), nn.GELU(), nn.Linear(w, w))

    def forward(self, x):
        return x + self.net(x)


class ResMLP(nn.Module):
    def __init__(self, n_in, width, depth, n_out):
        super().__init__()
        self.inp = nn.Linear(n_in, width)
        self.blocks = nn.Sequential(*[ResBlock(width) for _ in range(depth)])
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, n_out))

    def forward(self, x):
        return self.out(self.blocks(self.inp(x)))


class B1(nn.Module):
    """B1 (frozen None) or B2 (frozen = a pretrained encoder, kept frozen and in eval mode)."""

    def __init__(self, a, frozen=None):
        super().__init__()
        self.enc = HashGrid3D(a.levels, a.log2t, a.feats, a.coarsest_km, a.finest_km)
        self.frozen = frozen
        n_in = self.enc.out_dim
        if frozen is not None:
            self.fproj = nn.Sequential(nn.LayerNorm(frozen.out_dim), nn.Linear(frozen.out_dim, a.proj))
            n_in += a.proj
        self.net = ResMLP(n_in, a.width, a.depth, K)

    def train(self, mode=True):
        super().train(mode)
        if self.frozen is not None:
            self.frozen.eval()
        return self

    def forward(self, coords, emb=None):
        h = self.enc(lonlat_to_unit(coords))
        if self.frozen is None:
            return self.net(h)
        if emb is None:
            emb = self.frozen(coords)
        return self.net(torch.cat((h, self.fproj(emb.float())), 1))


class B4(nn.Module):
    """Fourier bands on the unit sphere -> ResMLP / SIREN / Climplicit ReSIREN."""

    def __init__(self, a):
        super().__init__()
        self.enc = FourierBands(FOURIER_BANDS, a.per_band, a.seed)
        mlp = getattr(a, "mlp", "resmlp")
        if mlp == "siren":
            self.net = SIREN(self.enc.out_dim, a.width, a.depth, K, a.w0)
        elif mlp == "resiren_avg":
            self.net = ReSIRENAvg(self.enc.out_dim, a.width, a.depth, K, a.w0)
        else:
            self.net = ResMLP(self.enc.out_dim, a.width, a.depth, K)
        self.frozen = None

    def forward(self, coords, emb=None):
        return self.net(self.enc(lonlat_to_unit(coords)))


def build(a, frozen=None):
    """The model a run's args describe (old runs without --model are hash grids)."""
    return B4(a) if getattr(a, "model", "hash") == "fourier" else B1(a, frozen)


@torch.inference_mode()
def embed(frozen, x, chunk=2**16):
    return torch.cat([frozen(c).half() for c in x.split(chunk)])


@torch.inference_mode()
def predict(model, x, emb=None, chunk=2**18):
    model.eval()
    ems = [None] * len(x.split(chunk)) if emb is None else emb.split(chunk)
    p = torch.cat([model(c, e).argmax(1) for c, e in zip(x.split(chunk), ems)])
    model.train()
    return p


def scores(y, p):
    """Overall accuracy and balanced accuracy (mean recall over the classes present in y)."""
    oa = (p == y).float().mean().item()
    n = torch.bincount(y, minlength=K)
    hit = torch.bincount(y[p == y], minlength=K)
    present = n > 0
    ba = (hit[present].float() / n[present].float()).mean().item()
    return oa, ba


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["hash", "fourier"], default="hash", help="hash = B1 / B2, fourier = B4")
    ap.add_argument("--mlp", choices=["resmlp", "siren", "resiren_avg"], default="resmlp", help="B4 class network")
    ap.add_argument("--per-band", type=int, default=256, help="B4: frequencies per Fourier band (5 bands)")
    ap.add_argument("--w0", type=float, default=1.0, help="B4 SIREN w0")
    ap.add_argument("--levels", type=int, default=12)
    ap.add_argument("--log2t", type=int, default=20)
    ap.add_argument("--feats", type=int, default=4)
    ap.add_argument("--coarsest-km", type=float, default=2000.0)
    ap.add_argument("--finest-km", type=float, default=5.0)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--frozen", choices=["none", "geoclip", "satclip-l10", "satclip-l40"], default="none")
    ap.add_argument("--proj", type=int, default=256, help="B2: frozen embedding -> LayerNorm + Linear(D -> proj)")
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=65536)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--lr-table", type=float, default=1e-2)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--warmup-frac", type=float, default=0.02)
    ap.add_argument("--min-lr-ratio", type=float, default=0.01)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--min-fit", type=float, default=0.99)
    ap.add_argument("--jitter-km", type=float, default=0.0, help="training points moved by Gaussian noise of this std (km)")
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--stop-at", type=int, default=0,
                    help="stop after this step (schedule still spans --steps) and export it: the final all-points "
                         "retrain of an early-stopped run (--val-frac 0 --stop-at <its best step>)")
    ap.add_argument("--patience", type=int, default=0,
                    help="early stopping: stop after this many evaluations without a new best val5 OA (0 = off)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train-file", default="worldcover_train.parquet")
    ap.add_argument("--test-file", default="worldcover_test.parquet")
    a = ap.parse_args()
    assert a.val_frac > 0 or a.stop_at > 0, "--val-frac 0 (train on all points) needs --stop-at"

    data = Path(os.environ.get("DATA_DIR", "data"))
    out = Path(os.environ.get("OUT_DIR", "outputs"))
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed)

    x, y = (t.to(dev) for t in load(data / a.train_file))
    tx, ty = (t.to(dev) for t in load(data / a.test_file))
    perm = torch.randperm(len(y), generator=torch.Generator().manual_seed(0)).to(dev)
    n_val = int(a.val_frac * len(y))
    vi, ti = perm[:n_val], perm[n_val:]
    xtr, ytr, xva, yva = x[ti], y[ti], x[vi], y[vi]
    print(f"train5 {len(ytr):,}  val5 {len(yva):,}  test {len(ty):,}", flush=True)

    frozen = None if a.frozen == "none" else load_frozen(a.frozen, data / "weights")
    model = build(a, frozen).to(dev)
    n_par = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    enc_info = (f"levels cell km {[round(c, 1) for c in model.enc.cell_km]}; dense {sum(model.enc.dense)}"
                if a.model == "hash" else f"fourier features {model.enc.out_dim}, class net {a.mlp} {a.width} x {a.depth}")
    print(f"trainable parameters {n_par:,}; frozen {a.frozen} {n_frozen:,}; {enc_info}", flush=True)
    etr = eva = e_all = None
    if frozen is not None:
        t1 = time.time()
        e_all = embed(frozen, x)
        etr, eva = e_all[ti], e_all[vi]
        print(f"frozen embeddings {tuple(e_all.shape)} in {time.time() - t1:.0f}s, "
              f"std {e_all.float().std().item():.3f}, finite {bool(torch.isfinite(e_all).all())}", flush=True)
    table, decay, other = [], [], []
    for n, p in model.named_parameters():
        if p.requires_grad:
            (table if n.endswith("enc.table") else decay if p.dim() == 2 else other).append(p)
    groups = [dict(params=decay, lr=a.lr, weight_decay=a.weight_decay), dict(params=other, lr=a.lr, weight_decay=0.0),
              dict(params=table, lr=a.lr_table, weight_decay=0.0, eps=1e-15)]
    groups = [g for g in groups if g["params"]]
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.99))
    warm = max(1, int(a.warmup_frac * a.steps))

    def factor(s):
        if s < warm:
            return (s + 1) / warm
        t = (s - warm) / max(1, a.steps - warm)
        return a.min_lr_ratio + (1 - a.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * t))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, factor)
    best = dict(best=-1.0, best_ba=-1.0, best_any=-1.0)
    since_best = 0
    info, log, t0 = {}, [], time.time()
    curve = open(out / "curve.csv", "w")
    curve.write("step,loss,train5_OA,val5_OA,val5_BA,test_OA,test_BA,sec\n")
    for step in range(1, a.steps + 1):
        idx = torch.randint(0, len(ytr), (a.batch,), device=dev)
        xb = jitter(xtr[idx], a.jitter_km)
        eb = None if etr is None else (etr[idx] if a.jitter_km <= 0 else None)  # jittered points: frozen encoder live
        loss = F.cross_entropy(model(xb, eb), ytr[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % a.eval_every == 0 or step == a.steps:
            tr_oa, _ = scores(ytr, predict(model, xtr, etr))
            va_oa, va_ba = scores(yva, predict(model, xva, eva)) if len(yva) else (float("nan"), float("nan"))
            te_oa, te_ba = scores(ty, predict(model, tx))  # test: frozen encoder run live (as in the ONNX)
            row = dict(step=step, loss=round(loss.item(), 5), train5_OA=round(tr_oa, 5), val5_OA=round(va_oa, 5),
                       val5_BA=round(va_ba, 5), test_OA=round(te_oa, 5), test_BA=round(te_ba, 5), sec=round(time.time() - t0))
            curve.write(",".join(str(v) for v in row.values()) + "\n")
            curve.flush()
            fit = tr_oa >= a.min_fit
            tags = []
            for name, val, ok in (("best", va_oa, fit), ("best_ba", va_ba, fit), ("best_any", va_oa, True)):
                if ok and val > best[name]:
                    best[name] = val
                    tags.append(name)
                    info[name] = row
                    torch.save(model.state_dict(), out / f"{name}.pt")
            log.append(row)
            print(row, ("* " + ", ".join(tags)) if tags else "", flush=True)
            since_best = 0 if "best_any" in tags else since_best + 1
            if a.patience and since_best >= a.patience:
                print(f"early stop at step {step}: no new best val5 OA for {a.patience} evaluations", flush=True)
                break
        if a.stop_at and step >= a.stop_at:
            if not log or log[-1]["step"] != step:
                te_oa, te_ba = scores(ty, predict(model, tx))
                log.append(dict(step=step, loss=round(loss.item(), 5), test_OA=round(te_oa, 5), test_BA=round(te_ba, 5),
                                sec=round(time.time() - t0)))
            print(f"stop at step {step} (--stop-at)", flush=True)
            break
    torch.save(model.state_dict(), out / "last.pt")
    info["last"] = log[-1]
    if a.stop_at:  # the fixed stop step is the exported model
        torch.save(model.state_dict(), out / "best.pt")
        info["best"] = log[-1]

    pick = "best" if (out / "best.pt").exists() else "best_any"
    model.load_state_dict(torch.load(out / f"{pick}.pt"))
    model.eval()
    e = int((predict(model, x, e_all) != y).sum())
    cpu = copy.deepcopy(model).cpu().eval()
    torch.onnx.export(
        cpu, (torch.zeros(2, 2),), input_names=["coords"], output_names=["logits"],
        dynamic_shapes=({0: torch.export.Dim("batch", min=1)},), dynamo=True,
    ).save(out / "model.onnx")
    (out / "model.onnx.data").unlink(missing_ok=True)
    strip(out / "model.onnx")
    with zipfile.ZipFile(out / "submission.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        z.write(out / "model.onnx", arcname="model.onnx")

    zip_mb = (out / "submission.zip").stat().st_size / 1e6
    metrics = {
        "run_id": os.environ.get("RUN_ID"), "args": vars(a), "parameters": n_par, "frozen_parameters": n_frozen, "exported": pick,
        "checkpoints": info, "errors_5km_all": e, "zip_mb": zip_mb, "score_S": zip_mb + e**2,
        "acc_test_2655": info[pick]["test_OA"], "stopped_at": log[-1]["step"], "train_seconds": round(time.time() - t0, 1), "log": log,
    }
    print(json.dumps({k: v for k, v in metrics.items() if k != "log"}, indent=2))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
