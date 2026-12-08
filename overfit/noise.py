"""Land cover hidden in noise (ideas O32): a model with no trained weight, only one stored bit per weight.

Every weight (hash-grid tables and MLP) is +1 or -1 from a fixed integer formula that the ONNX graph
computes itself, so the weights cost 0 bytes. The file stores one bit per weight: keep it, or set it to 0.
Training moves a score per weight; the bit is `score > 0` (straight-through estimator).
The MLP has no biases, so the learned per-layer gains only scale the logits and are not stored.

Train on this PC (Apple GPU or CUDA):
    python -m overfit.noise --out runs/<RUN_ID> --minutes 35
"""

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import onnx
import torch
import torch.nn.functional as F
from onnx import helper, numpy_helper
from torch import nn

from overfit.baseline import load
from overfit.models import PRIMES, HashGrid
from overfit.rezip import write_zip
from overfit.train import strip

P, A1, B1, B2, A2, B3, SEED_STEP = 2**31 - 1, 1103515245, 12345, 1013904223, 1664525, 22695477, 7919


def noise_sign(n, seed):
    """+1 / -1 for weight 0..n-1. Exact int64 arithmetic (no overflow below 2^25 weights), the same in ONNX."""
    assert n < 2**31
    h = (np.arange(n, dtype=np.int64) * A1 + (B1 + SEED_STEP * seed)) % P
    h = (h * h + B2) % P
    h = (h * A2 + B3) % P
    return (1 - 2 * ((h // 4096) % 2)).astype(np.float32)


class Masked(nn.Module):
    """One weight tensor: sign from the formula, bit from a trained score."""

    def __init__(self, shape, seed, gen):
        super().__init__()
        self.seed = seed
        self.register_buffer("sign", torch.from_numpy(noise_sign(shape[0] * shape[1], seed)).view(shape))
        self.score = nn.Parameter((torch.rand(shape, generator=gen) * 2 - 1) * 0.05)

    def forward(self):
        m = (self.score > 0).float()
        return self.sign * (m + self.score - self.score.detach())

    def lookup(self, idx):
        """Rows for a batch only, with sparse gradients: the cost does not grow with the table."""
        s = F.embedding(idx, self.score, sparse=True)
        return F.embedding(idx, self.sign) * ((s > 0).float() + s - s.detach())

    def bits(self):
        return self.score.detach() > 0


def encode(g, coords, tables):
    """HashGrid.forward (overfit.models) with the tables passed in."""
    u, v = (coords[:, 0] + 180) / 360, (coords[:, 1] + 90) / 180
    out = []
    for r, size, dense, table in zip(g.res, g.size, g.dense, tables):
        x, y = u * (2 * r), v * r
        x0, y0 = x.floor(), y.floor()
        fx, fy = (x - x0)[:, None], (y - y0)[:, None]
        xi, yi = x0.long(), y0.long().clamp(0, r - 1)
        cx = (torch.stack((xi, xi + 1, xi, xi + 1), dim=1)) % (2 * r)
        cy = torch.stack((yi, yi, yi + 1, yi + 1), dim=1)
        idx = cy * (2 * r) + cx if dense else (cx * PRIMES[0] + cy * PRIMES[1]) % size
        w = torch.cat(((1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy), dim=1)
        out.append((w[:, :, None] * table.lookup(idx)).sum(1))
    return torch.cat(out, dim=1)


class NoiseNet(nn.Module):
    def __init__(self, a):
        super().__init__()
        gen = torch.Generator().manual_seed(a.seed)
        self.grid = HashGrid(a.levels, a.feats, a.log2t, a.base, a.finest)
        self.grid.tables = nn.ParameterList()  # not used: the tables are Masked
        self.tabs = nn.ModuleList(Masked((s, a.feats), k, gen) for k, s in enumerate(self.grid.size))
        dims = [a.levels * a.feats + 1] + [a.width] * a.depth + [11]
        self.lins = nn.ModuleList(Masked((dims[i], dims[i + 1]), 100 + i, gen) for i in range(len(dims) - 1))
        self.consts = [1 / math.sqrt(0.5 * d) for d in dims[:-1]]
        self.gain = nn.Parameter(torch.zeros(len(dims) - 1))  # training aid only, not stored

    def forward(self, coords):
        h = encode(self.grid, coords, self.tabs)
        h = torch.cat((h, torch.ones_like(h[:, :1])), dim=1)
        for i, (lin, c) in enumerate(zip(self.lins, self.consts)):
            h = (h @ lin()) * (c * self.gain[i].exp())
            if i < len(self.lins) - 1:
                h = torch.relu(h)
        return h


class ExportNet(nn.Module):
    """The same function with plain weight tensors in {-1, 0, +1} (replaced by the formula after export)."""

    def __init__(self, net, a):
        super().__init__()
        self.grid = HashGrid(a.levels, a.feats, a.log2t, a.base, a.finest)
        for p, t in zip(self.grid.tables, net.tabs):
            p.data = (t.sign * t.bits()).float().cpu()
        self.ws = nn.ParameterList(nn.Parameter((m.sign * m.bits()).float().cpu()) for m in net.lins)
        self.consts = net.consts

    def forward(self, coords):
        h = self.grid(coords)
        h = torch.cat((h, torch.ones_like(h[:, :1])), dim=1)
        for i, (w, c) in enumerate(zip(self.ws, self.consts)):
            h = (h @ w) * c
            if i < len(self.ws) - 1:
                h = torch.relu(h)
        return h


def to_formula(path, masked):
    """Replace each stored weight tensor in the ONNX by: sign formula (computed in the graph) x packed bits."""
    m = onnx.load(path)
    g = m.graph
    inits = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    consts = {"nz_0": 0, "nz_1": 1, "nz_2": 2, "nz_4096": 4096, "nz_P": P, "nz_A1": A1, "nz_A2": A2, "nz_B2": B2, "nz_B3": B3}
    new_init = [numpy_helper.from_array(np.array(v, dtype=np.int64), k) for k, v in consts.items()]
    new_init.append(numpy_helper.from_array(2 ** np.arange(8, dtype=np.int64), "nz_pow2"))
    new_init.append(numpy_helper.from_array(np.array([-1], dtype=np.int64), "nz_flat"))
    new_init.append(numpy_helper.from_array(np.array([1], dtype=np.int64), "nz_ax1"))
    nodes, done = [], set()
    for k, t in enumerate(masked):
        want = (t.sign * t.bits()).float().cpu().numpy()
        name = next(n for n, v in inits.items() if n not in done and v.shape == want.shape and np.array_equal(v, want))
        done.add(name)
        n, p = want.size, f"nz{k}_"
        bits = np.packbits(t.bits().cpu().numpy().reshape(-1), bitorder="little")
        new_init += [
            numpy_helper.from_array(bits, p + "bits"),
            numpy_helper.from_array(np.array(n, dtype=np.int64), p + "n"),
            numpy_helper.from_array(np.array(B1 + SEED_STEP * t.seed, dtype=np.int64), p + "b1"),
            numpy_helper.from_array(np.array(want.shape, dtype=np.int64), p + "shape"),
        ]

        def op(kind, ins, out, **kw):
            nodes.append(helper.make_node(kind, ins, [p + out], **kw))
            return p + out

        h = op("Range", ["nz_0", p + "n", "nz_1"], "i")
        h = op("Mod", [op("Add", [op("Mul", [h, "nz_A1"], "m1"), p + "b1"], "a1"), "nz_P"], "h1")
        h = op("Mod", [op("Add", [op("Mul", [h, h], "m2"), "nz_B2"], "a2"), "nz_P"], "h2")
        h = op("Mod", [op("Add", [op("Mul", [h, "nz_A2"], "m3"), "nz_B3"], "a3"), "nz_P"], "h3")
        sign = op("Sub", ["nz_1", op("Mul", ["nz_2", op("Mod", [op("Div", [h, "nz_4096"], "d"), "nz_2"], "bit")], "tw")], "sign")
        by = op("Unsqueeze", [op("Cast", [p + "bits"], "b64", to=onnx.TensorProto.INT64), "nz_ax1"], "bu")
        keep = op("Reshape", [op("Mod", [op("Div", [by, "nz_pow2"], "bd"), "nz_2"], "bm"), "nz_flat"], "keep")
        w = op("Cast", [op("Mul", [sign, keep], "sk"), ], "f", to=onnx.TensorProto.FLOAT)
        nodes.append(helper.make_node("Reshape", [w, p + "shape"], [name]))
    kept = [i for i in g.initializer if i.name not in done]
    del g.initializer[:]
    g.initializer.extend(kept + new_init)
    old = list(g.node)
    del g.node[:]
    g.node.extend(nodes + old)
    onnx.checker.check_model(m)
    onnx.save(m, path)


@torch.inference_mode()
def hard_pool(model, x, y, margin, chunk=2**19):
    """Indices of the points that are wrong or right by less than `margin` (logit of the label minus the best other)."""
    out = []
    for i in range(0, len(y), chunk):
        l, t = model(x[i:i + chunk]), y[i:i + chunk, None]
        m = l.gather(1, t)[:, 0] - l.scatter(1, t, -1e30).max(1).values
        out.append(i + torch.nonzero(m < margin)[:, 0])
    return torch.cat(out)


@torch.inference_mode()
def errors(model, x, y, chunk=2**19):
    return sum(int((model(a).argmax(1) != b).sum()) for a, b in zip(x.split(chunk), y.split(chunk)))


def export(net, a, out, x, y):
    ex = ExportNet(net, a).eval()
    torch.onnx.export(
        ex, (torch.zeros(2, 2),), input_names=["coords"], output_names=["logits"],
        dynamic_shapes=({0: torch.export.Dim("batch", min=1)},), dynamo=True,
    ).save(out / "model.onnx")
    (out / "model.onnx.data").unlink(missing_ok=True)
    strip(out / "model.onnx")
    plain_mb = (out / "model.onnx").stat().st_size / 1e6
    to_formula(out / "model.onnx", list(net.tabs) + list(net.lins))
    write_zip(out / "submission.zip", out / "model.onnx")
    sizes = {"onnx_mb": (out / "model.onnx").stat().st_size / 1e6, "onnx_mb_if_weights_were_stored": plain_mb,
             "zip_mb": (out / "submission.zip").stat().st_size / 1e6}
    try:
        import onnxruntime as ort
    except ImportError:  # no onnxruntime on MARVIN: check the file on the PC (scripts/score.py)
        return sizes
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(out / "model.onnx"), so, providers=["CPUExecutionProvider"])
    xc, yc = x.cpu().numpy(), y.cpu().numpy()
    t0, e = time.time(), 0
    for i in range(0, len(xc), 8192):
        e += int((sess.run(None, {"coords": xc[i:i + 8192]})[0].argmax(1) != yc[i:i + 8192]).sum())
    with torch.inference_mode():
        same = float((torch.from_numpy(sess.run(None, {"coords": xc[:8192]})[0]) - ex(x[:8192].cpu())).abs().max())
    return {"errors_5km_onnx": e, "acc_5km_onnx": 1 - e / len(yc), "onnx_seconds_1thread": round(time.time() - t0, 1),
            "max_logit_diff_onnx_vs_torch": same, **sizes}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.environ.get("OUT_DIR", "outputs"))
    ap.add_argument("--minutes", type=float, default=35, help="training time; the rates decay to 0 over it")
    ap.add_argument("--levels", type=int, default=12)
    ap.add_argument("--feats", type=int, default=8)
    ap.add_argument("--log2t", type=int, default=18)
    ap.add_argument("--base", type=int, default=16)
    ap.add_argument("--finest", type=int, default=8192)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--batch", type=int, default=2**16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default=os.environ.get("DATA_DIR", "data"))
    ap.add_argument("--drift", type=float, default=0.0,
                    help="fewer bits on: every step lowers every score by drift x rate, so a bit stays on only if the data keeps pulling it up")
    ap.add_argument("--on-start", type=float, default=0.5, help="share of bits that are on at the start")
    ap.add_argument("--hard-from", type=float, default=1.0, help="from this share of the time on, part of each batch is the points still wrong or nearly wrong; 1 = off")
    ap.add_argument("--hard-frac", type=float, default=0.5)
    ap.add_argument("--hard-margin", type=float, default=1.0)
    ap.add_argument("--device", default="")
    ap.add_argument("--lean", action="store_true", help="keep bits.npz instead of model.pt (big models)")
    ap.add_argument("--init", default="", help="model.pt of an earlier run with the same sizes: go on training its scores")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = a.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(a.seed)
    x, y = load(Path(a.data) / "worldcover_train.parquet")
    tx, ty = load(Path(a.data) / "worldcover_test.parquet")
    x, y, tx, ty = x.to(dev), y.to(dev), tx.to(dev), ty.to(dev)
    net = NoiseNet(a).to(dev)
    if a.init:
        net.load_state_dict(torch.load(a.init, map_location=dev))
    elif a.on_start != 0.5:
        with torch.no_grad():
            for m in list(net.tabs) + list(net.lins):
                m.score -= 0.1 * (0.5 - a.on_start)  # scores start in (-0.05, 0.05)
    n_bits = sum(m.score.numel() for m in list(net.tabs) + list(net.lins))
    print(f"device {dev}, points {len(y):,}, stored bits {n_bits:,} ({n_bits / 8e6:.2f} MB before deflate)", flush=True)
    tab_scores, lin_scores = [m.score for m in net.tabs], [m.score for m in net.lins]
    opt = torch.optim.Adam([{"params": lin_scores, "lr": a.lr}, {"params": [net.gain], "lr": 10 * a.lr}])
    opt_t = torch.optim.SparseAdam(tab_scores, lr=a.lr)  # only the rows a batch touches move
    groups = opt.param_groups + opt_t.param_groups
    base = [g["lr"] for g in groups]
    pool, every = None, 50
    t0, step, log, budget = time.time(), 0, [], a.minutes * 60
    while True:
        frac = (time.time() - t0) / budget if budget > 0 else 1.0  # --minutes 0 --init: export only
        if frac >= 1:
            break
        for g, b in zip(groups, base):
            g["lr"] = b * 0.5 * (1 + math.cos(math.pi * frac))
        if frac >= a.hard_from and step % 300 == 0:
            pool = hard_pool(net, x, y, a.hard_margin)
        k = int(a.batch * a.hard_frac) if pool is not None and len(pool) else 0
        i = torch.randint(0, len(y), (a.batch - k,), device=dev)
        if k:
            i = torch.cat((i, pool[torch.randint(0, len(pool), (k,), device=dev)]))
        loss = F.cross_entropy(net(x[i]), y[i])
        opt.zero_grad(set_to_none=True)
        opt_t.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        opt_t.step()
        step += 1
        lr = opt.param_groups[0]["lr"]
        with torch.no_grad():
            for s in lin_scores:
                if a.drift:
                    s.sub_(a.drift * lr)
                s.clamp_(-0.1, 0.1)
            if step % every == 0:  # whole tables: not every step, they are big
                for s in tab_scores:
                    if a.drift:
                        s.sub_(a.drift * lr * every)
                    s.clamp_(-0.1, 0.1)
        if step % 200 == 0:
            row = {"step": step, "min": round((time.time() - t0) / 60, 2), "loss": round(float(loss), 4)}
            if step % 2000 == 0:
                row["errors_5km"] = errors(net, x, y)
                row["acc_5km"] = round(1 - row["errors_5km"] / len(y), 5)
                row["share_on"] = round(sum(int(m.bits().sum()) for m in list(net.tabs) + list(net.lins)) / n_bits, 4)
                if pool is not None:
                    row["hard_pool"] = len(pool)
            log.append(row)
            print(json.dumps(row), flush=True)
    if a.lean:
        np.savez_compressed(out / "bits.npz", **{f"w{k}": np.packbits(m.bits().cpu().numpy()) for k, m in enumerate(list(net.tabs) + list(net.lins))})
    else:
        torch.save(net.state_dict(), out / "model.pt")
    e = errors(net, x, y)
    keep = sum(int(m.bits().sum()) for m in list(net.tabs) + list(net.lins)) / n_bits
    metrics = {"run_id": out.name, "args": vars(a), "device": dev, "stored_bits": n_bits, "trained_weights_stored": 0,
               "share_of_bits_on": keep, "steps": step, "errors_5km": e, "acc_5km": 1 - e / len(y),
               "acc_test_2655": 1 - errors(net, tx, ty) / len(ty), "train_seconds": round(time.time() - t0, 1)}
    metrics["log"] = log
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))  # kept even if the export fails
    metrics.update(export(net, a, out, x, y))
    metrics["score_S"] = metrics["zip_mb"] + metrics.get("errors_5km_onnx", e) ** 2
    print(json.dumps({k: v for k, v in metrics.items() if k != "log"}, indent=2))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
