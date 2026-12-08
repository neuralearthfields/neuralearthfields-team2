"""ONNX export for the interpolator students, with the grid tables optionally stored as float16 or int8.

float16 tables halve the file and int8 tables quarter it, so a student two or four times as large fits under
the 2 GiB ONNX limit. The graph reads table rows with Gather and converts only those rows to float32
(Cast, and for int8 a Mul by one scale per feature column): standard ONNX ops, still a learned grid model.

Run: python -m interp_andrea.export --init <student run out dir> [--half | --int8]
Writes model.onnx and submission.zip into $OUT_DIR and reports the agreement with the PyTorch model.
"""

import argparse
import copy
import json
import math
import os
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch import nn

from overfit.models import PRIMES, build
from overfit.train import strip


class HalfGrid(nn.Module):
    """overfit.models.HashGrid with float16 tables (inference only). Same indices and weights."""

    def __init__(self, enc):
        super().__init__()
        self.res, self.size, self.dense, self.out_dim = enc.res, enc.size, enc.dense, enc.out_dim
        for i, t in enumerate(enc.tables):
            self.register_buffer(f"table{i}", t.detach().half())

    def forward(self, coords):
        u = (coords[:, 0] + 180) / 360
        v = (coords[:, 1] + 90) / 180
        out = []
        for i, (r, size, dense) in enumerate(zip(self.res, self.size, self.dense)):
            x, y = u * (2 * r), v * r
            x0, y0 = x.floor(), y.floor()
            fx, fy = (x - x0)[:, None], (y - y0)[:, None]
            xi, yi = x0.long(), y0.long().clamp(0, r - 1)
            cx = (torch.stack((xi, xi + 1, xi, xi + 1), dim=1)) % (2 * r)
            cy = torch.stack((yi, yi, yi + 1, yi + 1), dim=1)
            idx = cy * (2 * r) + cx if dense else (cx * PRIMES[0] + cy * PRIMES[1]) % size
            w = torch.cat(((1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy), dim=1)
            out.append((w[:, :, None] * self.rows(i, idx)).sum(1))
        return torch.cat(out, dim=1)

    def rows(self, i, idx):
        return torch.nn.functional.embedding(idx, getattr(self, f"table{i}")).float()  # Gather, then Cast


class Int8Grid(HalfGrid):
    """The same grid with int8 tables and one float scale per feature column (rounded after training)."""

    def __init__(self, enc, clip_pct=99.99):
        nn.Module.__init__(self)
        self.res, self.size, self.dense, self.out_dim = enc.res, enc.size, enc.dense, enc.out_dim
        g = torch.Generator().manual_seed(0)
        for i, t in enumerate(enc.tables):
            w = t.detach()
            some = w if len(w) <= 1_000_000 else w[torch.randint(len(w), (1_000_000,), generator=g)]
            top = some.abs().max(0).values if clip_pct >= 100 else some.abs().quantile(clip_pct / 100, dim=0)
            scale = (top / 127).clamp_min(1e-12)  # values beyond the clip percentile are clamped
            self.register_buffer(f"table{i}", (w / scale).round().clamp(-127, 127).to(torch.int8))
            self.register_buffer(f"scale{i}", scale)

    def rows(self, i, idx):  # Gather, then Cast and Mul
        return torch.nn.functional.embedding(idx, getattr(self, f"table{i}")).float() * getattr(self, f"scale{i}")


def kmeans16(x, iters=50):
    """16 values that store the numbers in x with the least squared error (1-D k-means), sorted."""
    x = x.float().sort().values
    live = x[x.abs() > 1e-3 * x.std()]  # entries no training point touched sit at about 0: one value serves them
    live = live if len(live) >= 15 else x
    cen = torch.cat((live[((torch.arange(15) + 0.5) / 15 * len(live)).long()], x.new_zeros(1))).sort().values
    for _ in range(iters):
        a = torch.bucketize(x, (cen[1:] + cen[:-1]) / 2)
        tot = torch.zeros(16).index_add_(0, a, x)
        cnt = torch.zeros(16).index_add_(0, a, torch.ones_like(x))
        cen = torch.where(cnt > 0, tot / cnt.clamp_min(1), cen).sort().values
    return cen


class PackedGrid(nn.Module):
    """Inference grid of the largest students: int8 tables, and with bits4 the hashed tables as 4-bit codes.

    A hashed table (two features per entry) is then one byte per entry: two 4-bit codes, each the index of one
    of 16 learned values for its feature column (k-means on the trained values; the int8 model keeps its
    held-out accuracy to 0.06 points when stored this way, 1208-0332-af-sat-stu-all10). The graph reads the
    byte with Gather, splits it with Div and Mod and reads the two values with Gather: still a learned grid.
    Also stores the tables of a regional encoder (interp_andrea.models.RegionGrid) with its column offsets.
    """

    def __init__(self, enc, bits4=True, clip_pct=99.99):
        super().__init__()
        self.res, self.size, self.dense, self.out_dim = enc.res, enc.size, enc.dense, enc.out_dim
        self.off, self.width = getattr(enc, "off", None), getattr(enc, "width", None)
        self.packed = []
        g = torch.Generator().manual_seed(0)
        for i, t in enumerate(enc.tables):
            w = t.detach()
            some = w if len(w) <= 2_000_000 else w[torch.randint(len(w), (2_000_000,), generator=g)]
            self.packed.append(bool(bits4 and not self.dense[i]))
            if self.packed[i]:
                assert w.shape[1] == 2, "4-bit packing needs two features per entry"
                books = []
                for c in range(2):
                    u = torch.unique(some[:, c])
                    if len(u) <= 16:  # already set to 16 values in training (sat_student --snap-at): keep exactly those
                        u = torch.unique(w[:, c])
                        assert len(u) <= 16
                        u = torch.cat((u, u[-1] + 1 + torch.arange(16 - len(u))))
                    books.append(u if len(u) == 16 else kmeans16(some[:, c]))
                codes = [torch.cat([torch.bucketize(a.contiguous(), (b[1:] + b[:-1]) / 2).to(torch.uint8)
                                    for a in w[:, c].split(2**25)]) for c, b in enumerate(books)]
                self.register_buffer(f"table{i}", (codes[0] * 16 + codes[1])[:, None])
                self.register_buffer(f"book{i}", torch.stack(books))
            else:
                top = some.abs().max(0).values if clip_pct >= 100 else some.abs().quantile(clip_pct / 100, dim=0)
                scale = (top / 127).clamp_min(1e-12)
                self.register_buffer(f"table{i}", (w / scale).round().clamp(-127, 127).to(torch.int8))
                self.register_buffer(f"scale{i}", scale)

    def forward(self, coords):
        u = (coords[:, 0] + 180) / 360
        v = (coords[:, 1] + 90) / 180
        out = []
        for i, (r, size, dense) in enumerate(zip(self.res, self.size, self.dense)):
            x, y = u * (2 * r), v * r
            x0, y0 = x.floor(), y.floor()
            fx, fy = (x - x0)[:, None], (y - y0)[:, None]
            xi, yi = x0.long(), y0.long().clamp(0, r - 1)
            xs = torch.stack((xi, xi + 1, xi, xi + 1), dim=1)
            cy = torch.stack((yi, yi, yi + 1, yi + 1), dim=1)
            if dense and self.off is not None:
                idx = cy * self.width[i] + (xs - self.off[i]).clamp(0, self.width[i] - 1)
            elif dense:
                idx = cy * (2 * r) + xs % (2 * r)
            else:
                idx = (xs % (2 * r) * PRIMES[0] + cy * PRIMES[1]) % size
            w = torch.cat(((1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy), dim=1)
            out.append((w[:, :, None] * self.rows(i, idx)).sum(1))
        return torch.cat(out, dim=1)

    def rows(self, i, idx):
        t = torch.nn.functional.embedding(idx, getattr(self, f"table{i}"))
        if not self.packed[i]:
            return t.float() * getattr(self, f"scale{i}")
        b = t[:, :, 0].long()
        book = getattr(self, f"book{i}")
        return torch.stack((book[0][b // 16], book[1][b % 16]), dim=2)


class Frozen(nn.Module):
    """A finished int8 student read back from its submission.zip, weights fixed.

    It is the first stage of a pair: a second student is trained on top of its logits (sat_student --base-zip) and
    interp_andrea.ensemble packs both into one ONNX that adds the two. `finest` and `base` are the first student's
    grid options (the level resolutions are not stored as tensors); the never-hashed table sizes check them.
    """

    def __init__(self, zip_path, finest, base=16):
        super().__init__()
        import onnx
        from onnx import numpy_helper

        with tempfile.TemporaryDirectory() as d:
            with zipfile.ZipFile(zip_path) as z:
                z.extractall(d)
            init = {t.name: t for t in onnx.load(str(Path(d) / "model.onnx")).graph.initializer}

        def get(name):
            return torch.from_numpy(numpy_helper.to_array(init.pop(name)).copy())

        levels = sum(k.startswith("encoder.table") for k in init)
        growth = math.exp((math.log(finest) - math.log(base)) / max(levels - 1, 1))
        enc = Int8Grid.__new__(Int8Grid)
        nn.Module.__init__(enc)
        enc.res = [int(round(base * growth**i)) for i in range(levels)]
        for i in range(levels):
            enc.register_buffer(f"table{i}", get(f"encoder.table{i}"))
            enc.register_buffer(f"scale{i}", get(f"encoder.scale{i}"))
        enc.size = [len(getattr(enc, f"table{i}")) for i in range(levels)]
        t = max(enc.size)
        assert enc.size == [min(t, 2 * r * (r + 1)) for r in enc.res], "finest / base do not match this model's tables"
        enc.dense = [2 * r * (r + 1) <= t for r in enc.res]
        enc.out_dim = sum(getattr(enc, f"table{i}").shape[1] for i in range(levels))
        ks = sorted(int(k.split(".")[1]) for k in init if k.startswith("head.") and k.endswith(".weight"))
        layers = []
        for j, k in enumerate(ks):
            w, b = get(f"head.{k}.weight"), get(f"head.{k}.bias")
            lin = nn.Linear(w.shape[1], w.shape[0])
            lin.weight.data, lin.bias.data = w, b
            layers += [lin] + ([nn.ReLU()] if j < len(ks) - 1 else [])
        self.encoder, self.head = enc, nn.Sequential(*layers)
        for p in self.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def forward(self, coords):
        return self.head(self.encoder(coords))


def load_packed(model, zip_path):
    """Set a float student's tables and MLP to the values an exported submission.zip stores (int8 or int8 + 4-bit).

    For a further round of training from a run that kept only its ZIP (sat_student --lean). The 4-bit tables hold two
    codes per byte; the two 16-value vectors each code indexes are found by following the graph from the table.
    """
    import onnx
    from onnx import numpy_helper

    with zipfile.ZipFile(zip_path) as z:
        m = onnx.load_model_from_string(z.read("model.onnx"))
    init = {t.name: t for t in m.graph.initializer}
    users = {}
    for nd in m.graph.node:
        for name in nd.input:
            users.setdefault(name, []).append(nd)

    def arr(name):
        return torch.from_numpy(numpy_helper.to_array(init[name]).copy())

    sd = model.state_dict()
    for key in sd:
        if key.startswith("head."):
            assert tuple(init[key].dims) == tuple(sd[key].shape), key
            sd[key] = arr(key)
    for i in range(len(model.encoder.tables)):
        raw = arr(f"encoder.table{i}")
        if raw.dtype == torch.int8:
            w = raw.float() * arr(f"encoder.scale{i}")
        else:
            books, todo, seen = {}, [(f"encoder.table{i}", None)], set()
            while todo and len(books) < 2:
                name, via = todo.pop(0)
                for nd in users.get(name, []):
                    v = "div" if nd.op_type == "Div" else "mod" if nd.op_type == "Mod" else via
                    if (nd.op_type in ("Gather", "GatherND") and nd.input[1] == name and nd.input[0] in init
                            and list(init[nd.input[0]].dims) == [16]):
                        books[v] = arr(nd.input[0])
                        continue
                    for o in nd.output:
                        if o not in seen:
                            seen.add(o)
                            todo.append((o, v))
            assert set(books) == {"div", "mod"}, f"level {i}: the two code vectors were not found ({sorted(map(str, books))})"
            code = raw[:, 0].long()
            w = torch.stack((books["div"][code // 16], books["mod"][code % 16]), dim=1)
        assert tuple(w.shape) == tuple(sd[f"encoder.tables.{i}"].shape), (i, w.shape)
        sd[f"encoder.tables.{i}"] = w.float()
    model.load_state_dict(sd)


def inline(path):
    """The exporter moves the tensors of a model over 1.5 GiB to a side file; put them back: one file is required."""
    side = path.with_name(path.name + ".data")
    if side.exists():
        import onnx

        m = onnx.load(path)  # reads the side file too
        onnx.save(m, path)
        side.unlink()
    assert path.stat().st_size < 2**31, f"model.onnx is {path.stat().st_size / 2**30:.2f} GiB: over the 2 GiB limit"


def export(model, out, half=False, zip_level=1, check_points=None, int8=False, labels=None, bits4=False):
    """Write out/model.onnx and out/submission.zip. Moves `model` to the CPU (no second copy of a huge model).

    Returns sizes and, on check_points, how often the exported tables give the class `model` gives, the largest
    logit difference and (with `labels`) the accuracy: for the PyTorch module with the stored tables, and for the
    ONNX file itself where onnxruntime is installed.
    """
    ref = model.cpu().eval()
    cpu = ref
    if half or int8:
        cpu = copy.copy(ref)  # shares everything but the encoder with `ref`
        cpu._modules = dict(ref._modules)
        if bits4 or hasattr(ref.encoder, "off"):  # 4-bit hashed tables, or a regional grid: int8 + optional 4-bit
            assert int8, "--bits4 and regional models are stored with --int8"
            cpu.encoder = PackedGrid(ref.encoder, bits4)
        else:
            cpu.encoder = Int8Grid(ref.encoder) if int8 else HalfGrid(ref.encoder)
    path = out / "model.onnx"
    torch.onnx.export(
        cpu, (torch.zeros(2, 2),), input_names=["coords"], output_names=["logits"],
        dynamic_shapes=({0: torch.export.Dim("batch", min=1)},), dynamo=True,
    ).save(path)
    inline(path)
    strip(path)
    with zipfile.ZipFile(out / "submission.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=zip_level) as zf:
        zf.write(path, arcname="model.onnx")
    res = {"onnx_mb": path.stat().st_size / 1e6, "zip_mb": (out / "submission.zip").stat().st_size / 1e6,
           "tables": "int8, hashed levels 4-bit" if bits4 else "int8" if int8 else "float16" if half else "float32"}
    if check_points is None:
        return res
    x = check_points.cpu().float()
    y = None if labels is None else labels.cpu()

    def compare(key, got):
        res[f"{key}_agreement"] = float((got.argmax(1) == want.argmax(1)).float().mean())
        res[f"{key}_max_logit_diff"] = float((got - want).abs().max())
        if y is not None:
            res[f"{key}_acc_check_points"] = float((got.argmax(1) == y).float().mean())

    with torch.inference_mode():
        want = torch.cat([ref(a) for a in x.split(2**18)])
        compare("stored_tables", torch.cat([cpu(a) for a in x.split(2**18)]))
    try:
        import onnxruntime as ort
    except ImportError:  # not installed on MARVIN: check the file on a PC with scripts/submit.py check
        res["onnx_check"] = "skipped: onnxruntime is not installed"
        return res
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    compare("onnx", torch.cat([torch.from_numpy(sess.run(["logits"], {"coords": a.numpy()})[0]) for a in x.split(2**18)]))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True, help="student run out dir with model.pt and metrics.json")
    ap.add_argument("--half", action="store_true")
    ap.add_argument("--int8", action="store_true")
    ap.add_argument("--zip-level", type=int, default=1)
    ap.add_argument("--lean", action="store_true", help="keep only submission.zip")
    a = ap.parse_args()
    init = Path(a.init).expanduser()
    out = Path(os.environ.get("OUT_DIR", "outputs"))
    out.mkdir(parents=True, exist_ok=True)
    margs = argparse.Namespace(**json.loads((init / "metrics.json").read_text())["args"])
    model = build(margs)
    model.load_state_dict(torch.load(init / "model.pt", map_location="cpu"))
    g = torch.Generator().manual_seed(0)
    pts = torch.stack((torch.rand(200_000, generator=g) * 360 - 180, torch.rand(200_000, generator=g) * 140 - 60), dim=1)
    res = {"run_id": os.environ.get("RUN_ID"), "init": str(init), **export(model, out, a.half, a.zip_level, pts, int8=a.int8)}
    if a.lean:
        (out / "model.onnx").unlink()  # submission.zip holds it
    print(json.dumps(res, indent=2))
    (out / "metrics.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
