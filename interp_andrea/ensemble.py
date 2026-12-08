"""Pack two (or more) exported students into one ONNX that adds their logits.

A ZIP may hold model.onnx plus one .data file, up to 4 GiB unpacked (docs/challenge.md), so two 2.1 GB students fit.
Each student stays a learned grid + MLP; the only new ops are Identity, Mul (optional weights) and Sum.

Run: python -m interp_andrea.ensemble --zips A/submission.zip B/submission.zip --out DIR [--weights 1 1]
Writes DIR/submission.zip (model.onnx + model.onnx.data) and DIR/metrics.json, and checks on random points that
the packed model's logits equal the weighted sum of the parts.
"""
import argparse
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper

DATA = "model.onnx.data"
LIMIT = 4 * 1024**3  # unpacked bytes the evaluator accepts in a ZIP


def load_part(zp, work, prefix):
    """Unzip one submission and return its model with every name prefixed (tensors loaded in memory)."""
    d = Path(tempfile.mkdtemp(dir=work))
    with zipfile.ZipFile(zp) as z:
        z.extractall(d)
    m = onnx.load(str(d / "model.onnx"))  # also reads a .data file next to it
    shutil.rmtree(d)
    return onnx.compose.add_prefix(m, prefix, inplace=True)


def run(path, x, threads=4):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    s = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    return np.concatenate([s.run(["logits"], {"coords": x[i:i + 2**16]})[0] for i in range(0, len(x), 2**16)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zips", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights", nargs="+", type=float, help="one factor per model on its logits (default 1 each)")
    ap.add_argument("--boxes", nargs="+", type=float, help="regional models (sat_student --box): LON0 LON1 per model; "
                    "each model's logits count only where LON0 <= lon < LON1 (the outer edges are opened to all longitudes)")
    ap.add_argument("--zip-level", type=int, default=1)
    ap.add_argument("--check-points", type=int, default=20000)
    a = ap.parse_args()
    w = a.weights or [1.0] * len(a.zips)
    assert len(w) == len(a.zips) >= 2
    boxes = None
    if a.boxes:
        assert len(a.boxes) == 2 * len(a.zips)
        boxes = [[np.float32(a.boxes[2 * k]), np.float32(a.boxes[2 * k + 1])] for k in range(len(a.zips))]
        lo_all, hi_all = min(b[0] for b in boxes), max(b[1] for b in boxes)
        for b in boxes:  # no longitude may fall outside every box
            b[0] = np.float32(-1e9) if b[0] == lo_all else b[0]
            b[1] = np.float32(1e9) if b[1] == hi_all else b[1]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    x = np.stack([rng.uniform(-180, 180, a.check_points), rng.uniform(-60, 80, a.check_points)], 1).astype(np.float32)

    nodes, inits, want, first = [], [], 0, None
    with open(out / DATA, "wb") as f:
        for k, zp in enumerate(a.zips):
            # the part alone, for the check (its own session, freed before the next part is loaded)
            d = Path(tempfile.mkdtemp(dir=out))
            with zipfile.ZipFile(zp) as z:
                z.extractall(d)
            part = w[k] * run(d / "model.onnx", x)
            if boxes:
                part = part * ((x[:, :1] >= boxes[k][0]) & (x[:, :1] < boxes[k][1]))
            want = want + part
            shutil.rmtree(d)
            p = f"m{k}_"
            m = load_part(zp, out, p)
            if first is None:
                first = (m.ir_version, list(m.opset_import), m.graph.input[0], m.graph.output[0])
            assert [(o.domain, o.version) for o in m.opset_import] == [(o.domain, o.version) for o in first[1]], "opsets differ"
            for t in m.graph.initializer:
                if len(t.raw_data) > 2**20:  # big tables go to the shared .data file
                    off, n = f.tell(), len(t.raw_data)
                    f.write(t.raw_data)
                    t.ClearField("raw_data")
                    t.data_location = onnx.TensorProto.EXTERNAL
                    del t.external_data[:]
                    for key, val in (("location", DATA), ("offset", str(off)), ("length", str(n))):
                        e = t.external_data.add()
                        e.key, e.value = key, val
                inits.append(t)
            if boxes:
                # Points outside this model's slice are sent to one fixed point of the slice before the grid is read:
                # their logits are multiplied by 0 below anyway, and so every point reads only its own slice's tables
                # (six models on every point cost about 6 times the table reads and CPU time).
                inits.append(helper.make_tensor(p + "lo", onnx.TensorProto.FLOAT, [], [float(boxes[k][0])]))
                inits.append(helper.make_tensor(p + "hi", onnx.TensorProto.FLOAT, [], [float(boxes[k][1])]))
                inits.append(helper.make_tensor(p + "park", onnx.TensorProto.FLOAT, [1, 2],
                                                [float(a.boxes[2 * k] + a.boxes[2 * k + 1]) / 2, 0.0]))
                nodes += [helper.make_node("GreaterOrEqual", ["lon", p + "lo"], [p + "ge"], name=p + "ge_n"),
                          helper.make_node("Less", ["lon", p + "hi"], [p + "lt"], name=p + "lt_n"),
                          helper.make_node("And", [p + "ge", p + "lt"], [p + "in"], name=p + "and_n"),
                          helper.make_node("Unsqueeze", [p + "in", "box_axis"], [p + "inb"], name=p + "unsqb_n"),
                          helper.make_node("Where", [p + "inb", "coords", p + "park"], [p + "coords"], name=p + "park_n")]
            else:
                nodes.append(helper.make_node("Identity", ["coords"], [p + "coords"], name=p + "in"))
            nodes.extend(m.graph.node)
            if w[k] != 1.0:
                inits.append(helper.make_tensor(p + "w", onnx.TensorProto.FLOAT, [], [w[k]]))
                nodes.append(helper.make_node("Mul", [p + "logits", p + "w"], [p + "scaled"], name=p + "mul"))
            if boxes:  # this model counts only inside its longitude slice
                src = p + ("logits" if w[k] == 1.0 else "scaled")
                nodes += [helper.make_node("Cast", [p + "inb"], [p + "mask"], to=onnx.TensorProto.FLOAT, name=p + "cast_n"),
                          helper.make_node("Mul", [src, p + "mask"], [p + "gated"], name=p + "gate_n")]
            del m
    ir, opsets, vin, vout = first
    vin, vout = onnx.ValueInfoProto.FromString(vin.SerializeToString()), onnx.ValueInfoProto.FromString(vout.SerializeToString())
    vin.name, vout.name = "coords", "logits"
    parts = [f"m{k}_" + ("gated" if boxes else "logits" if w[k] == 1.0 else "scaled") for k in range(len(w))]
    if boxes:
        inits += [helper.make_tensor("box_col", onnx.TensorProto.INT64, [], [0]),
                  helper.make_tensor("box_axis", onnx.TensorProto.INT64, [1], [1])]
        nodes.insert(0, helper.make_node("Gather", ["coords", "box_col"], ["lon"], axis=1, name="lon_n"))
    nodes.append(helper.make_node("Sum", parts, ["logits"], name="sum_logits"))
    g = helper.make_graph(nodes, "ensemble", [vin], [vout], initializer=inits)
    model = helper.make_model(g, opset_imports=opsets, ir_version=ir)
    onnx.save(model, str(out / "model.onnx"))
    del model, g, inits, nodes

    unpacked = (out / "model.onnx").stat().st_size + (out / DATA).stat().st_size
    assert unpacked <= LIMIT, f"unpacked size {unpacked:,} is over the 4 GiB limit"
    got = run(out / "model.onnx", x)
    diff = float(np.abs(got - want).max())
    agree = float(np.mean(got.argmax(1) == want.argmax(1)))
    with zipfile.ZipFile(out / "submission.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=a.zip_level) as zf:
        zf.write(out / "model.onnx", "model.onnx")
        zf.write(out / DATA, DATA)
    res = {"parts": [str(z) for z in a.zips], "weights": w, "unpacked_mb": unpacked / 1e6,
           "zip_mb": (out / "submission.zip").stat().st_size / 1e6, "max_logit_diff_vs_parts": diff, "argmax_agreement_vs_parts": agree}
    (out / "model.onnx").unlink()
    (out / DATA).unlink()
    (out / "metrics.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    assert agree > 0.9999 and diff < 1e-2, "the packed model does not match its parts"


if __name__ == "__main__":
    main()
