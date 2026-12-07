"""Check, upload and track competition submissions. Run with the local env: uv run python scripts/submit.py

  check  FILE                    Offline checks that mirror the official evaluator (evaluator.py and submission.py
                                 in the competition Space, read 4 December 2026), plus size, SHA-256 and a CPU
                                 time estimate. It does not compute E or accuracy: the server does that.
  upload FILE --name NAME --confirm NAME [--comment TEXT] [--no-wait]
                                 Upload to the competition. Only after Andrea approved this exact submission in chat;
                                 --confirm must repeat the name. Logs the row to SUBMISSIONS.md and waits for scores.
  scores                         List this account's submissions and scores.

The Hugging Face token comes from `hf auth login` (or HF_TOKEN); it is never printed or stored here.
"""

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "SUBMISSIONS.md"
COMPETITION = "https://taylor-geospatial-neural-earth-fields-competition.hf.space"
NUM_CLASSES = 11
MAX_MODEL_BYTES = 2**31 - 1
MAX_SUBMISSION_BYTES = 4 * 1024**3
DATA_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\.data\Z")
CPU_BUDGET_S = 600  # staging default in worker.py
INFERENCES = 5_504_940 + 1_000_000  # 5 km grid + 1 km held-out sample
BATCH = 8192


def fail(msg):
    print(f"FAIL: {msg}")
    sys.exit(1)


def unpack(path: Path, dest: Path) -> Path:
    """Same rules as the Space's submission.unpack."""
    limit = MAX_MODEL_BYTES if path.suffix == ".onnx" else MAX_SUBMISSION_BYTES
    if not 0 < path.stat().st_size <= limit:
        fail("file size limit (ONNX <= 2 GiB, ZIP <= 4 GiB)")
    if path.suffix == ".onnx":
        return path
    if path.suffix != ".zip":
        fail("upload an .onnx or .zip file")
    with zipfile.ZipFile(path) as z:
        members = z.infolist()
        names = [m.filename for m in members]
        if len(names) not in (1, 2) or len(set(names)) != len(names) or "model.onnx" not in names:
            fail("ZIP must contain model.onnx and at most one .data file")
        total = 0
        for m in members:
            if m.filename != "model.onnx" and not DATA_NAME.fullmatch(m.filename):
                fail("ZIP files must be at the root, with no extra files")
            mode = (m.external_attr >> 16) & 0o170000
            if mode not in (0, 0o100000) or m.flag_bits & 1:
                fail("ZIP links, directories and encrypted files are unsupported")
            if m.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
                fail("use ZIP stored or deflate compression")
            total += m.file_size
            if total > MAX_SUBMISSION_BYTES:
                fail("ZIP exceeds the uncompressed size limit")
        z.extractall(dest)
    return dest / "model.onnx"


def validate_graph(graph, directory: Path):
    for t in graph.initializer:
        if t.data_location == onnx.TensorProto.EXTERNAL:
            loc = {e.key: e.value for e in t.external_data}.get("location", "")
            if not DATA_NAME.fullmatch(loc) or not (directory / loc).is_file():
                fail(f"external tensor {t.name} must point to a .data file next to model.onnx")
    if graph.sparse_initializer:
        fail("sparse initializers are not supported")
    for node in graph.node:
        if node.domain not in ("", "ai.onnx"):
            fail(f"custom operator domain {node.domain!r} ({node.op_type}) is not supported")
        for a in node.attribute:
            if a.type == onnx.AttributeProto.GRAPH:
                validate_graph(a.g, directory)
            elif a.type == onnx.AttributeProto.GRAPHS:
                for g in a.graphs:
                    validate_graph(g, directory)
            elif a.type in (onnx.AttributeProto.SPARSE_TENSOR, onnx.AttributeProto.SPARSE_TENSORS):
                fail("sparse tensor attributes are not supported")


def stored_values(graph) -> int:
    total = sum(math.prod(t.dims) for t in graph.initializer)
    for node in graph.node:
        for a in node.attribute:
            if a.type == onnx.AttributeProto.TENSOR:
                total += math.prod(a.t.dims)
            elif a.type == onnx.AttributeProto.TENSORS:
                total += sum(math.prod(t.dims) for t in a.tensors)
            elif a.type == onnx.AttributeProto.GRAPH:
                total += stored_values(a.g)
            elif a.type == onnx.AttributeProto.GRAPHS:
                total += sum(stored_values(g) for g in a.graphs)
    return total


def session_for(model_path: Path):
    model = onnx.load(model_path, load_external_data=False)
    validate_graph(model.graph, model_path.parent)
    if model.functions or model.training_info:
        fail("local ONNX functions and training graphs are not supported")
    onnx.checker.check_model(str(model_path))
    stored = stored_values(model.graph)
    opsets = {o.domain or "ai.onnx": o.version for o in model.opset_import}
    del model
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])
    ins = {i.name: i for i in sess.get_inputs()}
    if set(ins) != {"coords"}:
        fail(f"expected a single input named coords, got {sorted(ins)}")
    c = ins["coords"]
    if c.type != "tensor(float)" or len(c.shape) != 2 or c.shape[1] != 2:
        fail(f"coords must be float32 [batch, 2] with a static 2, got {c.type} {c.shape}")
    outs = sess.get_outputs()
    if (len(outs) != 1 or outs[0].name != "logits" or outs[0].type != "tensor(float)"
            or len(outs[0].shape) != 2 or outs[0].shape[1] != NUM_CLASSES):
        got = [(o.name, o.type, o.shape) for o in outs]
        fail(f"expected one float32 output logits [batch, {NUM_CLASSES}] with a static 11, got {got}")
    return sess, stored, opsets


def predict(sess, coords: np.ndarray) -> np.ndarray:
    out = np.empty(len(coords), dtype="int64")
    for s in range(0, len(coords), BATCH):
        v = sess.run(["logits"], {"coords": np.ascontiguousarray(coords[s:s + BATCH], "float32")})[0]
        if v.shape != (len(coords[s:s + BATCH]), NUM_CLASSES) or not np.isfinite(v).all():
            fail("logits must be finite with shape [batch, 11]")
        out[s:s + BATCH] = v.argmax(1)
    return out


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cmd_check(args) -> dict:
    path = Path(args.file).resolve()
    if not path.is_file():
        fail(f"{path} not found")
    with tempfile.TemporaryDirectory() as tmp:
        model_path = unpack(path, Path(tmp))
        sess, stored, opsets = session_for(model_path)
        rng = np.random.default_rng(0)
        edge = np.array([[-180, -90], [180, 90], [-180, 90], [180, -90], [0, 0]], "float32")
        rand = np.column_stack([rng.uniform(-180, 180, BATCH), rng.uniform(-90, 90, BATCH)]).astype("float32")
        for batch in (edge[:1], edge, rand[:7], rand):
            predict(sess, batch)
        t0 = time.process_time()
        for _ in range(3):
            predict(sess, rand)
        per_batch = (time.process_time() - t0) / 3
        est = per_batch * INFERENCES / BATCH
        result = {
            "file": str(path), "size_mb": path.stat().st_size / 1e6, "sha256": sha256(path),
            "stored_values": stored, "opsets": opsets,
            "cpu_seconds_estimate": round(est, 1), "cpu_budget_seconds": CPU_BUDGET_S,
        }
    print(json.dumps(result, indent=2))
    if est > CPU_BUDGET_S * 0.7:
        print(f"WARNING: estimated {est:.0f} CPU-s on one thread; the evaluator allows {CPU_BUDGET_S}. Too slow.")
    print("PASS: matches the official interface rules (the server's evaluation is still the final word)")
    return result


def git_state():
    try:
        commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain"], text=True).strip())
        return commit, dirty
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None, True


def headers():
    from huggingface_hub import get_token
    token = get_token()
    if not token:
        fail("no Hugging Face token. Ask Andrea to run: uv run hf auth login")
    return {"Authorization": f"Bearer {token}"}


def log_row(cells):
    if not LOG.exists():
        fail(f"{LOG.name} missing")
    with open(LOG, "a") as f:
        f.write("| " + " | ".join(str(c) for c in cells) + " |\n")


def cmd_upload(args):
    import requests
    name = " ".join(args.name.split())
    if args.confirm != args.name:
        fail("--confirm must repeat --name exactly, after Andrea approved this submission in chat")
    if len(name) > 64:
        fail("submission names are at most 64 characters")
    commit, dirty = git_state()
    if commit is None or dirty:
        fail("commit all changes first: every submission must be logged against a clean Git commit")
    info = cmd_check(argparse.Namespace(file=args.file))
    h = headers()
    for _ in range(30):  # a sleeping Space takes a minute or two to wake up
        try:
            if requests.get(f"{COMPETITION}/competition_info", timeout=30).ok:
                break
        except requests.RequestException:
            pass
        time.sleep(10)
    path = Path(args.file)
    with open(path, "rb") as f:
        r = requests.post(
            f"{COMPETITION}/new_submission", headers=h,
            files={"submission_file": (path.name, f, "application/zip" if path.suffix == ".zip" else "application/octet-stream")},
            data={"hub_model": "unused", "submission_name": name, "submission_comment": args.comment or ""},
            timeout=1800,
        )
    if r.status_code == 403:
        fail(r.json().get("error", "403: token not allowed"))
    r.raise_for_status()
    msg = r.json()["response"]
    if not msg.startswith("Success"):
        fail(msg)
    print(msg)
    when = datetime.now().strftime("%Y-%m-%d %H:%M")
    log_row([when, name, commit[:10], path.name, f"{info['size_mb']:.6f}", info["sha256"][:16], "uploaded; see `scores`"])
    print(f"logged in {LOG.name}. Update the row's result and STATUS.md 'Best results' when scored.")
    if not args.no_wait:
        wait_for(name, h)


def my_rows(h):
    import requests
    r = requests.post(f"{COMPETITION}/my_submissions", headers=h, timeout=60)
    r.raise_for_status()
    return r.json()["response"]["submissions"] or []


def name_of(row):
    try:
        return json.loads(row["submission_comment"])["name"]
    except (TypeError, ValueError, KeyError):
        return None


def describe(row):
    if row["status"] != "SUCCESS":
        return row["status"]
    s = json.loads(row["public_score"])
    return (f"S = {s['efficiency']:,.3f} (P = {s['size_mb']:.6f} MB, E = {s['errors']:,}); "
            f"interpolator = {s['interpolator']:.4%}")


def wait_for(name, h):
    deadline = time.monotonic() + 30 * 60
    while True:
        row = next((r for r in my_rows(h) if name_of(r) == name), None)
        if row and (row["status"] in ("SUCCESS", "FAILED") or time.monotonic() > deadline):
            print(f"{name}: {describe(row)}")
            return
        time.sleep(20)


def cmd_scores(_args):
    import requests
    r = requests.post(f"{COMPETITION}/my_submissions", headers=headers(), timeout=60)
    if r.status_code == 403:
        fail(r.json().get("error", "403: this Hugging Face account is not allowlisted"))
    r.raise_for_status()
    print(f"team: {r.json().get('team') or 'none assigned yet'}")
    for row in r.json()["response"]["submissions"] or []:
        print(f"{row.get('submission_datetime', '')}  {name_of(row)}: {describe(row)}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check"); c.add_argument("file")
    u = sub.add_parser("upload"); u.add_argument("file"); u.add_argument("--name", required=True)
    u.add_argument("--confirm", required=True); u.add_argument("--comment"); u.add_argument("--no-wait", action="store_true")
    sub.add_parser("scores")
    a = p.parse_args()
    {"check": cmd_check, "upload": cmd_upload, "scores": cmd_scores}[a.cmd](a)


if __name__ == "__main__":
    main()
