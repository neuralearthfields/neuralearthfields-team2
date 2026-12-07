"""Local scorer: run the official evaluator on our own copy of the data.

  python scripts/score.py score MODEL [--out metrics.json]   Score an .onnx or .zip
  python scripts/score.py selfcheck                           Score a majority-class model and compare
                                                              with the starter notebook's numbers

The scoring code is the competition Space's own evaluator.py and submission.py, downloaded at a pinned
revision into .cache/evaluator/<rev>/ (not committed). So size, E, the score S = MB + E^2 and every interface
check are exactly the server's. Two differences, both reported in the output:

- Interpolator accuracy is on the public test file (2,655 held-out points), not the hidden 1 km sample.
- CPU seconds are measured for the whole run (data loading included), on this machine, with 1 thread.
  The server's limit is 600 CPU-s for the same work, but its CPU speed differs.

Data: <data dir>/healpix_5km_worldcover.parquet and <data dir>/worldcover_test.parquet.
The data dir is --data-dir, else $DATA_DIR (set in MARVIN jobs), else ./data.
Needs numpy, onnx, onnxruntime 1.22 and pyarrow.
"""

import argparse
import hashlib
import importlib
import json
import os
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

# Before numpy, pyarrow and onnxruntime load, as in the Space's worker.py.
os.environ["NEF_THREADS"] = "1"
os.environ.setdefault("ARROW_DEFAULT_MEMORY_POOL", "system")

ROOT = Path(__file__).resolve().parents[1]
# Space commit of 6 Dec 2026 23:44 UTC ("Deploy competition 14e9158dc715"). Bump it when the Space changes.
EVALUATOR_REV = "9b22829ef00e1f42a062844e6d7f430bdcc148c2"
SPACE = "https://huggingface.co/spaces/taylor-geospatial/neural-earth-fields-competition/raw"
EVALUATOR_FILES = ("evaluator.py", "submission.py")
GRID_5KM = "healpix_5km_worldcover.parquet"
TEST = "worldcover_test.parquet"
CPU_BUDGET_S = 600
# Starter notebook, majority-class baseline (docs/challenge.md, "Reference numbers").
SELFCHECK_E = 3_726_802
SELFCHECK_TEST_ACC = 0.333


def load_evaluator(rev: str):
    """Import the Space's evaluator module at revision ``rev``, downloading it once."""
    folder = ROOT / ".cache" / "evaluator" / rev
    if not all((folder / f).is_file() for f in EVALUATOR_FILES):
        folder.mkdir(parents=True, exist_ok=True)
        for name in EVALUATOR_FILES:
            with urllib.request.urlopen(f"{SPACE}/{rev}/{name}", timeout=60) as r:
                (folder / name).write_bytes(r.read())
    sys.path.insert(0, str(folder))
    module = importlib.import_module("evaluator")
    hashes = {f: hashlib.sha256((folder / f).read_bytes()).hexdigest()[:12] for f in EVALUATOR_FILES}
    return module, hashes


def data_paths(arg: str | None) -> tuple[Path, Path]:
    folder = Path(arg or os.environ.get("DATA_DIR") or ROOT / "data").expanduser()
    paths = folder / GRID_5KM, folder / TEST
    for p in paths:
        if not p.is_file():
            sys.exit(f"FAIL: missing {p}. Put the competition data there or pass --data-dir.")
    return paths


def cpu_seconds() -> float:
    return time.process_time()  # CPU time of all threads of this process; works on every OS


def score(model: Path, data_dir: str | None, rev: str) -> dict:
    ev, hashes = load_evaluator(rev)
    grid_5km, test = data_paths(data_dir)
    cpu0, wall0 = cpu_seconds(), time.perf_counter()
    try:
        result = ev.evaluate(model, grid_5km, test)["public_score"]
    except (ValueError, TypeError) as error:  # the server rejects the submission with this message
        sys.exit(f"FAIL (the server would reject it): {error}")
    cpu = cpu_seconds() - cpu0
    out = {
        "model": str(model),
        "sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
        "S_overfitter": result["efficiency"],
        "E": result["errors"],
        "size_mb": result["size_mb"],
        "test_acc_2655": result["interpolator"],
        "stored_values": result["stored_values"],
        "cpu_seconds_local": round(cpu, 1),
        "wall_seconds_local": round(time.perf_counter() - wall0, 1),
        "cpu_budget_seconds_server": CPU_BUDGET_S,
        "evaluator_rev": rev,
        "evaluator_sha256_12": hashes,
        "notes": "test_acc_2655 is on the public 2,655-point test file, not the hidden 1 km sample. "
                 "cpu_seconds_local includes data loading and is measured on this machine.",
    }
    return out


def report(out: dict, path: str | None) -> None:
    print(json.dumps(out, indent=2))
    if out["cpu_seconds_local"] > 0.7 * CPU_BUDGET_S:
        print(f"WARNING: {out['cpu_seconds_local']} CPU-s locally; the server allows {CPU_BUDGET_S}. Likely too slow.")
    if path:
        Path(path).write_text(json.dumps(out, indent=2) + "\n")


def majority_model(path: Path, cls: int) -> None:
    """Constant model: logits are 1 for class ``cls`` and 0 elsewhere, for every row."""
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    row = np.zeros((1, 11), "float32")
    row[0, cls] = 1
    zero = numpy_helper.from_array(np.zeros((2, 11), "float32"), "w")
    bias = numpy_helper.from_array(row, "b")
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["coords", "w"], ["z"]), helper.make_node("Add", ["z", "b"], ["logits"])],
        "majority",
        [helper.make_tensor_value_info("coords", TensorProto.FLOAT, ["batch", 2])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", 11])],
        [zero, bias],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, path)


def selfcheck(data_dir: str | None, rev: str) -> int:
    import numpy as np

    ev, _ = load_evaluator(rev)
    grid_5km, _ = data_paths(data_dir)
    _, labels, _ = ev.load_grid(grid_5km)
    cls = int(np.bincount(labels, minlength=11).argmax())
    with tempfile.TemporaryDirectory() as tmp:
        model = Path(tmp) / "majority.onnx"
        majority_model(model, cls)
        out = score(model, data_dir, rev)
    out["majority_class_index"] = cls
    report(out, None)
    ok = out["E"] == SELFCHECK_E and abs(out["test_acc_2655"] - SELFCHECK_TEST_ACC) < 0.001
    print(("PASS" if ok else "FAIL") + f": expected E = {SELFCHECK_E} and test accuracy ~{SELFCHECK_TEST_ACC} "
          "(starter notebook, majority class)")
    return 0 if ok else 1


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir")
    p.add_argument("--evaluator-rev", default=EVALUATOR_REV)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("model", type=Path)
    s.add_argument("--out", help="also write the result JSON here, e.g. $OUT_DIR/score.json")
    sub.add_parser("selfcheck")
    a = p.parse_args()
    if a.cmd == "selfcheck":
        return selfcheck(a.data_dir, a.evaluator_rev)
    if not a.model.is_file():
        sys.exit(f"FAIL: {a.model} not found")
    report(score(a.model.resolve(), a.data_dir, a.evaluator_rev), a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
