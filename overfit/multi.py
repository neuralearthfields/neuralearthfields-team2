"""Run a queue of overfit configs on one GPU, a few at a time (packing small runs).

Run: python -m overfit.multi [--slots 3] "name1: --log2t 18 --feats 4" "name2: --log2t 19" ...
- At most --slots configs run at once; the next starts as soon as one ends, so the GPU stays busy.
- A spec "name: @quant --init ..." runs overfit.quant instead of overfit.train;
  a dotted name runs that module as is: "name: @interp_andrea.sat_teacher --level 5".
- A spec "name: <train args> | <quant args>" trains, then quantizes that model (--init is added):
  e.g. "T19: --log2t 19 --compile | @quant --qat-steps 30000 --lr 3e-5 --lr-enc 1e-4".
Each config writes to $OUT_DIR/<name>/ (a quant stage to $OUT_DIR/<name>/q1/);
$OUT_DIR/metrics.json collects their summaries.
"""

import json
import os
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

KEYS = ("stored_values", "errors_ptq", "errors_5km", "acc_test_2655", "zip_mb", "score_S", "train_seconds", "qat_seconds")


def summary_of(d):
    m = d / "metrics.json"
    if not m.exists():
        return None
    j = json.loads(m.read_text())
    s = {k: j.get(k) for k in KEYS if j.get(k) is not None}
    s["last_step"] = j["log"][-1]["step"] if j.get("log") else None
    return s


def run_spec(out, name, args):
    sub = out / name
    result, prev = {}, None
    for i, stage in enumerate(s.strip() for s in args.split("|")):
        d = sub if i == 0 else sub / f"q{i}"
        d.mkdir(parents=True, exist_ok=True)
        words = shlex.split(stage)
        module = "overfit.train"
        if words and words[0].startswith("@"):
            name = words.pop(0)[1:]
            module = name if "." in name else "overfit." + name  # "@interp_andrea.smooth" = another package
        if i > 0 and "--init" not in words:
            words += ["--init", str(sub)]
        words = [str(prev) if w == "@prev" else w for w in words]  # "--init @prev": start from the stage before this one
        prev = d
        cmd = [sys.executable, "-m", module, *words]
        print("start", name, f"stage {i}", " ".join(cmd), flush=True)
        with open(d / "train.log", "w") as log:
            rc = subprocess.run(cmd, env=dict(os.environ, OUT_DIR=str(d)), stdout=log, stderr=subprocess.STDOUT).returncode
        result[f"stage{i}"] = summary_of(d) or {"exit_code": rc}
        print("done", name, f"stage {i}", result[f"stage{i}"], flush=True)
        if rc != 0:
            break
    return name, result


def main():
    argv = sys.argv[1:]
    slots = 3
    if argv[:1] == ["--slots"]:
        slots, argv = int(argv[1]), argv[2:]
    out = Path(os.environ.get("OUT_DIR", "outputs"))
    specs = [(n.strip(), a) for n, _, a in (s.partition(":") for s in argv)]
    with ThreadPoolExecutor(max_workers=slots) as pool:
        results = dict(pool.map(lambda na: run_spec(out, *na), specs))
    (out / "metrics.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
