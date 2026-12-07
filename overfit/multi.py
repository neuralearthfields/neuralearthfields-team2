"""Run several overfit.train configs at once on one GPU (packing small runs).

Run: python -m overfit.multi "name1: --log2t 18 --feats 4" "name2: --log2t 19"
A spec "name: @quant --init ..." runs overfit.quant instead of overfit.train.
Each run writes to $OUT_DIR/<name>/; $OUT_DIR/metrics.json collects their summaries.
"""

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path


def main():
    out = Path(os.environ.get("OUT_DIR", "outputs"))
    procs = []
    for spec in sys.argv[1:]:
        name, _, args = spec.partition(":")
        sub = out / name.strip()
        sub.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, OUT_DIR=str(sub))
        log = open(sub / "train.log", "w")
        words = shlex.split(args)
        module = "overfit.train"
        if words and words[0].startswith("@"):
            module = "overfit." + words.pop(0)[1:]
        cmd = [sys.executable, "-m", module, *words]
        procs.append((name.strip(), sub, subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)))
        print("started", name.strip(), " ".join(cmd), flush=True)
    summary = {}
    for name, sub, p in procs:
        rc = p.wait()
        m = sub / "metrics.json"
        if m.exists():
            d = json.loads(m.read_text())
            summary[name] = {k: d.get(k) for k in ("stored_values", "errors_ptq", "errors_5km", "acc_test_2655", "zip_mb", "score_S", "train_seconds", "qat_seconds")}
            summary[name]["last_step"] = d["log"][-1]["step"] if d["log"] else None
        else:
            summary[name] = {"exit_code": rc}
        print(name, summary[name], flush=True)
    (out / "metrics.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
