"""Average trained interp.b1_hash runs into one model (idea I5): mean of the members' class probabilities.

Members are rebuilt from each run's metrics.json args and its best.pt (the val5-selected checkpoint). All runs use the same
val5 split (interp.b1_hash always splits with seed 0), so val5 accuracy is a fair held-out number for every member and mix.

--greedy (default): start from the member with the best val5 accuracy; repeatedly add the member that raises the
ensemble's val5 accuracy most, while the summed CPU estimate stays within --cpu-budget-s; stop when nothing helps.
Without --greedy, every given run is used. CPU estimate per member: single-thread PyTorch CPU time on a sample,
scaled to the server's ~6.5 M predictions (check the final ONNX with scripts/score.py, which runs the real evaluator).

Run: python -m interp.ensemble ~/nef/runs/<RUN_A>/out ~/nef/runs/<RUN_B>/out ... [--cpu-budget-s 450]
Outputs in $OUT_DIR: model.onnx, submission.zip, metrics.json (every member's val5 / test accuracy, CPU estimate,
the greedy path and the final mix).
"""

import argparse
import copy
import json
import os
import time
import zipfile
from pathlib import Path

import torch
from torch import nn

from interp.b1_hash import build, scores
from interp.pretrained import load_frozen
from overfit.baseline import load
from overfit.train import strip

SERVER_PREDICTIONS = 5_504_940 + 1_000_000


class Mean(nn.Module):
    def __init__(self, members):
        super().__init__()
        self.members = nn.ModuleList(members)

    def forward(self, coords):
        p = self.members[0](coords).softmax(1)
        for m in self.members[1:]:
            p = p + m(coords).softmax(1)
        return (p / len(self.members)).clamp_min(1e-12).log()


@torch.inference_mode()
def probs(model, x, chunk=2**17):
    return torch.cat([model(c).softmax(1) for c in x.split(chunk)])


@torch.inference_mode()
def cpu_seconds(model, n=32768, batch=8192):
    """Single-thread CPU time for n points in server-size batches, scaled to the server's predictions."""
    m = copy.deepcopy(model).cpu().eval()
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    x = torch.rand(n, 2) * torch.tensor([360.0, 180.0]) - torch.tensor([180.0, 90.0])
    m(x[:batch])  # warm-up
    t0 = time.process_time()
    for c in x.split(batch):
        m(c)
    dt = time.process_time() - t0
    torch.set_num_threads(threads)
    return dt / n * SERVER_PREDICTIONS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="run out/ dirs with metrics.json and best.pt")
    ap.add_argument("--ckpt", default="best")
    ap.add_argument("--no-greedy", action="store_true", help="use every run instead of greedy selection")
    ap.add_argument("--cpu-budget-s", type=float, default=450.0, help="summed CPU estimate allowed (server limit 600)")
    a = ap.parse_args()
    data = Path(os.environ.get("DATA_DIR", "data"))
    out = Path(os.environ.get("OUT_DIR", "outputs"))
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    members, info = [], []
    for r in a.runs:
        r = Path(r).expanduser()
        args = argparse.Namespace(**json.loads((r / "metrics.json").read_text())["args"])
        frozen = None if getattr(args, "frozen", "none") == "none" else load_frozen(args.frozen, data / "weights")
        m = build(args, frozen)
        m.load_state_dict(torch.load(r / f"{a.ckpt}.pt", map_location="cpu"))
        members.append(m.to(dev).eval())
        info.append({"run": str(r), "args": vars(args)})
    first = info[0]["args"]
    for g in info:
        assert g["args"]["val_frac"] == first["val_frac"], "members must share the val5 split"
    x, y = (t.to(dev) for t in load(data / first["train_file"]))
    tx, ty = (t.to(dev) for t in load(data / first["test_file"]))
    perm = torch.randperm(len(y), generator=torch.Generator().manual_seed(0)).to(dev)
    vi = perm[: int(first["val_frac"] * len(y))]
    xva, yva = x[vi], y[vi]
    del x, y
    if len(yva) == 0:  # members trained on all points: no held-out val5, use every given run
        print("members have no val5 (trained on all points): no greedy selection, val5 numbers are NaN", flush=True)
        a.no_greedy = True

    pva, pte = [], []
    for m, g in zip(members, info):
        pva.append(probs(m, xva))
        pte.append(probs(m, tx))
        g["val5_OA"] = round(scores(yva, pva[-1].argmax(1))[0], 5) if len(yva) else float("nan")
        g["test_OA"] = round(scores(ty, pte[-1].argmax(1))[0], 5)
        g["cpu_s_est"] = round(cpu_seconds(m), 1)
        print({k: g[k] for k in ("run", "val5_OA", "test_OA", "cpu_s_est")}, flush=True)

    def mix_scores(idx):
        sva = sum(pva[i] for i in idx)
        ste = sum(pte[i] for i in idx)
        va = scores(yva, sva.argmax(1))[0] if len(yva) else float("nan")
        return va, scores(ty, ste.argmax(1))[0]

    if a.no_greedy:
        chosen = list(range(len(members)))
        path = []
    else:
        chosen = [max(range(len(members)), key=lambda i: info[i]["val5_OA"])]
        best_va, _ = mix_scores(chosen)
        path = [{"members": [info[i]["run"] for i in chosen], "val5_OA": round(best_va, 5)}]
        while True:
            cpu = sum(info[i]["cpu_s_est"] for i in chosen)
            cands = [i for i in range(len(members)) if i not in chosen and cpu + info[i]["cpu_s_est"] <= a.cpu_budget_s]
            if not cands:
                break
            trial = {i: mix_scores(chosen + [i])[0] for i in cands}
            i = max(trial, key=trial.get)
            if trial[i] <= best_va:
                break
            chosen.append(i)
            best_va = trial[i]
            path.append({"added": info[i]["run"], "val5_OA": round(best_va, 5), "cpu_s_est": round(cpu + info[i]["cpu_s_est"], 1)})
            print(path[-1], flush=True)
    va, te = mix_scores(chosen)
    print(f"final mix of {len(chosen)}: val5 {va:.5f}, test {te:.5f}", flush=True)

    ens = Mean([copy.deepcopy(members[i]).cpu().eval() for i in chosen])
    torch.onnx.export(
        ens, (torch.zeros(2, 2),), input_names=["coords"], output_names=["logits"],
        dynamic_shapes=({0: torch.export.Dim("batch", min=1)},), dynamo=True,
    ).save(out / "model.onnx")
    (out / "model.onnx.data").unlink(missing_ok=True)
    strip(out / "model.onnx")
    with zipfile.ZipFile(out / "submission.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        z.write(out / "model.onnx", arcname="model.onnx")
    metrics = {
        "run_id": os.environ.get("RUN_ID"),
        "pool": [{k: g[k] for k in ("run", "val5_OA", "test_OA", "cpu_s_est")} for g in info],
        "greedy_path": path, "chosen": [info[i]["run"] for i in chosen],
        "val5_OA": round(va, 5), "acc_test_2655": round(te, 5),
        "cpu_s_est": round(sum(info[i]["cpu_s_est"] for i in chosen), 1),
        "onnx_mb": (out / "model.onnx").stat().st_size / 1e6, "zip_mb": (out / "submission.zip").stat().st_size / 1e6,
        "args": vars(a),
    }
    print(json.dumps({k: v for k, v in metrics.items() if k != "pool"}, indent=2))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
