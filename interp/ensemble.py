"""Average several trained interp.b1_hash runs into one model (idea I5): mean of the members' class probabilities.

Each member is rebuilt from its run's metrics.json args and its best.pt (the val5-selected checkpoint). All members must
use the same val5 split (interp.b1_hash always splits with seed 0), so the ensemble's val5 accuracy is a fair held-out
number. Scores every member and the ensemble on val5 and on the 2,655 test points, then exports the ensemble ONNX
(logits = log of the mean probability, so argmax = the averaged vote).

Run: python -m interp.ensemble ~/nef/runs/<RUN_A>/out ~/nef/runs/<RUN_B>/out ...
Outputs in $OUT_DIR: model.onnx, submission.zip, metrics.json.
"""

import argparse
import copy
import json
import os
import sys
import zipfile
from pathlib import Path

import torch
from torch import nn

from interp.b1_hash import build, scores
from interp.pretrained import load_frozen
from overfit.baseline import load
from overfit.train import strip


class Mean(nn.Module):
    def __init__(self, members):
        super().__init__()
        self.members = nn.ModuleList(members)

    def forward(self, coords):
        p = torch.stack([m(coords).softmax(1) for m in self.members]).mean(0)
        return p.clamp_min(1e-12).log()


@torch.inference_mode()
def probs(model, x, chunk=2**17):
    return torch.cat([model(c).softmax(1) for c in x.split(chunk)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="run out/ dirs with metrics.json and best.pt")
    ap.add_argument("--ckpt", default="best")
    a = ap.parse_args()
    data = Path(os.environ.get("DATA_DIR", "data"))
    out = Path(os.environ.get("OUT_DIR", "outputs"))
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    members, margs = [], []
    for r in a.runs:
        r = Path(r).expanduser()
        args = argparse.Namespace(**json.loads((r / "metrics.json").read_text())["args"])
        frozen = None if getattr(args, "frozen", "none") == "none" else load_frozen(args.frozen, data / "weights")
        m = build(args, frozen)
        m.load_state_dict(torch.load(r / f"{a.ckpt}.pt", map_location="cpu"))
        members.append(m.to(dev).eval())
        margs.append({"run": str(r), "args": vars(args)})
    first = margs[0]["args"]
    x, y = (t.to(dev) for t in load(data / first["train_file"]))
    tx, ty = (t.to(dev) for t in load(data / first["test_file"]))
    perm = torch.randperm(len(y), generator=torch.Generator().manual_seed(0)).to(dev)
    vi = perm[: int(first["val_frac"] * len(y))]
    xva, yva = x[vi], y[vi]
    for g in margs:
        assert g["args"]["val_frac"] == first["val_frac"], "members must share the val5 split"

    res, pva, pte = [], 0, 0
    for i, (m, g) in enumerate(zip(members, margs)):
        qva, qte = probs(m, xva), probs(m, tx)
        pva, pte = pva + qva, pte + qte
        va, _ = scores(yva, qva.argmax(1))
        te, _ = scores(ty, qte.argmax(1))
        ens_va, _ = scores(yva, pva.argmax(1))
        ens_te, _ = scores(ty, pte.argmax(1))
        res.append({"run": g["run"], "val5_OA": round(va, 5), "test_OA": round(te, 5),
                    f"ensemble_of_first_{i + 1}_val5_OA": round(ens_va, 5), f"ensemble_of_first_{i + 1}_test_OA": round(ens_te, 5)})
        print(res[-1], flush=True)

    ens = Mean([copy.deepcopy(m).cpu().eval() for m in members])
    torch.onnx.export(
        ens, (torch.zeros(2, 2),), input_names=["coords"], output_names=["logits"],
        dynamic_shapes=({0: torch.export.Dim("batch", min=1)},), dynamo=True,
    ).save(out / "model.onnx")
    (out / "model.onnx.data").unlink(missing_ok=True)
    strip(out / "model.onnx")
    with zipfile.ZipFile(out / "submission.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        z.write(out / "model.onnx", arcname="model.onnx")
    metrics = {
        "run_id": os.environ.get("RUN_ID"), "members": res, "n_members": len(members),
        "val5_OA": res[-1][f"ensemble_of_first_{len(members)}_val5_OA"],
        "acc_test_2655": res[-1][f"ensemble_of_first_{len(members)}_test_OA"],
        "onnx_mb": (out / "model.onnx").stat().st_size / 1e6, "zip_mb": (out / "submission.zip").stat().st_size / 1e6,
        "argv": sys.argv[1:],
    }
    print(json.dumps(metrics, indent=2))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
