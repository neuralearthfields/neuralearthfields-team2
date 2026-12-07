"""Train an Overfitter model on all 5 km points; export ONNX + deflated ZIP; write metrics.json.

Run: python -m overfit.train --encoder hashgrid --log2t 19 --steps 20000
Outputs in $OUT_DIR: model.pt (best E), model.onnx, submission.zip, metrics.json, log.csv.
"""

import argparse
import copy
import json
import os
import time
import zipfile
from pathlib import Path

import onnx
import torch
import torch.nn.functional as F

from overfit.baseline import load
from overfit.models import build


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", choices=["fourier", "hashgrid"], default="hashgrid")
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--fourier-n", type=int, default=512)
    ap.add_argument("--fourier-scales", type=float, nargs="+", default=[1, 4, 16, 64, 256, 1024])
    ap.add_argument("--levels", type=int, default=16)
    ap.add_argument("--feats", type=int, default=2)
    ap.add_argument("--log2t", type=int, default=19)
    ap.add_argument("--base", type=int, default=8)
    ap.add_argument("--finest", type=int, default=4096)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=65536)
    ap.add_argument("--lr", type=float, default=1e-3, help="MLP learning rate")
    ap.add_argument("--lr-enc", type=float, default=1e-2, help="encoder (grid) learning rate")
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-stop-at-zero", action="store_true", help="keep training after E = 0")
    ap.add_argument("--compile", action="store_true", help="torch.compile the training step")
    ap.add_argument("--l1", type=float, default=0.0, help="L1 weight on encoder tables (sparser, better-compressing grid)")
    ap.add_argument("--train-file", default="worldcover_train.parquet")
    ap.add_argument("--test-file", default="worldcover_test.parquet")
    return ap.parse_args()


def strip(path):
    """Drop node metadata (stack traces), doc strings and value_info: they only add bytes."""
    m = onnx.load(path)
    for n in m.graph.node:
        del n.metadata_props[:]
        n.doc_string = ""
    del m.graph.value_info[:]
    del m.metadata_props[:]
    m.doc_string = m.graph.doc_string = ""
    onnx.checker.check_model(m)
    onnx.save(m, path)


@torch.inference_mode()
def errors(model, x, y, chunk=2**18):
    return sum(int((model(a).argmax(1) != b).sum()) for a, b in zip(x.split(chunk), y.split(chunk)))


def main():
    args = parse()
    data = Path(os.environ.get("DATA_DIR", "data"))
    out = Path(os.environ.get("OUT_DIR", "outputs"))
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")

    x, y = (t.to(dev) for t in load(data / args.train_file))
    tx, ty = (t.to(dev) for t in load(data / args.test_file))
    model = build(args).to(dev)
    enc = [p for p in model.encoder.parameters()]
    opt = torch.optim.Adam(
        [{"params": enc, "lr": args.lr_enc}, {"params": model.head.parameters(), "lr": args.lr}],
        betas=(0.9, 0.99), eps=1e-15,
    )
    warm = min(500, args.steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + torch.cos(torch.tensor(s / args.steps * torch.pi)).item())
    )
    params = sum(p.numel() for p in model.parameters()) + sum(b.numel() for b in model.buffers())
    print(f"{params:,} stored values", flush=True)

    fwd = torch.compile(model) if args.compile else model
    best_e, log, t0 = None, [], time.time()
    for step in range(1, args.steps + 1):
        idx = torch.randint(0, len(y), (args.batch,), device=dev)
        loss = F.cross_entropy(fwd(x[idx]), y[idx])
        if args.l1 > 0:
            loss = loss + args.l1 * sum(p.abs().mean() for p in enc)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % args.eval_every == 0 or step == args.steps:
            model.eval()
            e = errors(model, x, y)
            model.train()
            log.append({"step": step, "loss": round(loss.item(), 5), "errors": e, "sec": round(time.time() - t0, 1)})
            print(log[-1], flush=True)
            if best_e is None or e < best_e:
                best_e = e
                torch.save(model.state_dict(), out / "model.pt")
            if e == 0 and not args.no_stop_at_zero:
                break

    model.load_state_dict(torch.load(out / "model.pt"))
    model.eval()
    e = errors(model, x, y)
    test_acc = 1 - errors(model, tx, ty) / len(ty)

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
        "run_id": os.environ.get("RUN_ID"), "args": vars(args), "stored_values": params,
        "errors_5km": e, "acc_5km": 1 - e / len(y), "acc_test_2655": test_acc,
        "onnx_mb": (out / "model.onnx").stat().st_size / 1e6, "zip_mb": zip_mb,
        "score_S": zip_mb + e**2, "train_seconds": round(time.time() - t0, 1), "log": log,
    }
    print(json.dumps({k: v for k, v in metrics.items() if k != "log"}, indent=2))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
