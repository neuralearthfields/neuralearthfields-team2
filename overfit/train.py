"""Train an Overfitter model on all 5 km points; export ONNX + deflated ZIP; write metrics.json.

Run: python -m overfit.train --encoder hashgrid --log2t 19 --steps 20000
Outputs in $OUT_DIR: model.pt (best E), model.onnx, submission.zip, metrics.json, log.csv.
"""

import argparse
import copy
import json
import os
import sys
import time
import zipfile
from pathlib import Path

import onnx
import torch
import torch.nn.functional as F

from overfit.baseline import load
from overfit.models import build
from overfit.rezip import write_zip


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
    ap.add_argument("--table-size", type=int, default=0, help="entries per hashed level, any number (overrides --log2t); 0 = 2^log2t")
    ap.add_argument("--table-sizes", default="", help="entries per level, comma separated in level order, 0 = the common size (more entries on some levels only)")
    ap.add_argument("--equal-area", action="store_true", help="vertical grid axis sin(lat): every grid cell covers the same area")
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
    ap.add_argument("--hard-frac", type=float, default=0.0,
                    help="share of each batch drawn from hard points (wrong or margin < --hard-margin); 0 = off")
    ap.add_argument("--hard-margin", type=float, default=2.0, help="logit margin below which a point counts as hard")
    ap.add_argument("--hard-below", type=int, default=100000, help="use hard batches only once errors are below this")
    ap.add_argument("--hard-eval-every", type=int, default=250, help="eval (and refresh the hard pool) this often once hard batches are on")
    ap.add_argument("--give-up-at", type=float, default=0.8, help="fraction of --steps at which --give-up-errors is checked (errors fall late: 0.6 is too early)")
    ap.add_argument("--give-up-errors", type=int, default=0, help="stop (exit 3, no export) if errors are still above this; 0 = off")
    ap.add_argument("--early-at", type=float, default=0.6, help="fraction of --steps at which --early-errors is checked")
    ap.add_argument("--early-errors", type=int, default=0, help="first, looser give-up check (frees the slot of a hopeless run sooner); 0 = off")
    ap.add_argument("--qat-from", type=float, default=0.0,
                    help="from this fraction of --steps on, train through int8 fake quantization of the grid tables; 0 = off")
    ap.add_argument("--qat-bits", type=float, default=8, help="may be fractional: 7.66 gives codes in [-100, 100]")
    ap.add_argument("--qat-mlp-bits", type=int, default=0,
                    help="under --qat-from, also train the MLP weight matrices through this many bits (export with @quant --mlp-bits); 0 = off")
    ap.add_argument("--qat-qmax-tables", default="", help="with --qat-from: largest code per table, comma separated in level order (overrides --qat-bits); export with the same @quant --qmax-tables")
    ap.add_argument("--qat-qmax-until", type=float, default=0.0,
                    help="with --qat-qmax-tables: lower each table's largest code smoothly from --qat-qmax-from at the int8 switch to its "
                         "target at this fraction of the steps (0 = jump at the switch). The best state is counted from there on")
    ap.add_argument("--qat-qmax-from", type=float, default=127.0, help="largest code at the int8 switch under --qat-qmax-until")
    ap.add_argument("--l1-codes", type=float, default=0.0,
                    help="with --qat-from: rate penalty from the int8 switch on (ideas O29): weight of the mean |code| of the table values "
                         "(|w| / the column's step). Unlike --l1 the network cannot cancel it by shrinking a whole column")
    ap.add_argument("--learn-step", type=float, default=0.0, help="with --qat-from: learn the quantization step of each table column; this is the weight of the reward for coarser steps (ideas O27)")
    ap.add_argument("--lr-gain", type=float, default=1e-4, help="learning rate of the step gains (--learn-step)")
    ap.add_argument("--gain-max", type=float, default=2.0, help="largest log gain: the largest code is at least qmax * exp(-this)")
    ap.add_argument("--qat-clip", type=float, default=100.0, help="scale from this percentile of |w| per column during --qat-from (export with the same @quant --clip-pct)")
    ap.add_argument("--dense-res", type=int, default=0,
                    help="add one never-hashed level with this many lat cells (twice as many in lon), in raster order; 0 = off (ideas O14)")
    ap.add_argument("--dense-feats", type=int, default=4)
    ap.add_argument("--dense-bits", type=int, default=0, help="bits of the dense level (--qat-from and @quant); 0 = same as the other tables")
    ap.add_argument("--tv", type=float, default=0.0,
                    help="weight on the mean |difference| of east-west neighbours in the dense level, in units of the column maximum (equal neighbours compress)")
    ap.add_argument("--l1-dense", type=float, default=0.0, help="L1 weight on the dense level, in units of the column maximum")
    ap.add_argument("--gate", action="store_true",
                    help="scale the hashed levels' features by a gate in (0, 1) computed from the never-hashed levels")
    ap.add_argument("--prior-levels", type=int, default=0,
                    help="a small extra head on the first K levels gives a coarse guess; the main head's output is added to it (ideas O17); 0 = off")
    ap.add_argument("--prior-gate", action="store_true", help="scale the main head's output by a gate in (0, 1) computed from the first K levels")
    ap.add_argument("--aux", type=float, default=0.0, help="weight of the cross-entropy of the coarse guess alone (on the random part of the batch)")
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


@torch.inference_mode()
def errors_and_pool(model, x, y, margin, chunk=2**18):
    """Error count and the indices of hard points: wrong, or right by a logit margin below `margin`."""
    e, pool = 0, []
    for i in range(0, len(y), chunk):
        lg, t = model(x[i:i + chunk]), y[i:i + chunk]
        e += int((lg.argmax(1) != t).sum())
        true = lg.gather(1, t[:, None])[:, 0]
        other = lg.scatter(1, t[:, None], float("-inf")).amax(1)
        pool.append(torch.nonzero(true - other < margin)[:, 0] + i)
    return e, torch.cat(pool)


def plain_state(model):
    """State dict with parametrized (fake-quantized) tables written as plain tensors of their current values."""
    sd = model.state_dict()
    if not any(".parametrizations." in k for k in sd):
        return sd
    out = {k: v for k, v in sd.items() if ".parametrizations." not in k}
    for i, t in enumerate(model.encoder.tables):
        out[f"encoder.tables.{i}"] = t.detach().clone()
    for name, m in model.named_modules():
        if isinstance(m, torch.nn.Linear) and hasattr(m, "parametrizations"):
            out[f"{name}.weight"] = m.weight.detach().clone()
    return out


def mlp_linears(model):
    """The Linear layers of the output heads (not the gates)."""
    heads = [model.head] + ([model.prior] if getattr(model, "prior", None) is not None else [])
    return [m for h in heads for m in h if isinstance(m, torch.nn.Linear)]


def raw_tables(model):
    """The grid tables' trainable tensors, in level order (under fake quantization: the unquantized originals)."""
    t = model.encoder.tables
    if hasattr(t, "parametrizations"):
        return [t.parametrizations[str(i)].original for i in range(len(t))]
    return list(t)


def batch_idx(n, batch, pool, frac, dev):
    """Random indices, with a share `frac` drawn from the hard pool (if any)."""
    k = int(batch * frac) if pool is not None and len(pool) else 0
    idx = torch.randint(0, n, (batch - k,), device=dev)
    if k:
        idx = torch.cat((idx, pool[torch.randint(0, len(pool), (k,), device=dev)]))
    return idx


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
    tabs = raw_tables(model)
    opt = torch.optim.Adam(
        [{"params": enc, "lr": args.lr_enc}, {"params": [p for n, p in model.named_parameters() if not n.startswith("encoder.")], "lr": args.lr}],
        betas=(0.9, 0.99), eps=1e-15,
    )
    warm = min(500, args.steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + torch.cos(torch.tensor(s / args.steps * torch.pi)).item())
    )
    params = sum(p.numel() for p in model.parameters()) + sum(b.numel() for b in model.buffers())
    print(f"{params:,} stored values", flush=True)
    extra = getattr(model.encoder, "extra", 0)
    if extra:
        dr = model.encoder.res[-1]
        used = model.encoder.touched(x).view(dr + 1, 2 * dr)
        pair = (used[:, 1:] & used[:, :-1])[:, :, None]
        n_pair, n_used = max(int(pair.sum()), 1), max(int(used.sum()), 1)
        print(f"dense level {dr}: {n_used:,} of {used.numel():,} entries are used by a training point", flush=True)

    fwd = torch.compile(model) if args.compile else model
    best_e, log, t0, pool, gave_up = None, [], time.time(), None, False
    fqs, share = [], []  # learned quantization steps (--learn-step), set at the switch to int8
    fq_all = []  # the tables' fake-quantization modules, set at the switch to int8
    aq, aqf, q_start, q_end = [], [], 0, 0  # smooth lowering of the codes (--qat-qmax-until): (start, target) per table
    every = args.eval_every
    for step in range(1, args.steps + 1):
        if args.qat_from and step == int(args.qat_from * args.steps):
            from torch.nn.utils import parametrize
            from overfit import quant as Q
            from overfit.quant import FakeQuant
            Q.CLIP_PCT = args.qat_clip
            qmax = round(2 ** (args.qat_bits - 1)) - 1
            nt = len(model.encoder.tables)
            qms = [int(v) for v in args.qat_qmax_tables.split(",")] if args.qat_qmax_tables else []
            q_start, q_end = step, int(args.qat_qmax_until * args.steps) if qms and args.qat_qmax_until > args.qat_from else 0
            assert not qms or len(qms) == nt, f"--qat-qmax-tables needs {nt} numbers"
            for i in range(nt):
                qm = 2 ** (args.dense_bits - 1) - 1 if extra and args.dense_bits and i == nt - 1 else qmax
                qm = qms[i] if qms else qm
                if q_end:  # one number that changes during training
                    aq.append((max(args.qat_qmax_from, float(qm)), float(qm)))
                    qm = torch.tensor(aq[-1][0], device=dev)
                learn = model.encoder.tables[i].shape[1] if args.learn_step else 0
                parametrize.register_parametrization(model.encoder.tables, str(i), FakeQuant(qm, learn=learn, gmax=args.gain_max, device=dev))
            if args.qat_mlp_bits:
                for m in mlp_linears(model):
                    parametrize.register_parametrization(m, "weight", FakeQuant(2 ** (args.qat_mlp_bits - 1) - 1))
            tabs = raw_tables(model)
            fq_all = [model.encoder.tables.parametrizations[str(i)][0] for i in range(nt)]
            if q_end:
                aqf = [model.encoder.tables.parametrizations[str(i)][0] for i in range(nt)]
            if args.learn_step:
                fqs = [model.encoder.tables.parametrizations[str(i)][0] for i in range(nt)]
                share = [t.numel() / sum(t.numel() for t in tabs) for t in tabs]
                opt.add_param_group({"params": [f.log_gain for f in fqs], "lr": args.lr_gain})
                sched.base_lrs.append(args.lr_gain)  # same schedule as the other groups
                sched.lr_lambdas.append(sched.lr_lambdas[0])
            fwd = torch.compile(model) if args.compile else model
            best_e = None  # errors are now counted on the quantized model
            print(f"step {step}: training through int{args.qat_bits} fake quantization", flush=True)
        if q_end and q_start < step <= q_end:
            for f, (a0, b0) in zip(aqf, aq):
                f.qmax.fill_(b0 if step == q_end else a0 * (b0 / a0) ** ((step - q_start) / (q_end - q_start)))
            if step == q_end:
                best_e = None  # errors are now counted on the target codes
                print(f"step {step}: the largest codes are at their targets", flush=True)
        idx = batch_idx(len(y), args.batch, pool, args.hard_frac, dev)
        if args.aux > 0 and args.prior_levels:
            lg, coarse = fwd(x[idx], True)
            n_rand = len(idx) - (int(args.batch * args.hard_frac) if pool is not None and len(pool) else 0)
            loss = F.cross_entropy(lg, y[idx]) + args.aux * F.cross_entropy(coarse[:n_rand], y[idx[:n_rand]])
        else:
            loss = F.cross_entropy(fwd(x[idx]), y[idx])
        if args.l1 > 0:
            loss = loss + args.l1 * sum(p.abs().mean() for p in (tabs[:-1] if extra else tabs))
        if args.l1_codes > 0 and fq_all:
            loss = loss + args.l1_codes * sum((w.abs() / Q.scale_of(w, f.qmax)).sum() for w, f in zip(tabs, fq_all)) / sum(w.numel() for w in tabs)
        if fqs:  # reward for coarser steps: the mean log gain over all stored table values (1 nat = 1.44 bits per value)
            loss = loss - args.learn_step * sum(w * f.log_gain.clamp(max=args.gain_max).mean() for w, f in zip(share, fqs))
        if extra and (args.tv > 0 or args.l1_dense > 0):
            g = model.encoder.tables[-1]  # current values: the fake-quantized ones once --qat-from is on
            g = g / g.detach().abs().amax(0).clamp_min(1e-12)
            if args.tv > 0:
                g3 = g.view(dr + 1, 2 * dr, -1)
                loss = loss + args.tv * ((g3[:, 1:] - g3[:, :-1]).abs() * pair).sum() / (n_pair * g.shape[1])
            if args.l1_dense > 0:
                loss = loss + args.l1_dense * g.abs().sum() / (n_used * g.shape[1])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % every == 0 or step == args.steps:
            model.eval()
            e, hard = errors_and_pool(model, x, y, args.hard_margin)
            model.train()
            if args.hard_frac > 0 and e < args.hard_below:
                pool, every = hard, args.hard_eval_every
            log.append({"step": step, "loss": round(loss.item(), 5), "errors": e, "hard": len(hard), "sec": round(time.time() - t0, 1)})
            print(log[-1], flush=True)
            if fqs:
                print("gains (bits saved per table):", [round(float(f.log_gain.clamp(0, args.gain_max).mean()) / 0.6931, 2) for f in fqs], flush=True)
            if (step >= q_end or step == args.steps) and (best_e is None or e < best_e):
                best_e = e
                torch.save(plain_state(model), out / "model.pt")
                if fqs:
                    torch.save([f.max_code(t).cpu() for f, t in zip(fqs, tabs)], out / "qmax.pt")
            if e == 0 and not args.no_stop_at_zero:
                break
            if args.give_up_errors and step >= args.give_up_at * args.steps and e > args.give_up_errors:
                gave_up = True
                break
            if args.early_errors and step >= args.early_at * args.steps and e > args.early_errors:
                gave_up = True
                break

    if gave_up:
        metrics = {"run_id": os.environ.get("RUN_ID"), "args": vars(args), "stored_values": params, "errors_5km": best_e,
                   "gave_up": True, "train_seconds": round(time.time() - t0, 1), "log": log}
        (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
        print(f"gave up at step {step}: {e} errors (limits {args.early_errors} at {args.early_at}, {args.give_up_errors} at {args.give_up_at})", flush=True)
        sys.exit(3)

    if args.qat_from:
        from torch.nn.utils import parametrize
        for i in range(len(model.encoder.tables)):
            if parametrize.is_parametrized(model.encoder.tables, str(i)):
                parametrize.remove_parametrizations(model.encoder.tables, str(i), leave_parametrized=True)
        for m in mlp_linears(model):
            if parametrize.is_parametrized(m, "weight"):
                parametrize.remove_parametrizations(m, "weight", leave_parametrized=True)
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
    write_zip(out / "submission.zip", out / "model.onnx")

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
