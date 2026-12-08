"""Quantize a trained hash-grid model's tables to int8 (ideas O8), fine-tune until E = 0, export.

The grid tables are stored as int8 with one float scale per feature column and read back with a
standard ONNX DequantizeLinear; the small MLP stays float32. Quantization-aware fine-tuning uses
fake quantization (straight-through) so the exported int8 model makes exactly the counted errors.

Run: python -m overfit.quant --init ~/nef/runs/<RUN_ID>/out [--qat-steps 20000]
Outputs in $OUT_DIR: model_q.pt, model.onnx, submission.zip, metrics.json.
"""

import argparse
import copy
import json
import math
import os
import time
import zipfile
import zlib
from pathlib import Path

import numpy as np
import onnx
import torch
import torch.nn.functional as F
from onnx import helper, numpy_helper
from torch import nn
from torch.nn.utils import parametrize

from overfit.baseline import load
from overfit.models import build
from overfit.rezip import best_layout, write_zip
from overfit.train import batch_idx, errors, errors_and_pool, strip


CLIP_PCT = 100.0  # set from --clip-pct: scale from this percentile of |w| per column (outliers are clamped)


def scale_of(w, qmax):
    # qmax as a tensor on w's device: on CUDA a division by a Python number is a multiplication by its reciprocal,
    # one bit away from the division by a tensor, and weights that sit on a rounding boundary then get another code
    qmax = torch.as_tensor(qmax, dtype=w.dtype, device=w.device)
    a = w.detach().abs()
    top = a.amax(dim=0) if CLIP_PCT >= 100 else torch.quantile(a, CLIP_PCT / 100, dim=0)
    return (top / qmax).clamp_min(1e-12)  # one scale per column


def quantize(w, qmax):
    s = scale_of(w, qmax)
    return (w.detach() / s).round().clamp(-qmax, qmax), s


class FakeQuant(nn.Module):
    """qmax: largest code, one number or one per column. learn > 0 (the number of columns): the step of each column is
    learned (ideas O27): its largest code is qmax * exp(-log_gain), and a larger gain means fewer codes in use."""

    def __init__(self, qmax, mask=None, learn=0, gmax=2.0, device=None):
        super().__init__()
        if torch.is_tensor(qmax) and qmax.ndim == 0:
            self.register_buffer("qmax", qmax)  # one number that changes during training (@quant --qmax-anneal)
        else:
            self.qmax = qmax
        self.gmax = gmax
        self.register_buffer("mask", mask)  # 1 = keep, 0 = pruned (fixed at 0)
        self.log_gain = nn.Parameter(torch.zeros(learn, device=device)) if learn else None

    def step(self, w):
        top = self.qmax * torch.exp(-self.log_gain.clamp(0, self.gmax))  # largest code per column
        return (w.detach().abs().amax(dim=0) / top).clamp_min(1e-12)

    def forward(self, w):
        if self.mask is not None:
            w = w * self.mask
        if self.log_gain is None:
            q, s = quantize(w, self.qmax)
            return q * s + (w - w.detach())  # exact int8 values forward, straight-through gradient
        s = self.step(w)
        u = w / s
        return (u + (u.round() - u).detach()) * s  # value s * round(w / s); gradient 1 to w, round(u) - u to the step

    def max_code(self, w):
        """Largest code per column of the values this module produces (what @quant needs to store them exactly)."""
        with torch.no_grad():
            if self.mask is not None:
                w = w * self.mask
            return (w / self.step(w)).round().abs().amax(dim=0).clamp_min(1)


def fix_last(model, x, y, steps, m0, lr_rel, chunk=2**18, threads=2, every=100, band=1.0):
    """Fix the last errors by moving only the last layer, kept in fp32 (ideas O30). Everything before it is frozen at its
    stored values, so the logits are linear in what moves: a convex problem with no rounding, solved on all points at once
    (hinge loss on the logit margin, target m0). Keeps the state with the fewest errors, then the largest smallest margin."""
    last = [m for m in model.head if isinstance(m, nn.Linear)][-1]
    # Features from the CPU model: the ONNX is exported from it, and the evaluator runs on a CPU. The GPU model differs
    # (CUDA divides by a constant with a reciprocal multiplication, so the position inside the finest cells moves by about
    # 0.001 and the logits, up to 500 in size, by up to 0.05): a point right by 0.05 on the GPU can be wrong in the evaluator.
    torch.set_num_threads(min(torch.get_num_threads(), threads))  # several stages share one job's cores (overfit.multi)
    cpu, xc = copy.deepcopy(model).cpu().eval(), x.cpu()
    with torch.no_grad():
        h = torch.cat([cpu.head[:-1](cpu.encoder(a)) for a in xc.split(chunk)]).to(x.device)
    W, b = last.weight.detach().clone().requires_grad_(True), last.bias.detach().clone().requires_grad_(True)
    lr0 = lr_rel * float(W.detach().abs().mean())
    opt = torch.optim.Adam([W, b], lr=lr0)

    def margins(hh, yy):
        lg = hh @ W.t() + b
        return lg.gather(1, yy[:, None])[:, 0] - lg.scatter(1, yy[:, None], float("-inf")).amax(1)

    # Only points below the target margin have a gradient, so the steps run on a working set: every point within `band`
    # of the target at one of the full passes (one every `every` steps). Same updates as full-batch steps, far cheaper.
    best, S = None, None
    for step in range(steps + 1):
        for g in opt.param_groups:
            g["lr"] = lr0 * 0.5 * (1 + math.cos(math.pi * step / (steps + 1)))
        if step % every == 0 or step == steps:
            with torch.no_grad():
                mg = margins(h, y)
            e, low = int((mg <= 0).sum()), float(mg.min())
            if best is None or (e, -low) < best[0]:
                best = ((e, -low), W.detach().clone(), b.detach().clone())
            idx = (mg < m0 + band).nonzero()[:, 0]
            S = idx if S is None else torch.unique(torch.cat([S, idx]))
            hS, yS = h[S], y[S]
            if step % (10 * every) == 0 or step == steps or (e == 0 and low >= m0):
                print({"fix_last": step, "errors": e, "min_margin": round(low, 5), "below_target": int((mg < m0).sum()), "working_set": len(S)}, flush=True)
            if step == steps or (e == 0 and low >= m0):
                break
        loss = F.relu(m0 - margins(hS, yS)).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        last.weight.copy_(best[1])
        last.bias.copy_(best[2])
    print(f"fix_last: best state has {best[0][0]} errors, smallest margin {-best[0][1]:.5f}", flush=True)
    cpu = copy.deepcopy(model).cpu().eval()
    e_cpu = errors(cpu, xc, y.cpu())
    print(f"fix_last: errors on the CPU model {e_cpu}, on the GPU model {errors(model, x, y)}", flush=True)
    return e_cpu  # the count that matches the evaluator


class FakeHalf(nn.Module):
    """Weights rounded to float16 in the forward pass, straight-through gradient."""

    def forward(self, w):
        return w.half().float() + (w - w.detach())


def half_onnx(path, names):
    """Store the named float32 initializers as float16, read back with a Cast (same values)."""
    m = onnx.load(path)
    inits = {t.name: t for t in m.graph.initializer}
    nodes = []
    for name in names:
        w = numpy_helper.to_array(inits[name])
        h = w.astype(np.float16)
        assert np.array_equal(h.astype(np.float32), w), f"{name}: not exact in float16"
        m.graph.initializer.remove(inits[name])
        m.graph.initializer.append(numpy_helper.from_array(h, name + "_h"))
        nodes.append(helper.make_node("Cast", [name + "_h"], [name], to=onnx.TensorProto.FLOAT))
    for n in reversed(nodes):
        m.graph.node.insert(0, n)
    onnx.checker.check_model(m)
    onnx.save(m, path)


def prune_mask(w, frac):
    """Keep the largest (1 - frac) of |w| in this table; the rest become fixed zeros."""
    if frac <= 0:
        return None
    thr = torch.quantile(w.detach().abs().flatten().float()[: 2**24], frac)
    return (w.detach().abs() > thr).to(w.dtype)


def to_int8_onnx(path, tables):
    """Replace each float table initializer by int8 + scale -> DequantizeLinear (same values)."""
    m = onnx.load(path)
    inits = {t.name: t for t in m.graph.initializer}
    nodes = []
    for name, (q, s) in tables.items():
        q, s = q.cpu().to(torch.int8), s.cpu().float()
        w = numpy_helper.to_array(inits[name])
        assert np.array_equal(q.float().numpy() * s.numpy(), w), f"{name}: ONNX table differs from int8 values"
        m.graph.initializer.remove(inits[name])
        m.graph.initializer.extend([
            numpy_helper.from_array(q.numpy(), name + "_q"),
            numpy_helper.from_array(s.numpy().astype(np.float32), name + "_scale"),
            numpy_helper.from_array(np.zeros(len(s), np.int8), name + "_zp"),
        ])
        nodes.append(helper.make_node("DequantizeLinear", [name + "_q", name + "_scale", name + "_zp"], [name], axis=1))
    for n in reversed(nodes):
        m.graph.node.insert(0, n)
    onnx.checker.check_model(m)
    onnx.save(m, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True, help="run out/ dir with model.pt and metrics.json")
    ap.add_argument("--bits", type=float, default=8, help="may be fractional: 7.66 gives codes in [-100, 100]")
    ap.add_argument("--qat-steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=65536)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-enc", type=float, default=1e-3)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hard-frac", type=float, default=0.0, help="share of each batch from hard points; 0 = off")
    ap.add_argument("--hard-margin", type=float, default=2.0)
    ap.add_argument("--hinge", type=float, default=0.0, help="fine-tune with a hinge loss on the logit margin (this target) instead of cross-entropy: "
                    "points above the target give no gradient, so a repair pass changes few stored values (0 = off)")
    ap.add_argument("--compile", action="store_true", help="torch.compile the QAT step")
    ap.add_argument("--give-up-step", type=int, default=0, help="at this QAT step, stop if errors > --give-up-errors; 0 = off")
    ap.add_argument("--give-up-errors", type=int, default=100)
    ap.add_argument("--clip-pct", type=float, default=100.0, help="scale from this percentile of |w| per column; 100 = max")
    ap.add_argument("--prune-frac", type=float, default=0.0, help="zero the smallest |w| share of each table, fixed during QAT")
    ap.add_argument("--dense-bits", type=int, default=-1, help="bits of the extra dense level (train --dense-res); -1 = as trained, 0 = --bits")
    ap.add_argument("--polish-steps", type=int, default=0,
                    help="ideas O23: before the repair, this many int8 training steps with L1 on the stored values (--l1, --l1-mlp), rates decaying to 0, to shrink a model that already fits")
    ap.add_argument("--polish-lr", type=float, default=1e-4)
    ap.add_argument("--polish-lr-enc", type=float, default=1e-3)
    ap.add_argument("--l1", type=float, default=0.0, help="polish: L1 weight on the tables (as overfit.train --l1)")
    ap.add_argument("--l1-mlp", type=float, default=0.0, help="polish: L1 weight on the MLP matrices")
    ap.add_argument("--cosine", action="store_true", help="decay both learning rates to 0 over --qat-steps (a constant rate keeps a floor of errors on grids at their limit)")
    ap.add_argument("--mlp-half", action="store_true", help="store the MLP weights as float16 (fine-tuned through the rounding)")
    ap.add_argument("--qmax-tables", default="", help="largest code per table, comma separated in level order (e.g. 127,127,80,63): coarser steps for the tables that tolerate them (ideas O27); overrides --bits")
    ap.add_argument("--qmax-anneal", type=int, default=0, help="with --qmax-tables: lower each table's largest code smoothly from --qmax-from to its target over this many fine-tune steps, on the unrounded weights (one jump or several re-roundings add more rounding noise)")
    ap.add_argument("--qmax-from", default="127", help="largest code at the start of --qmax-anneal (the grid the model is on): one number, or one per table, comma separated")
    ap.add_argument("--l1-codes", type=float, default=0.0,
                    help="rate penalty in the fine-tune loop (ideas O29): weight of the mean |code| of the stored table values "
                         "(|w| / the column's step), so values move toward 0 and the file packs smaller at the same largest codes. "
                         "With it the loop also runs from 0 errors, does not stop at the first 0, and keeps the last state with the fewest errors")
    ap.add_argument("--fix-last", type=int, default=0, help="after the fine-tune loop, if errors are left: this many full-batch steps on the last "
                    "layer only, which is then stored in fp32 (about 4 kB more for MLP width 128); ideas O30")
    ap.add_argument("--fix-max-errors", type=int, default=300, help="skip the --fix-last solve above this many errors (it clears about 65; the last layer still stays fp32)")
    ap.add_argument("--fix-margin", type=float, default=0.1, help="logit margin the --fix-last steps aim for on every point")
    ap.add_argument("--fix-lr", type=float, default=1e-3, help="--fix-last step size, relative to the mean |weight| of the last layer")
    ap.add_argument("--keep-last", action="store_true", help="export the state at the end of the fine-tune loop, not the one with the fewest errors "
                    "(a push with --l1-codes at higher rates, to be followed by repair passes)")
    ap.add_argument("--l1-codes-until", type=float, default=0.6, help="the rate penalty acts for this fraction of --qat-steps; the rest only repairs")
    ap.add_argument("--mlp-bits", type=int, default=0, help="store the MLP weight matrices as integers of this many bits, like the tables (0 = off; not with --mlp-half)")
    args = ap.parse_args()
    global CLIP_PCT
    CLIP_PCT = args.clip_pct
    qmax = round(2 ** (args.bits - 1)) - 1

    init = Path(args.init).expanduser()
    src = init  # --init may be an earlier @quant stage (model_q.pt): follow it back to the training run for the model's arguments
    while not (src / "model.pt").exists():
        src = Path(json.loads((src / "metrics.json").read_text())["init"])
    targs = argparse.Namespace(**json.loads((src / "metrics.json").read_text())["args"])
    data = Path(os.environ.get("DATA_DIR", "data"))
    out = Path(os.environ.get("OUT_DIR", "outputs"))
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)

    x, y = (t.to(dev) for t in load(data / targs.train_file))
    tx, ty = (t.to(dev) for t in load(data / targs.test_file))
    model = build(targs).to(dev)
    model.load_state_dict(torch.load(init / ("model.pt" if (init / "model.pt").exists() else "model_q.pt"), map_location=dev))
    model.eval()
    e_fp32 = errors(model, x, y)
    nt = len(model.encoder.tables)
    dbits = getattr(targs, "dense_bits", 0) if args.dense_bits < 0 else args.dense_bits
    qmaxes = [qmax] * nt
    if getattr(model.encoder, "extra", 0) and dbits:
        qmaxes[-1] = 2 ** (dbits - 1) - 1
    if args.qmax_tables:
        qmaxes = [int(v) for v in args.qmax_tables.split(",")]
        assert len(qmaxes) == nt, f"--qmax-tables needs {nt} numbers"
    elif (init / "qmax.pt").exists():  # trained with learned steps (train --learn-step): the largest code of each column
        qmaxes = [m.to(dev) for m in torch.load(init / "qmax.pt", map_location=dev)]
        print("largest code per table (mean over columns):", [round(float(m.mean()), 1) for m in qmaxes], flush=True)
    froms = [float(v) for v in str(args.qmax_from).split(",")]
    froms = froms * nt if len(froms) == 1 else froms
    assert len(froms) == nt, f"--qmax-from needs 1 or {nt} numbers"
    masks = []
    for i in range(nt):
        mask = prune_mask(model.encoder.tables[i], args.prune_frac)
        masks.append(mask)
        q0 = torch.tensor(max(froms[i], float(qmaxes[i])), device=dev) if args.qmax_anneal else qmaxes[i]
        parametrize.register_parametrization(model.encoder.tables, str(i), FakeQuant(q0, mask))
    assert not (args.mlp_half and args.mlp_bits), "--mlp-half or --mlp-bits, not both"
    linears = [(f"head.{i}", m) for i, m in enumerate(model.head) if isinstance(m, nn.Linear)]
    if getattr(model, "prior", None) is not None:
        linears += [(f"prior.{i}", m) for i, m in enumerate(model.prior) if isinstance(m, nn.Linear)]
    halves = [m for _, m in linears] if args.mlp_half else []
    for m in halves:
        parametrize.register_parametrization(m, "weight", FakeHalf())
    mlp_qmax = 2 ** (args.mlp_bits - 1) - 1 if args.mlp_bits else 0
    last_head = [m for m in model.head if isinstance(m, nn.Linear)][-1]
    qlin = [(n, m) for n, m in linears if not (args.fix_last and m is last_head)]  # --fix-last: the last layer stays fp32
    for _, m in qlin if mlp_qmax else []:
        parametrize.register_parametrization(m, "weight", FakeQuant(mlp_qmax))
    e_ptq = errors(model, x, y)
    print(f"fp32 E = {e_fp32}, int{args.bits} PTQ E = {e_ptq}", flush=True)

    log, t0, e = [], time.time(), e_ptq
    fwd = None
    if args.polish_steps > 0:
        tabs = [model.encoder.tables.parametrizations[str(i)].original for i in range(nt)]
        mats = [m.parametrizations.weight.original if parametrize.is_parametrized(m, "weight") else m.weight for _, m in linears]
        enc = list(model.encoder.parameters())
        opt = torch.optim.Adam(
            [{"params": enc, "lr": args.polish_lr_enc}, {"params": [p for n, p in model.named_parameters() if not n.startswith("encoder.")], "lr": args.polish_lr}],
            betas=(0.9, 0.99), eps=1e-15,
        )
        _, pool = errors_and_pool(model, x, y, args.hard_margin)
        fwd = torch.compile(model) if args.compile else model
        model.train()
        for step in range(1, args.polish_steps + 1):
            for g, base in zip(opt.param_groups, (args.polish_lr_enc, args.polish_lr)):
                g["lr"] = base * 0.5 * (1 + math.cos(math.pi * (step - 1) / args.polish_steps))
            idx = batch_idx(len(y), args.batch, pool, args.hard_frac, dev)
            loss = F.cross_entropy(fwd(x[idx]), y[idx])
            if args.l1 > 0:
                loss = loss + args.l1 * sum(t.abs().mean() for t in tabs)
            if args.l1_mlp > 0:
                loss = loss + args.l1_mlp * sum(w.abs().mean() for w in mats)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step % 500 == 0 or step == args.polish_steps:
                model.eval()
                e, pool = errors_and_pool(model, x, y, args.hard_margin)
                model.train()
                log.append({"polish": step, "loss": round(loss.item(), 6), "errors": e, "hard": len(pool), "sec": round(time.time() - t0, 1)})
                print(log[-1], flush=True)
        model.eval()
        e = errors(model, x, y)
        print(f"after polish: E = {e}", flush=True)
    if (e > 0 or args.qmax_anneal or args.l1_codes) and args.qat_steps > 0:
        fqs = [model.encoder.tables.parametrizations[str(i)][0] for i in range(nt)]
        enc = list(model.encoder.parameters())
        opt = torch.optim.Adam(
            [{"params": enc, "lr": args.lr_enc}, {"params": [p for n, p in model.named_parameters() if not n.startswith("encoder.")], "lr": args.lr}],
            betas=(0.9, 0.99), eps=1e-15,
        )
        _, pool = errors_and_pool(model, x, y, args.hard_margin)
        best_e, best_state = e, copy.deepcopy(model.state_dict())
        fwd = fwd if fwd is not None else (torch.compile(model) if args.compile else model)  # no `or`: a compiled module has no len()
        model.train()
        for step in range(1, args.qat_steps + 1):
            if args.cosine:
                for g, base in zip(opt.param_groups, (args.lr_enc, args.lr)):
                    g["lr"] = base * 0.5 * (1 + math.cos(math.pi * (step - 1) / args.qat_steps))
            if args.qmax_anneal and step <= args.qmax_anneal:
                for f, target, start in zip(fqs, qmaxes, froms):  # geometric path from the start code to the target, exact at the end
                    start = max(start, target)
                    f.qmax.fill_(float(target) if step == args.qmax_anneal else start * (target / start) ** (step / args.qmax_anneal))
                if step == args.qmax_anneal:
                    best_e = 10 ** 9  # only states on the target codes count
            idx = batch_idx(len(y), args.batch, pool, args.hard_frac, dev)
            if args.hinge > 0:  # only points below the margin have a gradient, so only the table entries they use move
                lg, yy = fwd(x[idx]), y[idx]
                mg = lg.gather(1, yy[:, None])[:, 0] - lg.scatter(1, yy[:, None], float("-inf")).amax(1)
                loss = F.relu(args.hinge - mg).sum() / max(1, int((mg < args.hinge).sum()))
            else:
                loss = F.cross_entropy(fwd(x[idx]), y[idx])
            if args.l1_codes > 0 and step <= args.l1_codes_until * args.qat_steps:
                raw = [model.encoder.tables.parametrizations[str(i)].original for i in range(nt)]
                n_all = sum(w.numel() for w in raw)
                loss = loss + args.l1_codes * sum((w.abs() / scale_of(w, f.qmax)).sum() for w, f in zip(raw, fqs)) / n_all
            if args.l1 > 0 and not args.polish_steps:  # keep the tables sparse during a longer fine-tune (as in training)
                loss = loss + args.l1 * sum(model.encoder.tables.parametrizations[str(i)].original.abs().mean() for i in range(nt))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step % args.eval_every == 0:
                model.eval()
                e, pool = errors_and_pool(model, x, y, args.hard_margin)
                model.train()
                log.append({"step": step, "loss": round(loss.item(), 6), "errors": e, "hard": len(pool), "sec": round(time.time() - t0, 1)})
                print(log[-1], flush=True)
                if step < args.qmax_anneal:
                    continue  # still on the way to the target codes
                if e < best_e or (args.l1_codes and e == best_e):  # with the rate penalty a later state is a smaller file
                    best_e, best_state = e, copy.deepcopy(model.state_dict())
                if e == 0 and not (args.l1_codes and step < args.qat_steps):
                    break
                if args.give_up_step and step >= args.give_up_step and e > args.give_up_errors:
                    print(f"giving up at step {step}: {e} errors", flush=True)
                    break
        if not args.keep_last:
            model.load_state_dict(best_state)
        model.eval()
        e = errors(model, x, y)

    qtables = {}
    with torch.no_grad():
        for i in range(len(model.encoder.tables)):
            parametrize.remove_parametrizations(model.encoder.tables, str(i), leave_parametrized=False)
            t = model.encoder.tables[i]
            if masks[i] is not None:
                t.mul_(masks[i])
            q, s = quantize(t, qmaxes[i])
            t.copy_(q * s)
            qtables[f"encoder.tables.{i}"] = (q, s)
        for m in halves:
            parametrize.remove_parametrizations(m, "weight", leave_parametrized=True)
        for i, m in qlin if mlp_qmax else []:
            parametrize.remove_parametrizations(m, "weight", leave_parametrized=False)
            q, s = quantize(m.weight, mlp_qmax)
            m.weight.copy_(q * s)
            qtables[f"{i}.weight"] = (q, s)
    fixed = False
    if args.fix_last and 0 < e <= args.fix_max_errors:
        e = fix_last(model, x, y, args.fix_last, args.fix_margin, args.fix_lr)
        fixed = True
    elif args.fix_last and e:
        print(f"fix_last: skipped, {e} errors are more than --fix-max-errors {args.fix_max_errors}", flush=True)
    assert fixed or errors(model, x, y) == e
    test_acc = 1 - errors(model, tx, ty) / len(ty)
    torch.save(model.state_dict(), out / "model_q.pt")

    cpu = copy.deepcopy(model).cpu().eval()
    torch.onnx.export(
        cpu, (torch.zeros(2, 2),), input_names=["coords"], output_names=["logits"],
        dynamic_shapes=({0: torch.export.Dim("batch", min=1)},), dynamo=True,
    ).save(out / "model.onnx")
    (out / "model.onnx.data").unlink(missing_ok=True)
    strip(out / "model.onnx")
    to_int8_onnx(out / "model.onnx", qtables)
    if args.mlp_half:
        half_onnx(out / "model.onnx", [f"{n}.weight" for n, _ in linears])
    best_layout(out / "model.onnx")
    write_zip(out / "submission.zip", out / "model.onnx")

    zip_mb = (out / "submission.zip").stat().st_size / 1e6
    metrics = {
        "run_id": os.environ.get("RUN_ID"), "init": str(init), "args": vars(args), "train_args": vars(targs),
        "zero_frac": float(sum(int((q == 0).sum()) for q, _ in qtables.values()) / sum(q.numel() for q, _ in qtables.values())),
        "errors_fp32": e_fp32, "errors_ptq": e_ptq, "errors_5km": e, "acc_test_2655": test_acc,
        "table_zlib_kb": {k.split(".")[-1] if k.startswith("encoder") else k: round(len(zlib.compress(q.cpu().to(torch.int8).numpy().tobytes(), 9)) / 1e3, 1) for k, (q, _) in qtables.items()},
        "onnx_mb": (out / "model.onnx").stat().st_size / 1e6, "zip_mb": zip_mb,
        "score_S": zip_mb + e**2, "qat_seconds": round(time.time() - t0, 1), "log": log,
    }
    print(json.dumps({k: v for k, v in metrics.items() if k != "log"}, indent=2))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
