"""Grid encoder for the big interpolator students: overfit.models.HashGrid with sparse table gradients.

With sparse gradients a step only touches the table rows its batch reads, so tables of a billion values and
more train without a dense gradient and a dense Adam update each step. Same parameters and same forward
values as HashGrid: a trained model loads into overfit.models.build and exports as usual.
"""

import math

import torch
from torch import nn

from overfit.models import PRIMES, HashGrid, Net


class SparseGrid(HashGrid):
    def forward(self, coords):
        u = (coords[:, 0] + 180) / 360
        v = (coords[:, 1] + 90) / 180
        out = []
        for r, size, dense, table in zip(self.res, self.size, self.dense, self.tables):
            x, y = u * (2 * r), v * r
            x0, y0 = x.floor(), y.floor()
            fx, fy = (x - x0)[:, None], (y - y0)[:, None]
            xi, yi = x0.long(), y0.long().clamp(0, r - 1)
            cx = (torch.stack((xi, xi + 1, xi, xi + 1), dim=1)) % (2 * r)
            cy = torch.stack((yi, yi, yi + 1, yi + 1), dim=1)
            idx = cy * (2 * r) + cx if dense else (cx * PRIMES[0] + cy * PRIMES[1]) % size
            w = torch.cat(((1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy), dim=1)
            f = torch.nn.functional.embedding(idx, table, sparse=self.training)  # [N, 4, F]
            out.append((w[:, :, None] * f).sum(1))
        return torch.cat(out, dim=1)


class RegionGrid(nn.Module):
    """Sparse grid for one longitude slice [lo, hi) (sat_student --box).

    A level that is not hashed stores only the columns of its slice (plus a margin): six slices together hold
    such a level once, not six times. A level is hashed when its slice has more than `dense_max` corners
    (default 2^log2t); hashed levels index exactly as SparseGrid does. Points outside the slice read the
    slice's edge columns: their logits are switched off by the region gate (interp_andrea.ensemble --boxes).
    """

    def __init__(self, levels, feats, log2t, base, finest, box, pad=0.05, dense_max=0):
        super().__init__()
        t = 2**log2t
        dense_max = int(dense_max) or t
        growth = math.exp((math.log(finest) - math.log(base)) / max(levels - 1, 1))
        self.res = [int(round(base * growth**i)) for i in range(levels)]
        self.off, self.width = [], []
        for r in self.res:  # first and last column (of 0 … 2r) this slice can read
            a = max(0, math.floor((box[0] - pad + 180) / 360 * 2 * r) - 1)
            b = min(2 * r, math.ceil((box[1] + pad + 180) / 360 * 2 * r) + 1)
            self.off.append(a)
            self.width.append(b - a + 1)
        self.dense = [w * (r + 1) <= dense_max for w, r in zip(self.width, self.res)]
        self.size = [w * (r + 1) if d else t for w, r, d in zip(self.width, self.res, self.dense)]
        self.tables = nn.ParameterList(nn.Parameter(torch.empty(s, feats).uniform_(-1e-4, 1e-4)) for s in self.size)
        self.out_dim = levels * feats

    def forward(self, coords):
        u = (coords[:, 0] + 180) / 360
        v = (coords[:, 1] + 90) / 180
        out = []
        for r, size, dense, off, wid, table in zip(self.res, self.size, self.dense, self.off, self.width, self.tables):
            x, y = u * (2 * r), v * r
            x0, y0 = x.floor(), y.floor()
            fx, fy = (x - x0)[:, None], (y - y0)[:, None]
            xi, yi = x0.long(), y0.long().clamp(0, r - 1)
            xs = torch.stack((xi, xi + 1, xi, xi + 1), dim=1)
            cy = torch.stack((yi, yi, yi + 1, yi + 1), dim=1)
            if dense:
                idx = cy * wid + (xs - off).clamp(0, wid - 1)
            else:
                idx = (xs % (2 * r) * PRIMES[0] + cy * PRIMES[1]) % size
            w = torch.cat(((1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy), dim=1)
            f = torch.nn.functional.embedding(idx, table, sparse=self.training)  # [N, 4, F]
            out.append((w[:, :, None] * f).sum(1))
        return torch.cat(out, dim=1)


def build_region(args):
    return Net(RegionGrid(args.levels, args.feats, args.log2t, args.base, args.finest, args.box, args.box_pad,
                          args.dense_max), args.width, args.depth)


def build_sparse(args):
    return Net(SparseGrid(args.levels, args.feats, args.log2t, args.base, args.finest), args.width, args.depth)
