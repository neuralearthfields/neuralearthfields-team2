"""Grid encoder for the big interpolator students: overfit.models.HashGrid with sparse table gradients.

With sparse gradients a step only touches the table rows its batch reads, so tables of a billion values and
more train without a dense gradient and a dense Adam update each step. Same parameters and same forward
values as HashGrid: a trained model loads into overfit.models.build and exports as usual.
"""

import torch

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


def build_sparse(args):
    return Net(SparseGrid(args.levels, args.feats, args.log2t, args.base, args.finest), args.width, args.depth)
