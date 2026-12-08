"""Coordinate encoders + MLP heads for the Overfitter. Input: coords [N, 2] (lon, lat degrees)."""

import math

import torch
from torch import nn

PRIMES = (1, 2654435761)


def unit_xyz(coords):
    r = coords * (math.pi / 180)
    lon, lat = r[:, 0], r[:, 1]
    return torch.stack((lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin()), dim=1)


class Fourier(nn.Module):
    """Random Fourier features of the unit-sphere point, at several scales (ideas O7)."""

    def __init__(self, n=512, scales=(1, 4, 16, 64, 256, 1024), seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        per = math.ceil(n / len(scales))
        b = torch.cat([torch.randn(per, 3, generator=g) * s for s in scales])[:n]
        self.register_buffer("B", b)
        self.out_dim = 2 * n

    def forward(self, coords):
        p = unit_xyz(coords) @ self.B.T
        return torch.cat((p.sin(), p.cos()), dim=1)


class HashGrid(nn.Module):
    """Multi-resolution 2D feature grid on (lon, lat), Instant-NGP style (ideas O4).

    Level l has `2r x r` cells (lon wraps). Levels with more than 2^log2t corners are hashed.
    """

    def __init__(self, levels=16, feats=2, log2t=19, base=8, finest=4096, dense_res=0, dense_feats=4, gate=False,
                 table_size=0, equal_area=False, table_sizes=""):
        super().__init__()
        # equal_area (ideas O22): the vertical grid axis is sin(lat), so every cell covers the same area
        # and the HEALPix training points are spread evenly over the cells at every latitude.
        self.equal_area = equal_area
        t = table_size or 2**log2t  # table_size: any entry count, for steps finer than a power of two
        growth = math.exp((math.log(finest) - math.log(base)) / max(levels - 1, 1))
        self.res = [int(round(base * growth**i)) for i in range(levels)]
        # table_sizes: "0,0,...,92682,92682": an entry count per level, 0 = the common one (more entries on some levels only)
        ts = [int(v) or t for v in table_sizes.split(",")] if table_sizes else [t] * levels
        assert len(ts) == levels, f"table_sizes needs {levels} numbers"
        self.size = [min(ti, 2 * r * (r + 1)) for ti, r in zip(ts, self.res)]
        self.dense = [2 * r * (r + 1) <= ti for ti, r in zip(ts, self.res)]
        self.tables = nn.ParameterList(
            nn.Parameter(torch.empty(s, feats).uniform_(-1e-4, 1e-4)) for s in self.size
        )
        self.out_dim = levels * feats
        self.extra = 0  # number of trailing extra levels (below)
        if dense_res:
            # One more level that is never hashed (ideas O14), stored in raster order and started at 0:
            # entries no training point uses stay exactly 0, and smooth areas give runs that deflate well.
            self.res.append(dense_res)
            self.size.append(2 * dense_res * (dense_res + 1))
            self.dense.append(True)
            self.tables.append(nn.Parameter(torch.zeros(self.size[-1], dense_feats)))
            self.out_dim += dense_feats
            self.extra = 1
        # Gate (ideas O14): one number in (0, 1) per point, computed from the never-hashed levels, scales the
        # hashed levels' features. Where the smooth levels are sure, the gate can close, so those points
        # stop constraining the hashed tables.
        self.gate = None
        if gate:
            n = sum(t.shape[1] for t, d in zip(self.tables, self.dense) if d)
            self.gate = nn.Linear(n, 1)
            nn.init.zeros_(self.gate.weight)
            nn.init.constant_(self.gate.bias, 3.0)

    @torch.no_grad()
    def touched(self, coords, level=-1, chunk=2**20):
        """Bool mask over the entries of dense level `level`: is it a cell corner of any point in coords?"""
        r = self.res[level]
        m = torch.zeros(self.size[level], dtype=torch.bool, device=coords.device)
        for c in coords.split(chunk):
            x, y = (c[:, 0] + 180) / 360 * (2 * r), self.v(c) * r
            xi, yi = x.floor().long(), y.floor().long().clamp(0, r - 1)
            for dx in (0, 1):
                for dy in (0, 1):
                    m[(yi + dy) * (2 * r) + (xi + dx) % (2 * r)] = True
        return m

    def v(self, coords):
        if self.equal_area:
            return (torch.sin(coords[:, 1] * (math.pi / 180)) + 1) / 2
        return (coords[:, 1] + 90) / 180

    def forward(self, coords):
        u = (coords[:, 0] + 180) / 360
        v = self.v(coords)
        out = []
        for r, size, dense, table in zip(self.res, self.size, self.dense, self.tables):
            x, y = u * (2 * r), v * r
            x0, y0 = x.floor(), y.floor()
            fx, fy = (x - x0)[:, None], (y - y0)[:, None]
            xi, yi = x0.long(), y0.long().clamp(0, r - 1)
            # One Gather per level (separate indexing makes the exporter copy the table 4 times).
            cx = (torch.stack((xi, xi + 1, xi, xi + 1), dim=1)) % (2 * r)
            cy = torch.stack((yi, yi, yi + 1, yi + 1), dim=1)
            idx = cy * (2 * r) + cx if dense else (cx * PRIMES[0] + cy * PRIMES[1]) % size
            w = torch.cat(((1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy), dim=1)
            f = torch.nn.functional.embedding(idx, table)  # [N, 4, F]
            out.append((w[:, :, None] * f).sum(1))
        if self.gate is not None:
            g = torch.sigmoid(self.gate(torch.cat([o for o, d in zip(out, self.dense) if d], dim=1)))
            out = [o if d else o * g for o, d in zip(out, self.dense)]
        return torch.cat(out, dim=1)


def mlp(d_in, width, depth, d_out=11):
    layers, d = [], d_in
    for _ in range(depth):
        layers += [nn.Linear(d, width), nn.ReLU()]
        d = width
    layers.append(nn.Linear(d, d_out))
    return nn.Sequential(*layers)


class Net(nn.Module):
    """logits = head(all features); with prior_levels (ideas O17): prior(first levels' features) + [gate *] head(all)."""

    def __init__(self, encoder, width, depth, prior_levels=0, prior_gate=False):
        super().__init__()
        self.encoder = encoder
        self.head = mlp(encoder.out_dim, width, depth)
        self.prior = self.pgate = None
        if prior_levels:
            self.n_prior = sum(t.shape[1] for t in list(encoder.tables)[:prior_levels])
            self.prior = mlp(self.n_prior, width, 1)
            if prior_gate:
                self.pgate = nn.Linear(self.n_prior, 1)
                nn.init.zeros_(self.pgate.weight)
                nn.init.constant_(self.pgate.bias, 3.0)

    def forward(self, coords, aux=False):
        f = self.encoder(coords)
        out = self.head(f)
        if self.prior is None:
            return (out, None) if aux else out
        fc = f[:, : self.n_prior]
        c = self.prior(fc)
        if self.pgate is not None:
            out = out * torch.sigmoid(self.pgate(fc))
        return (c + out, c) if aux else c + out


def build(args):
    if args.encoder == "fourier":
        enc = Fourier(args.fourier_n, tuple(args.fourier_scales), args.seed)
    elif args.encoder == "hashgrid":
        enc = HashGrid(args.levels, args.feats, args.log2t, args.base, args.finest,
                       getattr(args, "dense_res", 0), getattr(args, "dense_feats", 4), getattr(args, "gate", False),
                       getattr(args, "table_size", 0), getattr(args, "equal_area", False),
                       getattr(args, "table_sizes", "") or "")
    else:
        raise ValueError(args.encoder)
    return Net(enc, args.width, args.depth, getattr(args, "prior_levels", 0), getattr(args, "prior_gate", False))
