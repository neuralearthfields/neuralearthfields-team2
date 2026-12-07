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

    def __init__(self, levels=16, feats=2, log2t=19, base=8, finest=4096):
        super().__init__()
        t = 2**log2t
        growth = math.exp((math.log(finest) - math.log(base)) / max(levels - 1, 1))
        self.res = [int(round(base * growth**i)) for i in range(levels)]
        self.size = [min(t, 2 * r * (r + 1)) for r in self.res]
        self.dense = [2 * r * (r + 1) <= t for r in self.res]
        self.tables = nn.ParameterList(
            nn.Parameter(torch.empty(s, feats).uniform_(-1e-4, 1e-4)) for s in self.size
        )
        self.out_dim = levels * feats

    def forward(self, coords):
        u = (coords[:, 0] + 180) / 360
        v = (coords[:, 1] + 90) / 180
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
        return torch.cat(out, dim=1)


def mlp(d_in, width, depth, d_out=11):
    layers, d = [], d_in
    for _ in range(depth):
        layers += [nn.Linear(d, width), nn.ReLU()]
        d = width
    layers.append(nn.Linear(d, d_out))
    return nn.Sequential(*layers)


class Net(nn.Module):
    def __init__(self, encoder, width, depth):
        super().__init__()
        self.encoder = encoder
        self.head = mlp(encoder.out_dim, width, depth)

    def forward(self, coords):
        return self.head(self.encoder(coords))


def build(args):
    if args.encoder == "fourier":
        enc = Fourier(args.fourier_n, tuple(args.fourier_scales), args.seed)
    elif args.encoder == "hashgrid":
        enc = HashGrid(args.levels, args.feats, args.log2t, args.base, args.finest)
    else:
        raise ValueError(args.encoder)
    return Net(enc, args.width, args.depth)
