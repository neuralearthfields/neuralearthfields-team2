"""Pretrained location encoders, re-implemented here and loaded from the authors' released weights (frozen in B2).

GeoCLIP (Vivanco Cepeda et al., NeurIPS 2023; github.com/VicenteVivan/geo-clip, geoclip/model/location_encoder.py):
  (lat, lon) degrees -> Equal Earth projection (x, y) * SF / 180 -> for each of 3 capsules (sigma 1, 16, 256):
  Gaussian random Fourier features [cos(2 pi v B^T), sin(2 pi v B^T)] (B: 256 x 2, fixed) -> Linear 512->1024, ReLU,
  Linear 1024->1024, ReLU, Linear 1024->1024, ReLU -> head Linear 1024->512; the 3 capsule outputs are summed -> 512-d.
  Weights: location_encoder_weights.pth (state-dict keys LocEnc{i}.capsule.{0,1,3,5}.*, LocEnc{i}.head.0.*).

SatCLIP (Klemmer et al., 2023; github.com/microsoft/satclip, satclip/location_encoder.py + positional_encoding/):
  (lon, lat) degrees -> real spherical harmonics up to degree L-1 (L^2 features; phi = lon + 180, theta = lat + 90 in
  radians) -> SIREN: sin(30 (W x + b)) [L^2 -> 512], sin(W x + b) [512 -> 512], Linear 512 -> 256.
  Released checkpoints use SatCLIP's "analytic" harmonics (sympy-generated): the same functions as the textbook real
  harmonics without the Condon-Shortley phase, and the m = 0 terms multiplied by pi. Here they are computed with the
  stable recurrence for normalized associated Legendre functions. Checked against SatCLIP's generated file: identical to
  2e-13 for L = 10; for L = 40 the generated formulas themselves lose precision from degree ~28 on (7 % at degree 39),
  while this recurrence is stable (float32 vs float64: 2e-5).
  Weights: satclip-vit16-l{10,40}.ckpt (Lightning checkpoint; keys model.location.nnet.*).

All encoders take our input order, coords = (lon, lat) in degrees, and are plain PyTorch (ONNX-exportable).
"""

import math
from pathlib import Path

import torch
from torch import nn

DEG = math.pi / 180  # plain multiply instead of deg2rad: exports cleanly

# ---------------------------------------------------------------- GeoCLIP

A1, A2, A3, A4, SF = 1.340264, -0.081106, 0.000893, 0.003796, 66.50336


def equal_earth(lat, lon):
    lat, lon = lat * DEG, lon * DEG
    theta = torch.asin(math.sqrt(3.0) / 2 * torch.sin(lat))
    t2 = theta * theta
    t6 = t2 * t2 * t2
    t8 = t6 * t2
    x = 2 * math.sqrt(3.0) * lon * torch.cos(theta) / (3 * (9 * A4 * t8 + 7 * A3 * t6 + 3 * A2 * t2 + A1))
    y = theta * (A4 * t8 + A3 * t6 + A2 * t2 + A1)
    return torch.stack((x, y), 1) * SF / 180


class GaussianEncoding(nn.Module):
    def __init__(self, n=256, d=2):
        super().__init__()
        self.register_buffer("b", torch.zeros(n, d))

    def forward(self, v):
        vp = 2 * math.pi * v @ self.b.T
        return torch.cat((torch.cos(vp), torch.sin(vp)), 1)


class GeoCLIPCapsule(nn.Module):
    def __init__(self):
        super().__init__()
        self.capsule = nn.Sequential(
            GaussianEncoding(), nn.Linear(512, 1024), nn.ReLU(), nn.Linear(1024, 1024), nn.ReLU(),
            nn.Linear(1024, 1024), nn.ReLU(),
        )
        self.head = nn.Sequential(nn.Linear(1024, 512))

    def forward(self, v):
        return self.head(self.capsule(v))


class GeoCLIP(nn.Module):
    out_dim = 512

    def __init__(self, n_capsules=3):
        super().__init__()
        self.n = n_capsules
        for i in range(n_capsules):
            self.add_module(f"LocEnc{i}", GeoCLIPCapsule())

    def forward(self, coords):
        v = equal_earth(coords[:, 1], coords[:, 0])  # GeoCLIP takes (lat, lon)
        out = self._modules["LocEnc0"](v)
        for i in range(1, self.n):
            out = out + self._modules[f"LocEnc{i}"](v)
        return out


# ---------------------------------------------------------------- SatCLIP


class SphericalHarmonics(nn.Module):
    """SatCLIP's 'analytic' real spherical harmonics, degrees 0 .. L-1, order (l, m = -l .. l) -> L^2 features."""

    def __init__(self, L):
        super().__init__()
        self.L = L
        self.out_dim = L * L

    def forward(self, coords):
        L = self.L
        phi = (coords[:, 0] + 180) * DEG
        theta = (coords[:, 1] + 90) * DEG
        x, s = torch.cos(theta), torch.sin(theta)
        Q = {(0, 0): torch.full_like(x, math.sqrt(1 / (4 * math.pi)))}
        for m in range(1, L):
            Q[(m, m)] = math.sqrt((2 * m + 1) / (2 * m)) * s * Q[(m - 1, m - 1)]
        for m in range(0, L - 1):
            Q[(m + 1, m)] = math.sqrt(2 * m + 3) * x * Q[(m, m)]
        for m in range(0, L):
            for l in range(m + 2, L):
                a = math.sqrt((4 * l * l - 1) / (l * l - m * m))
                b = math.sqrt(((l - 1) ** 2 - m * m) / (4 * (l - 1) ** 2 - 1))
                Q[(l, m)] = a * (x * Q[(l - 1, m)] - b * Q[(l - 2, m)])
        cos_m = {m: torch.cos(m * phi) for m in range(1, L)}
        sin_m = {m: torch.sin(m * phi) for m in range(1, L)}
        out = []
        for l in range(L):
            for m in range(-l, l + 1):
                if m == 0:
                    out.append(math.pi * Q[(l, 0)])
                elif m > 0:
                    out.append(math.sqrt(2) * Q[(l, m)] * cos_m[m])
                else:
                    out.append(math.sqrt(2) * Q[(l, -m)] * sin_m[-m])
        return torch.stack(out, 1)


class SirenLayer(nn.Module):
    def __init__(self, d_in, d_out, w0, sine=True):
        super().__init__()
        self.w0, self.sine = w0, sine
        self.weight = nn.Parameter(torch.zeros(d_out, d_in))
        self.bias = nn.Parameter(torch.zeros(d_out))

    def forward(self, x):
        y = torch.nn.functional.linear(x, self.weight, self.bias)
        return torch.sin(self.w0 * y) if self.sine else y


class SirenNet(nn.Module):
    def __init__(self, d_in, hidden=512, n_layers=2, d_out=256, w0=1.0, w0_initial=30.0):
        super().__init__()
        self.layers = nn.ModuleList(
            SirenLayer(d_in if i == 0 else hidden, hidden, w0_initial if i == 0 else w0) for i in range(n_layers)
        )
        self.last_layer = SirenLayer(hidden, d_out, w0, sine=False)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.last_layer(x)


class SatCLIP(nn.Module):
    def __init__(self, L=10, hidden=512, n_layers=2, embed_dim=256):
        super().__init__()
        self.posenc = SphericalHarmonics(L)
        self.nnet = SirenNet(L * L, hidden, n_layers, embed_dim)
        self.out_dim = embed_dim

    def forward(self, coords):
        return self.nnet(self.posenc(coords))


# ---------------------------------------------------------------- loading

FILES = {
    "geoclip": "geoclip_location_encoder_weights.pth",
    "satclip-l10": "satclip-vit16-l10.ckpt",
    "satclip-l40": "satclip-vit16-l40.ckpt",
}


def load_frozen(name, weights_dir):
    """Build the encoder, load the released weights (strict: every key and shape must match), freeze it."""
    path = Path(weights_dir) / FILES[name]
    if name == "geoclip":
        enc = GeoCLIP()
        sd = torch.load(path, map_location="cpu", weights_only=True)
    else:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        hp = ck["hyper_parameters"]
        assert hp["le_type"] == "sphericalharmonics" and hp["pe_type"] == "siren", hp
        enc = SatCLIP(hp["legendre_polys"], hp["capacity"], hp["num_hidden_layers"], hp["embed_dim"])
        pre = "model.location."
        sd = {k[len(pre):]: v for k, v in ck["state_dict"].items() if k.startswith(pre)}
    enc.load_state_dict(sd, strict=True)
    for p in enc.parameters():
        p.requires_grad_(False)
    return enc.eval()
