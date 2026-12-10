"""Identical 144-dimensional capacity; only causal drafts/visible conditions enter."""

import torch
import torch.nn.functional as F

G = torch.Generator().manual_seed(1202026)
PROJ = {
    "shared": torch.randn(289, 96, generator=G) / 289**0.5,
    "self": torch.randn(96, 48, generator=G) / 96**0.5,
    "context": torch.randn(289, 48, generator=G) / 289**0.5,
}


def raw_features(history, k, shape, condition, sigma, shuffle=False):
    d = history[k - 1].float()
    change = d - history[k - 2].float()
    old = history[k - 2].float() - history[k - 3].float() if k > 2 else torch.zeros_like(d)
    own = torch.cat((d, change, old, d.new_full((len(d), 1), float(sigma))), 1)
    grid = d.reshape(*shape, 96).permute(0, 3, 1, 2)
    pool = F.avg_pool2d(F.pad(grid, (1, 1, 1, 1), mode="reflect"), 3, stride=1) * 9
    ring = ((pool - grid) / 8).permute(0, 2, 3, 1).reshape(-1, 96)
    dg = change.reshape(*shape, 96).permute(0, 3, 1, 2)
    ringchange = ((F.avg_pool2d(F.pad(dg, (1, 1, 1, 1), mode="reflect"), 3, stride=1) * 9 - dg) / 8).permute(0, 2, 3, 1).reshape(-1, 96)
    ref = torch.zeros_like(d)
    if len(condition):
        anchors = condition.reshape(-1, shape[1] * shape[2], 96).float()
        select = torch.zeros(shape[0], device=d.device, dtype=torch.long)
        if len(anchors) > 1:
            select[torch.arange(shape[0], device=d.device) >= (shape[0] - 1) / 2] = len(anchors) - 1
        ref = anchors[select].reshape(-1, 96) - d
    if shuffle:
        # Fixed wrong correspondence, same permutation in train and test, no oracle mask.
        ring = ring.reshape(shape[0], -1, 96).roll(379, 1).reshape(-1, 96)
        ringchange = ringchange.reshape(shape[0], -1, 96).roll(379, 1).reshape(-1, 96)
        ref = ref.reshape(shape[0], -1, 96).roll(379, 1).reshape(-1, 96)
    context = torch.cat((ring - d, ringchange, ref, d.new_full((len(d), 1), float(bool(len(condition))))), 1)
    return own, context


def features(history, k, shape, condition, sigma, method, projections=None):
    own, ctx = raw_features(history, k, shape, condition, sigma, method == "C_shuffle")
    p = {key: v.to(own.device) for key, v in (projections or PROJ).items()}
    shared = own @ p["shared"]
    extra = shared @ p["self"] if method == "B" else ctx @ p["context"]
    return torch.cat((shared, extra), 1)


def predict(x, model):
    return ((x - model["mean"]) / model["std"]) @ model["weight"] + model["bias"]


def risk_features(d, previous, delta):
    scale = d.norm(dim=1).median().clamp_min(1e-6)
    a = (d - previous).norm(dim=1) / scale
    b = delta.norm(dim=1) / scale
    cos = ((d - previous) * delta).sum(1) / (scale * scale)
    return torch.stack((a, b, a * a, b * b, a * b, cos, torch.ones_like(a)), 1)


def fit(x, y, alpha=1.0):
    x = x.double()
    y = y.double()
    mean = x.mean(0)
    std = x.std(0).clamp_min(1e-5)
    xn = (x - mean) / std
    bias = y.mean(0)
    gram = xn.T @ xn
    penalty = alpha * len(x) * torch.eye(x.shape[1], dtype=x.dtype)
    weight = torch.linalg.solve(gram + penalty, xn.T @ (y - bias))
    eig = torch.linalg.eigvalsh(gram)
    return {"mean": mean.float(), "std": std.float(), "weight": weight.float(), "bias": bias.float(), "effective_df": float((eig / (eig + alpha * len(x))).sum())}
