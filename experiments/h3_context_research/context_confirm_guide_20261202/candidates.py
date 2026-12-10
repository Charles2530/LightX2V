"""Decision-visible correspondence and capacity-matched linear residual candidates."""

import torch
import torch.nn.functional as F

G = torch.Generator().manual_seed(122026)
P_OWN = torch.randn(290, 64, generator=G) / 290**0.5
P_SELF = torch.randn(64, 32, generator=G) / 64**0.5
P_CTX = torch.randn(192, 32, generator=G) / 192**0.5


def ring(x, shape):
    grid = x.reshape(*shape, 96).permute(0, 3, 1, 2)
    pool = F.avg_pool2d(F.pad(grid, (1, 1, 1, 1), mode="reflect"), 3, stride=1) * 9
    return ((pool - grid) / 8).permute(0, 2, 3, 1).reshape(-1, 96)


def correspondence(d, condition, shape, shift=False):
    t, h, w = shape
    n = len(d)
    device = d.device
    if not len(condition):
        z = torch.zeros_like(d)
        return {
            "reference": z,
            "same_reference": z,
            "margin": d.new_zeros(n),
            "structure": d.new_ones(n) * 1e3,
            "cycle": d.new_ones(n) * 1e3,
            "displacement": d.new_ones(n) * 1e3,
            "support": d.new_zeros(n),
            "reliability": d.new_zeros(n),
            "similarity": d.new_ones(n) * 1e3,
        }
    anchors = condition.reshape(-1, h, w, 96).float()
    which = torch.zeros(t, device=device, dtype=torch.long)
    if len(anchors) > 1:
        which[torch.arange(t, device=device) >= (t - 1) / 2] = len(anchors) - 1
    ref = anchors[which]
    same = ref.reshape(n, 96)
    if shift:
        ref = ref.reshape(t, h * w, 96).roll(379, 1).reshape(t, h, w, 96)
    target = d.reshape(t, h, w, 96)
    # Lowpass2x2 packing subcoordinates ->24ch, plus3x3 lowfrequency layout.
    td = target.reshape(t, h, w, 24, 4).mean(-1).permute(0, 3, 1, 2)
    rd = ref.reshape(t, h, w, 24, 4).mean(-1).permute(0, 3, 1, 2)
    td = F.avg_pool2d(F.pad(td, (1, 1, 1, 1), mode="reflect"), 3, stride=1)
    rd = F.avg_pool2d(F.pad(rd, (1, 1, 1, 1), mode="reflect"), 3, stride=1)
    td = td.permute(0, 2, 3, 1)
    rd = rd.permute(0, 2, 3, 1)
    yy, xx = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
    coords = []
    dist = []
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            y = (yy + dy).clamp(0, h - 1)
            x = (xx + dx).clamp(0, w - 1)
            coords.append((y * w + x).reshape(-1))
            dist.append((td - rd[:, y, x]).square().mean(-1))
    distances = torch.stack(dist, -1)
    best, second = distances.topk(2, dim=-1, largest=False).values.unbind(-1)
    ix = distances.argmin(-1)
    ids = torch.stack(coords).T[None].expand(t, -1, -1).gather(2, ix.reshape(t, -1, 1)).squeeze(-1)
    aligned = ref.reshape(t, h * w, 96).gather(1, ids[..., None].expand(-1, -1, 96)).reshape(n, 96)
    # Reverse matching uses the same local offset domain and visible lowpass drafts.
    reverse = []
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            y = (yy + dy).clamp(0, h - 1)
            x = (xx + dx).clamp(0, w - 1)
            reverse.append((rd - td[:, y, x]).square().mean(-1))
    reverse = torch.stack(reverse, -1).argmin(-1)
    reverseids = torch.stack(coords).T[None].expand(t, -1, -1).gather(2, reverse.reshape(t, -1, 1)).squeeze(-1)
    back = reverseids.gather(1, ids)
    position = torch.arange(h * w, device=device)[None].expand(t, -1)
    cycle = ((back // w - position // w).square() + (back % w - position % w).square()).float().sqrt().reshape(-1)
    displacement = ((ids // w - position // w).square() + (ids % w - position % w).square()).float().sqrt().reshape(-1)
    scale = d.norm(dim=1).median().square().clamp_min(1e-6) / 96
    margin = ((second - best) / (second + 1e-6)).reshape(-1)
    structure = (ring(d, shape) - ring(aligned, shape)).square().mean(1) / scale
    support = ((ids // w > 0) & (ids // w < h - 1) & (ids % w > 0) & (ids % w < w - 1)).float().reshape(-1)
    reliability = margin.clamp(0, 1) * torch.exp(-cycle / 2) * torch.exp(-structure.clamp_max(20) / 2) * torch.exp(-displacement / 4) * (0.5 + 0.5 * support)
    similarity = (d - aligned).square().mean(1) / scale
    return {
        "reference": aligned,
        "same_reference": same,
        "margin": margin,
        "structure": structure,
        "cycle": cycle,
        "displacement": displacement,
        "support": support,
        "reliability": reliability,
        "similarity": similarity,
    }


def raw_features(history, k, condition, shape, method, match=None):
    d = history[k - 1].float()
    prev = d - history[k - 2] if k > 1 else torch.zeros_like(d)
    older = history[k - 2] - history[k - 3] if k > 2 else torch.zeros_like(d)
    own = torch.cat([d, prev, older, d.new_full((len(d), 1), [1.0, 0.947368443, 0.857142866][k - 1]), d.new_full((len(d), 1), float(k))], 1)
    shared = own @ P_OWN.to(d.device)
    if method in ["self", "A3", "C1"]:
        extra = shared @ P_SELF.to(d.device)
    else:
        if match is None:
            match = correspondence(d, condition, shape, method == "A5")
        ref = match["reference"] - d if len(condition) else torch.zeros_like(d)
        ctx = torch.cat([ring(d, shape) - d, ref], 1)
        extra = ctx @ P_CTX.to(d.device)
    return torch.cat([shared, extra], 1)


def fit(x, y, alpha=0.1):
    x = x.double()
    y = y.double()
    mean = x.mean(0)
    std = x.std(0).clamp_min(1e-5)
    xx = (x - mean) / std
    bias = y.mean(0)
    penalty = alpha * len(x) * torch.eye(x.shape[1], dtype=x.dtype, device=x.device)
    w = torch.linalg.solve(xx.T @ xx + penalty, xx.T @ (y - bias))
    return {"mean": mean.float(), "std": std.float(), "weight": w.float(), "bias": bias.float(), "alpha": alpha, "samples": len(x), "parameters": w.numel() + bias.numel()}


def predict(x, model):
    return ((x - model["mean"]) / model["std"]) @ model["weight"] + model["bias"]


def candidates(history, k, condition, shape, models=None):
    d = history[k - 1].float()
    corr = correspondence(d, condition, shape)
    scale = d.square().sum(1).sqrt().median().square().clamp_min(1e-6) / 96
    out = {
        "A0": d,
        "A1": d,
        "A2_same025": d + 0.25 * (corr["same_reference"] - d),
        "A2_local010": d + 0.1 * (corr["reference"] - d),
        "A2_local025": d + 0.25 * (corr["reference"] - d),
        "A2_local050": d + 0.5 * (corr["reference"] - d),
        "A2_local100": corr["reference"],
        "A2_adaptive": d + 0.5 * corr["reliability"][:, None] * (corr["reference"] - d),
    }
    if not len(condition):
        out = {key: d for key in out}
    if models:
        for name in ["A3", "A4", "A5"]:
            model = models[name]
            match = correspondence(d, condition, shape, True) if name == "A5" else corr
            out[name] = d + predict(raw_features(history, k, condition, shape, name, match), model)
    return out, corr, scale


def verifier_features(d, prev, candidate, match, scale):
    change = torch.zeros_like(d) if prev is None else d - prev
    a = change.square().mean(1) / scale
    b = (candidate - d).square().mean(1) / scale
    return torch.stack(
        [a, b, a.sqrt(), b.sqrt(), match["similarity"], match["margin"], match["structure"], match["cycle"], match["displacement"], match["support"], match["reliability"], torch.ones_like(a)], 1
    )
