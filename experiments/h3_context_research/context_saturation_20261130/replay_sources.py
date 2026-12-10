"""Exact dense FP32 multihead contribution norms using per-key head Gram matrices."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

WORK = Path(__file__).resolve().parent
NAMES = ["self", "neighbors", "same_frame_other", "other_frames", "reference", "audio", "text"]


def layer(path, query_chunk):
    started = time.perf_counter()
    d = torch.load(path, map_location="cpu", weights_only=True)
    q = d["q"].float().to("cuda")
    K, H, D = d["k"].shape
    Q = len(q)
    wo = (d["out_weight"].float() * d["out_scale"].float().reshape(1, -1)).to("cuda")
    assert wo.shape[0] == H * D, wo.shape
    wo = wo.reshape(H, D, -1)
    gram = torch.empty((K, H, H), device="cuda", dtype=torch.float32)
    for j in range(0, K, 128):
        v = d["v"][j : j + 128].float().to("cuda")
        f = torch.einsum("khd,hdo->kho", v, wo)
        gram[j : j + len(v)] = torch.bmm(f, f.transpose(1, 2))
    del v, f
    keys = d["k"].float().to("cuda").permute(1, 2, 0).contiguous()
    base = torch.full((K,), 6, dtype=torch.long, device="cuda")
    base[d["audio_indices"].to("cuda")] = 5
    ti = d["text_indices"]
    base[ti[d["token_tags"][ti] == 0].to("cuda")] = 4
    vi = d["video_indices"]
    cv = d["num_condition_video_rows"]
    base[vi[:cv].to("cuda")] = 4
    target = vi[cv:].to("cuda")
    base[target] = 3
    g = d["geometry"]
    height, width = g["latent_height"] // 2, g["latent_width"] // 2
    plane = height * width
    loc = torch.arange(len(target), device="cuda")
    kt = loc // plane
    ky = (loc % plane) // width
    kx = loc % width
    ids = torch.from_numpy(np.load(path.parent / "queries.npz")["ids"]).to("cuda")
    result = torch.empty((Q, 7), device="cpu")
    check = {}
    max_softmax_error = 0.0
    for a in range(0, Q, query_chunk):
        query = q[a : a + query_chunk].permute(1, 0, 2)
        alpha = torch.matmul(query, keys).mul_(D**-0.5).softmax(dim=-1)
        max_softmax_error = max(max_softmax_error, float((alpha.sum(-1) - 1).abs().max()))
        aa = alpha.permute(2, 1, 0).contiguous()  # [key,query,head]
        prod = torch.bmm(aa, gram)
        scores = (prod * aa).sum(-1).clamp_min_(0).sqrt_().transpose(0, 1)  # [query,key]
        if a == 0:
            samples = torch.arange(min(7, K), device="cuda")
            fv = torch.einsum("khd,hdo->kho", d["v"][: len(samples)].float().to("cuda"), wo)
            literal = torch.einsum("qkh,kho->qko", aa[: len(samples), : min(3, len(query[0]))].permute(1, 0, 2), fv).norm(dim=-1)
            algebra = scores[: literal.shape[0], : literal.shape[1]]
            error = float((literal - algebra).abs().max())
            relative = float(((literal - algebra).abs() / literal.clamp_min(1e-12)).max())
            assert relative < 2e-4, (error, relative)
            check = dict(gram_vs_literal_max_absolute=error, gram_vs_literal_max_relative=relative)
        cats = base[None].expand(len(query[0]), -1).clone()
        qi = ids[a : a + len(query[0])]
        qt = qi // plane
        qy = (qi % plane) // width
        qx = qi % width
        sub = torch.full((len(qi), len(target)), 3, device="cuda", dtype=torch.long)
        same = qt[:, None] == kt[None]
        near = same & ((qy[:, None] - ky[None]).abs() <= 1) & ((qx[:, None] - kx[None]).abs() <= 1)
        sub[same] = 2
        sub[near] = 1
        sub[qi[:, None] == loc[None]] = 0
        cats[:, target] = sub
        sums = torch.zeros((len(qi), 7), device="cuda")
        sums.scatter_add_(1, cats, scores)
        fractions = sums / sums.sum(-1, keepdim=True)
        assert torch.isfinite(fractions).all()
        result[a : a + len(qi)] = fractions.cpu()
        del query, alpha, aa, prod, scores, cats, sub, same, near, sums, fractions
        if a % 512 == 0:
            print("SOURCE_REPLAY", str(path), a, Q, flush=True)
    check.update(
        softmax_max_sum_error=max_softmax_error,
        query_count=Q,
        key_count=K,
        heads=H,
        seconds=time.perf_counter() - started,
        source_partition_max_sum_error=float((result.sum(-1) - 1).abs().max()),
        tf32=False,
    )
    np.save(path.with_name(path.stem + "_fractions.npy"), result.numpy())
    path.with_name(path.stem + "_verification.json").write_text(json.dumps(check, indent=2) + "\n")
    print("SOURCE_LAYER_COMPLETE", path, check, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ids", nargs="+", required=True)
    p.add_argument("--query-chunk", type=int, default=32)
    a = p.parse_args()
    torch.set_grad_enabled(False)
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    for id_ in a.ids:
        for path in sorted((WORK / id_ / "sources").glob("layer_*.pt")):
            if not path.with_name(path.stem + "_fractions.npy").exists():
                layer(path, a.query_chunk)
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
