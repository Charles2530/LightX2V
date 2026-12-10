"""Validate exact selected-block indices and output; benchmark H3 QKV routing."""

import json
import statistics
import time
from pathlib import Path

import torch
from h3_frontier_routing import direct_lut

from lightx2v.common.ops.attn.utils.sla_util import get_block_map
from lightx2v.common.ops.attn.utils.sparge_util import block_map_incremental_lut_triton, sage2_block_sparse_attn

OUT = Path("/mnt/afs_1/charles/experiments/minimax_h3/frontier_20261022")


def old(q, k, r):
    mask, _, _ = get_block_map(q, k, r, 128, 64)
    return block_map_incremental_lut_triton(mask)


def timed(fn):
    for _ in range(2):
        fn()
    times = []
    for _ in range(7):
        torch.cuda.synchronize()
        t = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t) * 1000)
    return {"median_ms": statistics.median(times), "times_ms": times}


def main():
    torch.manual_seed(42)
    rows = []
    cap = torch.load("/mnt/afs_1/charles/experiments/minimax_h3/consistent_20261022/research/attention_capture/h3_step1_block0_heads.pt", map_location="cpu", weights_only=True)
    for length in [257, 1025, 113270]:
        q, k, v = [cap[t][:, :, :length].contiguous().cuda() for t in ["q", "k", "v"]]
        for ratio in [1 - 0.95, 1 - 0.90, 0.25, 1.0]:
            a, c = old(q, k, ratio)
            b, d, _ = direct_lut(q, k, ratio)
            assert torch.equal(a, b) and torch.equal(c, d), "routing indices mismatch"
            x = sage2_block_sparse_attn(q, k, v, a, c, 128, 64, "sm120")
            y = sage2_block_sparse_attn(q, k, v, b, d, 128, 64, "sm120")
            assert torch.equal(x, y), "attention outputs differ"
            row = {"length": length, "heads": q.shape[1], "keep_ratio": ratio, "lut_bitwise_equal": True, "output_bitwise_equal": True}
            if length > 100000 and ratio in (1 - 0.95, 1 - 0.90):
                row["original_router"] = timed(lambda: old(q, k, ratio))
                row["direct_router"] = timed(lambda: direct_lut(q, k, ratio))

                def fn(route):
                    a, c = route(q, k, ratio)[:2]
                    return sage2_block_sparse_attn(q, k, v, a, c, 128, 64, "sm120")

                row["original_attention"] = timed(lambda: fn(old))
                row["direct_attention"] = timed(lambda: fn(direct_lut))
            rows.append(row)
            print(json.dumps(row), flush=True)
            (OUT / "router_microbench.json").write_text(json.dumps({"status": "running", "tests": rows}, indent=2))
        del q, k, v, a, b, c, d, x, y
        torch.cuda.empty_cache()
    (OUT / "router_microbench.json").write_text(json.dumps({"status": "complete", "tests": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
