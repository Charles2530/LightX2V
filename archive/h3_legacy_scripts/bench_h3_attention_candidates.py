"""Compare kernels on real H3 QKV; kernel error is not video quality."""

import argparse
import json
import statistics
import time
import traceback
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--family", choices=("all", "sage", "svg"), default="all")
    parser.add_argument("--svg-top-p", type=float, nargs="+", default=[0.8, 0.9])
    args = parser.parse_args()
    import torch
    import torch.nn.functional as F
    from h3_attention_candidates import SVGEAR, sage2_sparse, sage3_dense

    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "source": str(args.capture),
        "tests": [],
        "note": "Four real heads from H3 step 1/block 0. Repeated identical QKV, not full-model speed or semantic quality. SVG-EAR centroid reuse gives optimistic steady-state routing cost.",
    }

    def save():
        args.output.write_text(json.dumps(result, indent=2) + "\n")

    def metrics(output, reference):
        assert output.shape == reference.shape, (output.shape, reference.shape)
        x, y = output.float().flatten(), reference.float().flatten()
        return {
            "relative_l2": (torch.linalg.vector_norm(x - y) / torch.linalg.vector_norm(y)).item(),
            "cosine": F.cosine_similarity(x, y, dim=0).item(),
            "max_abs": (x - y).abs().max().item(),
            "finite": bool(torch.isfinite(x).all()),
        }

    # Explicit all-block test catches integration errors before an approximation test.
    torch.manual_seed(1234)
    small = [torch.randn((1, 2, 512, 128), device="cuda", dtype=torch.bfloat16) for _ in range(3)]
    reference = F.scaled_dot_product_attention(*small)
    for name, fn in [("sage3_dense_smoke", sage3_dense), ("svg_ear_all_blocks_smoke", lambda q, k, v: SVGEAR(8, 16, 3)(q, k, v, force_dense=True))]:
        row = {"name": name}
        if (args.family == "sage" and name.startswith("svg")) or (args.family == "svg" and name.startswith("sage")):
            row["status"] = "not_selected"
            result["tests"].append(row)
            continue
        try:
            output = fn(*small)
            torch.cuda.synchronize()
            row.update(metrics(output, reference))
            assert row["finite"]
            if name.startswith("svg_ear"):
                assert row["relative_l2"] < 0.02, row
            row["status"] = "pass"
        except Exception as exc:
            row.update(status="failed", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
        result["tests"].append(row)
        save()
        print(json.dumps({k: v for k, v in row.items() if k != "traceback"}), flush=True)
    del small, reference
    torch.cuda.empty_cache()

    tensors = torch.load(args.capture, map_location="cpu", weights_only=True)
    q, k, v = [tensors[key].cuda() for key in ("q", "k", "v")]
    result["shape"] = list(q.shape)
    dense_started = time.perf_counter()
    reference = F.scaled_dot_product_attention(q, k, v)
    torch.cuda.synchronize()
    result["dense_reference_initial_s"] = time.perf_counter() - dense_started
    candidates = [
        ("sage2_sparse85", lambda q, k, v: sage2_sparse(q, k, v, 0.85)),
        ("sage2_sparse90", lambda q, k, v: sage2_sparse(q, k, v, 0.90)),
        ("sage2_sparse95", lambda q, k, v: sage2_sparse(q, k, v, 0.95)),
    ]
    if args.family == "svg":
        candidates = []
    if result["tests"][0]["status"] == "pass":
        candidates.append(("sage3_dense", sage3_dense))
    if result["tests"][1]["status"] == "pass":
        candidates.extend((f"svg_ear_top_p_{p}", SVGEAR(top_p=p)) for p in args.svg_top_p)
    for name, fn in candidates:
        row = {"name": name, "repeats": 3}
        try:
            torch.manual_seed(20261021)
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            output = fn(q, k, v)
            torch.cuda.synchronize()
            row["initial_call_s"] = time.perf_counter() - t0
            times = []
            for _ in range(3):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                output = fn(q, k, v)
                torch.cuda.synchronize()
                times.append(time.perf_counter() - t0)
            row.update(metrics(output, reference))
            assert row["finite"], "Non-finite attention output"
            row.update(times_s=times, median_s=statistics.median(times), mean_s=statistics.mean(times), peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30, status="complete")
            if isinstance(fn, SVGEAR):
                row["actual_attention_density"] = fn.last_density.cpu().tolist()
                row["settings"] = {"q_clusters": fn.q_clusters, "k_clusters": fn.k_clusters, "init_iters": fn.init_iters, "step_iters": fn.step_iters, "top_p": fn.top_p}
        except Exception as exc:
            row.update(status="failed", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
        result["tests"].append(row)
        save()
        print(json.dumps({k: v for k, v in row.items() if k != "traceback"}), flush=True)
        torch.cuda.empty_cache()
    result["status"] = "complete"
    save()


if __name__ == "__main__":
    main()
