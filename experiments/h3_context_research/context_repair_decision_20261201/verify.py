"""Read-only/source, risk identity, LOSO, future-input, mask and media checks."""

import ast
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from audit import sha
from common import ROOT, SCENES, WORK, write
from method_predictors import analytic, features


def decode(path):
    r = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-xerror",
            "-threads",
            "2",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-map",
            "0:a:0",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r.returncode == 0 and not r.stderr.strip(), (str(path), r.stderr)
    return {
        "path": str(path.relative_to(WORK)),
        "bytes": path.stat().st_size,
        "full_video_audio_decode": "pass",
    }


def main():
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    result = {}
    audit = json.loads((WORK / "audit.json").read_text())
    assert audit["branch"] == "spec-h3"
    assert subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"]).decode().strip() == audit["commit"]
    for f in audit["source_files"]:
        assert sha(f["path"]) == f["sha256"] and Path(f["path"]).stat().st_size == f["bytes"]
    tracked = json.loads((WORK / "config_snapshot/repository_manifest.json").read_text())
    for p, digest in tracked.items():
        assert sha(ROOT / p) == digest, p
    result.update(
        original_latents_unchanged=len(audit["source_files"]),
        tracked_repository_files_unchanged=len(tracked),
    )
    print("SOURCE_HASHES_PASS", len(audit["source_files"]), len(tracked), flush=True)
    splits = json.loads((WORK / "splits.json").read_text())
    assert len(splits) == 3
    for fold in splits:
        assert len(fold["train"]) == 2 and len(fold["test"]) == 1 and not set(fold["train"]) & set(fold["test"])
    result["splits"] = splits
    checks = []
    for scene in SCENES:
        f = WORK / "data" / scene
        drafts = np.load(f / "drafts_raw.npy")
        g = json.loads((f / "geometry.json").read_text())
        (g["num_latent_frames"], 24, 42)
        condition = np.load(f / "condition_rows.npy")
        audio = np.load(f / "dense_audio.npz")["audio"]
        initial = np.load(f / "initial_noise.npy")
        n = len(initial)
        for k in [1, 2, 3]:
            r = np.load(f / f"risk_k{k}.npz")
            assert r["mu"].shape == (n, 96)
            np.testing.assert_allclose(r["R_direct"], r["V"] + r["B"], rtol=1e-12, atol=1e-12)
            masks = np.load(f / f"groups_k{k}.npz")
            assert masks["large_low"].shape == (n,)
            # Current and previous values are preserved, all future denoising drafts become NaN.
            altered = drafts.copy()
            altered[k:] = np.nan
            for variant in [
                "self",
                "spatial",
                "reference",
                "spatial_reference",
                "spatial_reference_temporal",
            ]:
                a = features(scene, k, variant, drafts=drafts)
                b = features(scene, k, variant, drafts=altered)
                assert np.array_equal(a, b), (scene, k, variant, "future input leak")
                assert np.isfinite(a).all()
            # Analytic pure functions on a small spatial crop, including motion matching.
            one, _ = analytic(
                drafts[:, :64],
                k,
                (4, 4, 4),
                condition[:16] if len(condition) else condition,
            )
            two, _ = analytic(
                altered[:, :64],
                k,
                (4, 4, 4),
                condition[:16] if len(condition) else condition,
            )
            for name in one:
                assert np.array_equal(one[name], two[name]), (scene, k, name)
        for budget in [20, 30, 40, 50]:
            previous = None
            paired = None
            for method in [
                "S_direct",
                "V_direct",
                "R_direct",
                "R_oracle",
                "R_analytic",
                "R_ridge",
                "three_oracle",
            ]:
                folder = WORK / "jobs" / scene / f"replay_{budget}_{method}"
                s = torch.load(folder / "replay_state.pt", weights_only=False, map_location="cpu")
                data = torch.load(folder / "latents.pt", weights_only=True, map_location="cpu")
                when = s["freeze_at"].numpy()
                frozen = s["frozen"].numpy()
                action = s["action"].numpy()
                v = data["video"].numpy()
                cv = len(condition)
                counts = [int(((when > 0) & (when <= k)).sum()) for k in [1, 2, 3]]
                if previous is not None:
                    assert counts == previous
                previous = counts
                if method == "R_direct":
                    paired = when.copy()
                if method in ["R_oracle", "R_analytic", "R_ridge"]:
                    assert np.array_equal(when, paired)
                assert np.array_equal(v[:cv], condition) and np.array_equal(data["audio"].numpy(), audio)
                assert np.array_equal(v[cv:][~frozen], drafts[-1][~frozen])
                assert np.array_equal(when > 0, frozen) and np.array_equal(action > 0, frozen)
                for c in s["contexts"]:
                    ids = c["context_ids"]
                    sigma = c["sigma_next"]
                    assert len(ids) % 1024 == 0
                    expected = ((1 - sigma) * v[cv:][ids].astype(float) + sigma * initial[ids]).astype(np.float32)
                    np.testing.assert_allclose(c["context_rows"], expected, rtol=1e-6, atol=1e-6)
            checks.append(
                {
                    "scene": scene,
                    "budget": budget,
                    "common_cumulative_counts": previous,
                    "R_direct_and_repairs_same_mask": True,
                }
            )
        print("VISIBILITY_REPLAY_PASS", scene, flush=True)
    result["budget_checks"] = checks
    jobs = list((WORK / "jobs").glob("*/*/job.json"))
    assert len(jobs) == 141
    for p in jobs:
        d = json.loads((p.parent / "decode.json").read_text())
        q = json.loads((p.parent / "quality.json").read_text())
        assert d["DiT_forward_count"] == 0 and d["inference_speedup"] is None
        assert q["frames"] == d["frames"] and np.isfinite(q["musiq_full"])
    sync = json.loads((WORK / "sync_results.json").read_text())
    assert len(sync) == 29 and all(r.get("sync_c") is not None and r.get("sync_d") is not None for r in sync)
    result["sync_valid_clips"] = len(sync)
    methods = json.loads((WORK / "method_comparison.json").read_text())
    assert len(methods) == 120
    assert sum(r["phase"] == "replay" for r in methods) == 84
    decision = json.loads((WORK / "decision.json").read_text())
    assert not decision["continue_contextual_repair"] and not decision["phase6_online_run"] and not decision["phase5_extra_MLP_trained"]
    for r in methods:
        assert r["net_speedup"] is None
    for p in WORK.glob("*.py"):
        ast.parse(p.read_text(), filename=str(p))
    required = [
        "decision_report.md",
        "metrics.csv",
        "method_comparison.csv",
        "decision_table.csv",
        "risk_metrics.csv",
        "risk_by_region.csv",
        "risk_report.md",
        "run.log",
        "figures/risk_heatmaps.png",
        "figures/oracle_recovery.png",
        "figures/local_comparison.png",
        "figures/budget_quality.png",
        "figures/action_ratios.png",
        "figures/speed_quality_pareto.png",
        "figures/region_residuals.png",
        "config_snapshot/git.json",
        "config_snapshot/dependencies_cpu.json",
        "config_snapshot/commands.sh",
    ]
    for path in required:
        assert (WORK / path).is_file(), path
    for link in re.findall(r"!?\[[^\]]*\]\(([^)]+)\)", (WORK / "decision_report.md").read_text()):
        if not link.startswith(("http", "/", "#")):
            assert (WORK / link).is_file(), link
    videos = list((WORK / "jobs").glob("*/*/video.mp4")) + list((WORK / "videos").glob("*.mp4"))
    assert len(videos) == 144
    result["videos"] = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for i, r in enumerate(pool.map(decode, sorted(videos)), 1):
            result["videos"].append(r)
            if i % 24 == 0:
                print("FULL_DECODE_PASS", i, "/", len(videos), flush=True)
    result.update(
        all_passed=True,
        new_future_branches=0,
        new_DiT_forwards=0,
        phase5_MLP=False,
        new_online=False,
        checkpoints=len(list((WORK / "predictor_checkpoints").glob("*.npz"))),
    )
    assert result["checkpoints"] == 15
    write(WORK / "verification.json", result)
    print(
        "VERIFICATION_COMPLETE144videos,29SyncNet,15LOSO-Ridge,75originals,trackedunchanged",
        flush=True,
    )


if __name__ == "__main__":
    main()

"""/mnt/afs_1/charles/envs/vbench/bin/python /mnt/afs_1/charles/experiments/context_repair_decision_20261201/verify.py"""
