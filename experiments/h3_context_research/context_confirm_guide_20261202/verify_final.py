"""Fresh evidence: original data/worktree preserved, causal features, dense alignment, complete real runs/media."""

import concurrent.futures
import hashlib
import json
import subprocess

import numpy as np
import torch
from candidates import candidates, raw_features
from common import ROOT, SEEDS, SPLITS, WORK, write


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def media(path):
    p = subprocess.run(["ffmpeg", "-v", "error", "-threads", "1", "-xerror", "-i", str(path), "-f", "null", "-"], capture_output=True, text=True)
    assert p.returncode == 0, (str(path), p.stderr[-2000:])
    meta = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)], text=True))
    return dict(
        path=str(path),
        sha256=sha(path),
        streams=[
            dict(codec_type=s["codec_type"], codec_name=s["codec_name"], duration=s.get("duration"), frames=s.get("nb_frames"), width=s.get("width"), height=s.get("height")) for s in meta["streams"]
        ],
    )


def main():
    torch.set_num_threads(4)

    def git(*args):
        return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True)

    audit = json.loads((WORK / "audit/git.json").read_text())
    assert git("rev-parse", "HEAD").strip() == audit["commit"]
    assert git("branch", "--show-current").strip() == "spec-h3"
    assert git("diff", "--", "lightx2v") == (WORK / "audit/worktree.patch").read_text()
    source = json.loads((WORK / "audit/original_files.json").read_text())
    for row in source:
        assert sha(row["path"]) == row["sha256"], row["path"]
    assert len(source) == 75
    assert len([r for r in source if "/full_k" in r["path"]]) == 72
    shapechecks = []
    for split, scenes in SPLITS.items():
        for scene in scenes:
            for seed in SEEDS:
                p = WORK / "trajectories" / scene / f"seed_{seed}/trajectory.pt"
                tr = torch.load(p, weights_only=True)
                g = tr["geometry"]
                n = g["num_latent_frames"] * 24 * 42
                assert tr["drafts"].shape == (4, n, 96)
                assert tr["xt_video"].shape == (4, n + len(tr["condition"]), 96)
                assert torch.isfinite(tr["drafts"]).all()
                assert np.allclose(tr["sigmas"], [1, 0.9473684430122375, 0.8571428656578064, 0.6666666865348816])
                shapechecks.append(
                    dict(split=split, scene=scene, seed=seed, tokens=n, condition_tokens=len(tr["condition"]), draft_shape=list(tr["drafts"].shape), dtype=str(tr["drafts"].dtype), sigma=tr["sigmas"])
                )
    assert len(shapechecks) == 24
    # Future steps in the provided container cannot affect current features.
    tr = torch.load(WORK / "trajectories/I02_FACE/seed_0/trajectory.pt", weights_only=True)
    history = tr["drafts"]
    shape = (57, 24, 42)
    models = {k: torch.load(WORK / f"models_k{k}.pt", weights_only=False) for k in [1, 2, 3]}
    causal = []
    for k in [1, 2, 3]:
        changed = history.clone()
        changed[k:] = torch.randn_like(changed[k:]) * 1e4
        for method in ["A3", "A4", "A5"]:
            assert torch.equal(raw_features(history, k, tr["condition"], shape, method), raw_features(changed, k, tr["condition"], shape, method))
        original, _, _ = candidates(history, k, tr["condition"], shape, models[k])
        perturbed, _, _ = candidates(changed, k, tr["condition"], shape, models[k])
        assert all(torch.equal(original[m], perturbed[m]) for m in original)
        causal.append(dict(k=k, future_draft_perturbation_invariant=True))
    codehash = json.loads((WORK / "config_snapshot/implementation_hashes.json").read_text())
    for f, h in codehash["files"].items():
        assert sha(WORK / f) == h, f
    timings = []
    for scene in SPLITS["test"]:
        for seed in SEEDS:
            for method in ["dense", "HHH", "freeze", "first", "verify", "guide", "joint"]:
                root = WORK / "closed/point1" / scene / f"seed_{seed}"
                assert (root / f"{method}_warmup-1/timing.json").exists()
                for rep in [0, 1, 2]:
                    p = root / f"{method}_measured{rep}/timing.json"
                    row = json.loads(p.read_text())
                    assert row["classification"] == "real inference"
                    assert len(row["dit_per_step_s"]) == (3 if method == "HHH" else 4)
                    assert row["request_s"] > row["dit_s"] > 0
                    if method == "dense":
                        assert row["dense_video_max_abs_vs_saved"] == 0 and row["dense_audio_max_abs_vs_saved"] == 0
                    timings.append(row)
    assert len(timings) == 168
    for scene in SPLITS["test"]:
        for seed in SEEDS:
            for method in ["freeze", "first", "verify", "guide", "joint"]:
                folder = WORK / "closed/point1" / scene / f"seed_{seed}" / f"{method}_measured0"
                row = json.loads((folder / "timing.json").read_text())
                at = torch.load(folder / "freeze_at.pt", weights_only=True)
                assert int(at.sum()) == sum(c["active_rows"] for c in row["curve"]), (scene, seed, method, "freeze_at vs actual row-count mismatch")
    frozen = json.loads((WORK / "frozen_parameters.json").read_text())
    snapshot = json.loads((WORK / "config_snapshot/frozen_parameters.json").read_text())
    assert frozen == snapshot
    ready = sorted(set((WORK / "closed").glob("point*/*/*/*/video.mp4")) | set((WORK / "jobs").glob("*/*/video.mp4")) | set((WORK / "videos").glob("*.mp4")))
    # Deduplicate hardlinks for decode but record all paths.
    unique = {}
    for p in ready:
        unique.setdefault((p.stat().st_dev, p.stat().st_ino), p)
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        manifest = list(pool.map(media, unique.values()))
    write(WORK / "video_manifest.json", manifest)
    write(WORK / "trajectory_manifest.json", shapechecks)
    report = dict(
        original_files_unchanged=75,
        original_branches_complete=72,
        repository_original_dirty_diff_unchanged=True,
        normal_dense_trajectories=24,
        causal_feature_checks=causal,
        measured_main_requests=len(timings),
        main_repeats=3,
        warmed_all_methods=True,
        dense_endpoints_exact=True,
        frozen_parameters_unchanged=True,
        implementation_hashes_unchanged=True,
        unique_media_full_decode_passed=len(manifest),
        media_paths=len(ready),
        test_prompts=SPLITS["test"],
        limitations=[
            "Test has no talking face/clapping: mouth/hand are mechanism observations, not held-out generalization",
            "B4 source matching positional only, not strictly texture matched",
            "nonzero guidance correction PV differs from native FP8 PV; same sparse mask/QK; beta0 exact",
            "main repeat SD and seed variation reported separately; two seeds cannot establish population noninferiority",
        ],
    )
    write(WORK / "verification.json", report)
    print("VERIFIED", report, flush=True)


if __name__ == "__main__":
    main()
"""/mnt/afs_1/charles/codes/5090/LightX2V-main/.venv_h3_runtime/bin/python /mnt/afs_1/charles/experiments/context_confirm_guide_20261202/verify_final.py"""
