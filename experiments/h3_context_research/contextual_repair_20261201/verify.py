"""Validate immutable inputs, predictor visibility, split isolation and full media decode."""

import hashlib
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from common import ROOT, SCENES, WORK, write
from predictors import generate


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(8 * 1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def full_decode(path):
    result = subprocess.run(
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
    assert result.returncode == 0 and not result.stderr.strip(), (
        str(path),
        result.stderr,
    )
    return {
        "path": str(path.relative_to(WORK)),
        "bytes": path.stat().st_size,
        "full_video_audio_decode": "pass",
    }


def main():
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    report = {}
    files = json.loads((WORK / "source_files.json").read_text())
    assert len(files) == 75
    for file in files:
        assert Path(file["path"]).stat().st_size == file["bytes"] and digest(file["path"]) == file["sha256"]
    report["original_latents_unchanged"] = len(files)
    repo = json.loads((WORK / "repository_manifest.json").read_text())
    for name, checksum in repo.items():
        assert digest(ROOT / name) == checksum, name
    report["repository_tracked_files_unchanged"] = len(repo)
    print("SOURCE_HASHES_PASS", len(files), len(repo), flush=True)
    splits = json.loads((WORK / "splits.json").read_text())
    for split in splits:
        assert len(set(split["train"] + split["validation"] + split["test"])) == 3
    report["splits"] = splits
    replay_counts = {}
    arithmetic = []
    for scene in SCENES:
        folder = WORK / "data" / scene
        drafts = np.load(folder / "drafts_raw.npy")
        conditions = np.load(folder / "condition_rows.npy")
        audio = np.load(folder / "dense_audio.npz")["audio"]
        initial = np.load(folder / "initial_noise.npy")
        geometry = json.loads((folder / "geometry.json").read_text())
        (geometry["num_latent_frames"], 24, 42)
        n = len(initial)
        for k in [1, 2, 3]:
            data = dict(np.load(folder / f"k{k}.npz"))
            assert data["mean"].shape == (n, 96)
            relative = abs(data["R_raw"] - data["V_raw"] - data["B_raw"]) / np.maximum(data["R_raw"], 1e-15)
            assert relative.max() < 1e-12
            for key in ["R", "V", "B", "L", "S"]:
                assert data[key].shape == (n,) and np.isfinite(data[key]).all()
                np.testing.assert_allclose(
                    data[key] * data["denominator"],
                    data[key + "_raw"],
                    rtol=1e-14,
                    atol=1e-14,
                )
                assert np.array_equal(np.log1p(data[key]), data[key + "_log1p"])
            if k == 3:
                assert np.array_equal(data["L"], data["S"])
            verified = json.loads((WORK / "features" / scene / "verified.json").read_text())
            assert all(r["equal"] for r in verified["records"])
            assert np.load(WORK / "features" / scene / f"k{k}_hidden64.npy").shape == (
                n,
                64,
            )
            # Inputs include only drafts[0:k], despite loading the complete storage array.
            altered = drafts.copy()
            altered[k:] = np.nan
            # Reduced grid uses a crop of current/past arrays, no metric files.
            tinyshape = (4, 4, 4)
            a = drafts[:, :64].copy()
            b = altered[:, :64].copy()
            condition = conditions[:16] if len(conditions) else conditions
            one = generate(a, k, tinyshape, condition)
            two = generate(b, k, tinyshape, condition)
            for name in one:
                assert np.array_equal(one[name], two[name]), (
                    scene,
                    k,
                    name,
                    "future dependency",
                )
            arithmetic.append(
                {
                    "scene": scene,
                    "k": k,
                    "tokens": n,
                    "branches": 8,
                    "identity_max_relative": float(relative.max()),
                    "future_draft_perturbation_test": "pass",
                    "hidden_capture_identical": True,
                }
            )
        from head_features import features

        for k in [1, 2, 3]:
            altered = drafts.copy()
            altered[k:] = np.nan
            for version in [1, 2]:
                one = features(scene, k, version, drafts=drafts)
                two = features(scene, k, version, drafts=altered)
                assert np.array_equal(one, two), (
                    scene,
                    k,
                    version,
                    "head future dependency",
                )
        # Static feature-function source excludes the target/label paths entirely.
        feature_source = (WORK / "head_features.py").read_text()
        assert all(forbidden not in feature_source for forbidden in ["dense_final.npy", "k{k}.npz", 'mean"]', "S_high_V_low"])
        for p in (WORK / "jobs" / scene).glob("replay_*/job.json"):
            metadata = json.loads(p.read_text())
            state = torch.load(p.parent / "replay_state.pt", map_location="cpu", weights_only=False)
            latent = torch.load(p.parent / "latents.pt", map_location="cpu", weights_only=True)
            frozen = state["frozen"].numpy()
            when = state["freeze_at"].numpy()
            action = state["action"].numpy()
            v = latent["video"].numpy()
            cv = len(conditions)
            assert np.array_equal(v[:cv], conditions) and np.array_equal(latent["audio"].numpy(), audio)
            assert np.array_equal(v[cv:][~frozen], drafts[-1][~frozen])
            assert np.array_equal(frozen, when > 0) and np.array_equal(frozen, action > 0)
            counts = [int(((when > 0) & (when <= k)).sum()) for k in [1, 2, 3]]
            key = (scene, metadata["target_budget"])
            previous = replay_counts.setdefault(str(key), counts)
            assert previous == counts
            for context in state["contexts"]:
                ids = context["context_ids"]
                sigma = context["sigma_next"]
                assert len(ids) % 1024 == 0
                expected = ((1 - sigma) * v[cv:][ids].astype(float) + sigma * initial[ids]).astype(np.float32)
                np.testing.assert_allclose(expected, context["context_rows"], atol=2e-6, rtol=2e-6)
            assert metadata["speedup"] is None
        print("VISIBILITY_REPLAY_PASS", scene, flush=True)
    report["arithmetic_and_visibility"] = arithmetic
    report["same_budget_counts"] = replay_counts
    jobs = list((WORK / "jobs").glob("*/*/job.json"))
    assert len(jobs) == 288
    for p in jobs:
        json.loads(p.read_text())
        decode = json.loads((p.parent / "decode.json").read_text())
        quality = json.loads((p.parent / "quality.json").read_text())
        assert decode["DiT_forward_count"] == 0 and decode["inference_speedup"] is None
        assert np.isfinite(quality["musiq_full"]) and quality["frames"] == decode["frames"]
    metrics = json.loads((WORK / "head_metrics.json").read_text())
    assert len(metrics) == 180
    for row in metrics:
        assert len({row["train"], row["validation"], row["test"]}) == 3
        assert all(
            np.isfinite(row[key])
            for key in [
                "corrected_error_mean",
                "corrected_error_dense",
                "residual_MAE",
                "residual_cosine",
            ]
        )
    report["decoded_latent_jobs"] = len(jobs)
    report["checkpoints"] = len(list((WORK / "predictor_checkpoints").glob("*.pt")))
    assert report["checkpoints"] == 6
    text = (WORK / "README.md").read_text()
    links = re.findall(r"!?\[[^\]]*\]\(([^)]+)\)", text)
    for link in links:
        if not link.startswith(("http", "/", "#")):
            assert (WORK / link).is_file(), link
    videos = sorted((WORK / "jobs").glob("*/*/video.mp4")) + sorted((WORK / "videos").glob("*.mp4"))
    assert len(videos) == 291
    report["videos"] = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for index, result in enumerate(pool.map(full_decode, videos), 1):
            report["videos"].append(result)
            if index % 48 == 0:
                print("FULL_DECODE_PASS", index, "/", len(videos), flush=True)
    report["all_passed"] = True
    report["new_denoising_branches"] = 0
    report["observational_DiT_forwards"] = 9
    report["real_freeze_inference"] = False
    write(WORK / "verification.json", report)
    print(
        "VERIFICATION_COMPLETE",
        len(videos),
        "videos;",
        len(files),
        "source latents;",
        len(repo),
        "tracked files unchanged",
        flush=True,
    )


if __name__ == "__main__":
    main()

"""python /mnt/afs_1/charles/experiments/contextual_repair_20261201/verify.py"""
