"""Recheck source hashes, token arithmetic, paired bootstrap, replay and media."""

import hashlib
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from common import ROOT, SCENES, SOURCE, WORK, write
from sklearn.metrics import average_precision_score, roc_auc_score


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def decode_check(path):
    cmd = [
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
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert result.returncode == 0 and not result.stderr.strip(), (
        str(path),
        result.stderr,
    )
    return {
        "path": str(path.relative_to(WORK)),
        "full_video_audio_decode": "pass",
        "bytes": path.stat().st_size,
    }


def main():
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    checks = {}
    source = json.loads((WORK / "source_files.json").read_text())
    assert len(source) == 75
    for item in source:
        assert Path(item["path"]).stat().st_size == item["bytes"]
        assert digest(item["path"]) == item["sha256"], item["path"]
    checks["source_files_unchanged"] = len(source)
    repo = json.loads((WORK / "repository_manifest.json").read_text())
    for relative, checksum in repo.items():
        assert digest(ROOT / relative) == checksum, relative
    checks["repository_tracked_files_unchanged"] = len(repo)
    print("HASHES_PASS", len(source), len(repo), flush=True)
    steps = []
    metrics = json.loads((WORK / "statistics/metrics.json").read_text())
    for scene in SCENES:
        folder = WORK / "data" / scene
        drafts = np.load(folder / "drafts_raw.npy")
        geom = json.loads((folder / "geometry.json").read_text())
        n = drafts.shape[1]
        cv = geom["num_condition_video_rows"]
        assert drafts.shape == (4, n, 96)
        assert n == geom["num_latent_frames"] * 24 * 42
        final = drafts[-1].astype(np.float64)
        denominator = float(torch.from_numpy(final).norm(dim=1).median().square())
        for k in [1, 2, 3]:
            data = np.load(folder / f"k{k}.npz")
            assert float(data["denominator"]) == denominator
            for key in ["V", "R", "B", "L", "S"]:
                assert data[key].shape == (n,) and np.isfinite(data[key]).all()
                np.testing.assert_allclose(data[key] * denominator, data[key + "_raw"], rtol=1e-14, atol=1e-14)
            identity = float(abs(data["R"] - data["V"] - data["B"]).max())
            assert identity < 1e-12
            np.testing.assert_allclose(data["V_channel_raw"].sum(1), data["V_raw"], rtol=1e-14, atol=1e-14)
            physical = np.load(folder / f"k{k}_physical_channel_variance.npz")
            assert physical["raw"].shape == (n, 24)
            np.testing.assert_allclose(physical["raw"].sum(1), data["V_raw"], rtol=1e-14, atol=1e-14)
            np.testing.assert_allclose(
                data["L_raw"],
                np.square(final - drafts[k - 1]).sum(1),
                rtol=1e-14,
                atol=1e-14,
            )
            if k == 3:
                assert np.array_equal(data["S"], data["L"])
            masks = dict(np.load(folder / "regions.npz"))
            for region, mask in masks.items():
                threshold = np.quantile(data["L"], 0.75)
                labels = data["L"][mask] > threshold
                bootstrap = np.load(WORK / "statistics" / f"{scene}_k{k}_{region}_bootstrap.npz")
                rows = [m for m in metrics if (m["scene"], m["k"], m["region"]) == (scene, k, region)]
                for row in rows:
                    score = data[row["score"]][mask]
                    samples = bootstrap[row["score"]]
                    if row["auroc"] is None:
                        assert samples.size == 0
                        continue
                    assert samples.shape == (1000, 2) and row["bootstrap_repeats_valid"] == 1000
                    assert abs(roc_auc_score(labels, score) - row["auroc"]) < 1e-12
                    assert abs(average_precision_score(labels, score) - row["pr_auc_ap"]) < 1e-12
                    ci = np.quantile(samples, [0.025, 0.975], axis=0)
                    np.testing.assert_allclose(
                        ci,
                        [
                            [row["auroc_low"], row["pr_low"]],
                            [row["auroc_high"], row["pr_high"]],
                        ],
                        rtol=1e-14,
                        atol=1e-14,
                    )
            steps.append(
                {
                    "scene": scene,
                    "k": k,
                    "tokens": n,
                    "branches": 8,
                    "R_V_B_max_error": identity,
                    "metrics_recomputed": True,
                    "bootstrap_repeats": 1000,
                }
            )
        condition = np.load(folder / "condition_rows.npy")
        audio = np.load(folder / "dense_audio.npz")["audio"]
        initial = np.load(folder / "initial_noise.npy")
        for budget in [30, 50]:
            cumulative = []
            for method in ["A_S", "B_V", "C_R", "D_S_mean", "E_R_mean"]:
                job = WORK / "jobs" / scene / f"replay_{budget}_{method}"
                state = torch.load(job / "replay_state.pt", map_location="cpu", weights_only=False)
                frozen = state["frozen"].numpy()
                when = state["freeze_at"].numpy()
                data = torch.load(job / "latents.pt", map_location="cpu", weights_only=True)
                video = data["video"].numpy()
                assert np.array_equal(video[:cv], condition)
                assert np.array_equal(data["audio"].numpy(), audio)
                assert np.array_equal(video[cv:][~frozen], drafts[-1][~frozen])
                assert np.array_equal(when > 0, frozen)
                counts = [int((when > 0).sum())]
                for k in [1, 2, 3]:
                    at = when == k
                    expected = np.load(folder / f"k{k}.npz")["mean"] if method in ["D_S_mean", "E_R_mean"] else drafts[k - 1]
                    assert np.array_equal(video[cv:][at], expected[at])
                    context = state["contexts"][k - 1]
                    ids = context["context_ids"]
                    assert len(ids) % 1024 == 0 and np.all(when[ids] <= k) and np.all(when[ids] > 0)
                    # Match generation arithmetic before the final FP32 context cast.
                    expected_rows = np.zeros((len(ids), 96), np.float64)
                    for freeze_k in [1, 2, 3]:
                        taken = when[ids] == freeze_k
                        values = np.load(folder / f"k{freeze_k}.npz")["mean"] if method in ["D_S_mean", "E_R_mean"] else drafts[freeze_k - 1]
                        expected_rows[taken] = values[ids[taken]]
                    sig = context["sigma_next"]
                    expected_rows = ((1 - sig) * expected_rows + sig * initial[ids]).astype(np.float32)
                    np.testing.assert_allclose(context["context_rows"], expected_rows, rtol=1e-6, atol=1e-6)
                    counts.append(int(((when > 0) & (when <= k)).sum()))
                cumulative.append(counts)
            assert all(c == cumulative[0] for c in cumulative)
        print("ARITHMETIC_REPLAY_PASS", scene, flush=True)
    checks["steps"] = steps
    jobs = list((WORK / "jobs").glob("*/*/job.json"))
    assert len(jobs) == 165
    phases = {}
    for p in jobs:
        meta = json.loads(p.read_text())
        phase = meta["phase"]
        phases[phase] = phases.get(phase, 0) + 1
        decode = json.loads((p.parent / "decode.json").read_text())
        assert decode["DiT_forward_count"] == 0 and decode["inference_speedup"] is None
        assert (p.parent / "quality.json").is_file()
    assert phases == {
        "baseline": 3,
        "submission": 126,
        "replay": 30,
        "sigma_reference": 6,
    } or phases == {
        "submission": 126,
        "baseline": 3,
        "replay": 30,
        "sigma_reference": 6,
    }
    checks["jobs_by_phase"] = phases
    decision = json.loads((WORK / "phase5_decision.json").read_text())
    assert not decision["enter_phase5"] and not decision["real_inference_run"] and decision["new_denoising_branches"] == 0
    checks["phase5"] = decision
    pixel_rows = json.loads((WORK / "branch_mean_pixel_error.json").read_text())
    assert len(pixel_rows) == 126
    for row in pixel_rows:
        assert all(np.isfinite(row[key]) and row[key] >= 0 for key in row if key.startswith("pixel_"))
        if row["predictor"] == "oracle_mean":
            assert row["pixel_L1_to_mean_full"] == row["pixel_L2_to_mean_full"] == 0
    checks["branch_mean_pixel_pairs"] = len(pixel_rows)
    reference = []
    for scene in SCENES:
        new = np.load(WORK / "jobs" / scene / "dense/middle.npy").astype(np.int16)
        old = np.load(SOURCE / scene / "dense_hook.middle.npy").astype(np.int16)
        diff = abs(new - old)
        reference.append(
            {
                "scene": scene,
                "mean_abs_uint8": float(diff.mean()),
                "max_abs_uint8": int(diff.max()),
                "representation": "unencoded same middle frame",
            }
        )
    write(WORK / "decoder_reference_check.json", reference)
    checks["decoder_reference"] = reference
    links = re.findall(r"!?\[[^\]]*\]\(([^)]+)\)", (WORK / "README.md").read_text())
    for link in links:
        if not link.startswith(("http", "/", "#")):
            assert (WORK / link).is_file(), link
    videos = sorted((WORK / "jobs").glob("*/*/video.mp4")) + sorted((WORK / "assets").glob("*.mp4"))
    assert len(videos) == 168
    with ThreadPoolExecutor(max_workers=4) as pool:
        checks["videos"] = []
        for idx, result in enumerate(pool.map(decode_check, videos), 1):
            checks["videos"].append(result)
            if idx % 24 == 0:
                print("FULL_DECODE_PASS", idx, "/", len(videos), flush=True)
    checks["all_passed"] = True
    write(WORK / "verification.json", checks)
    print(
        "VERIFICATION_COMPLETE",
        len(videos),
        "full-length audio/video decodes;",
        len(source),
        "source hashes;",
        len(repo),
        "tracked repository hashes unchanged",
        flush=True,
    )


if __name__ == "__main__":
    main()
