"""Validate all 72 original branches before computing population branch risks."""

import hashlib
import shutil
import subprocess

import numpy as np
import torch
from common import ROOT, SCENES, SOURCE, WORK, csv_rows, region_masks, write


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(8 * 1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    torch.set_num_threads(8)
    torch.set_grad_enabled(False)
    manifest = []
    validations = []
    for scene in SCENES:
        path = SOURCE / scene / "dense_drafts.pt"
        dense = torch.load(path, map_location="cpu", weights_only=True)
        geom = dense["geometry"]
        cv = geom["num_condition_video_rows"]
        ca = geom["num_condition_audio_rows"]
        shape = (
            geom["num_latent_frames"],
            geom["latent_height"] // 2,
            geom["latent_width"] // 2,
        )
        n = int(np.prod(shape))
        snaps = dense["snapshots"]
        assert len(snaps) == 4 and [s["step"] for s in snaps] == [1, 2, 3, 4]
        assert dense["request"]["seed"] == 0 and dense["request"]["size"] == [768, 1344]
        for i, s in enumerate(snaps):
            assert s["video"].shape == (n + cv, 96)
            assert s["xt_video"].shape == s["video"].shape
            assert s["video"].dtype == s["xt_video"].dtype == torch.float32
            assert torch.isfinite(s["video"]).all() and torch.isfinite(s["xt_video"]).all()
            assert torch.equal(s["video"][:cv], snaps[0]["video"][:cv])
            assert s["audio"].shape[0] == 2 * geom["num_audio_latents"] + ca
        manifest.append({"path": str(path), "sha256": digest(path), "bytes": path.stat().st_size})
        branches = {}
        for k in [1, 2, 3]:
            files = sorted((SOURCE / scene).glob(f"full_k{k}_b*.pt"))
            assert len(files) == 8
            values = []
            for b, p in enumerate(files):
                branch = torch.load(p, map_location="cpu", weights_only=True)
                assert branch["k"] == k and branch["branch"] == b and branch["mode"] == "full"
                assert branch["noise_seed"] == 100000 + k * 1000 + b
                assert branch["video"].shape == snaps[k - 1]["video"].shape
                assert branch["video"].dtype == torch.float32 and torch.isfinite(branch["video"]).all()
                assert torch.equal(branch["video"][:cv], snaps[k - 1]["video"][:cv])
                values.append(branch["video"][cv:].double().numpy())
                manifest.append({"path": str(p), "sha256": digest(p), "bytes": p.stat().st_size})
            branches[k] = np.stack(values)
        # No derived metrics are written until every file for this scene passed alignment checks.
        out = WORK / "data" / scene
        out.mkdir(parents=True, exist_ok=True)
        drafts = np.stack([s["video"][cv:].double().numpy() for s in snaps])
        final = drafts[-1]
        norms = torch.from_numpy(final).norm(dim=1)
        # torch median follows the model's lower median convention, unlike numpy even-N median.
        denominator = float(norms.median().square())
        np.save(out / "drafts_raw.npy", drafts.astype(np.float32))
        np.save(out / "dense_final.npy", final.astype(np.float32))
        np.save(out / "condition_rows.npy", snaps[0]["video"][:cv].numpy())
        np.save(out / "initial_noise.npy", snaps[0]["xt_video"][cv:].numpy())
        np.savez_compressed(out / "dense_audio.npz", audio=snaps[-1]["audio"].numpy())
        masks = region_masks(scene, shape)
        np.savez_compressed(out / "regions.npz", **masks)
        steps = []
        for k, y in branches.items():
            mean = y.mean(0)
            variance_channel = y.var(0, ddof=0)
            variance = variance_channel.sum(1)
            risk = np.square(y - drafts[k - 1]).sum(2).mean(0)
            bias = np.square(mean - drafts[k - 1]).sum(1)
            loss = np.square(final - drafts[k - 1]).sum(1)
            stability = np.square(drafts[k] - drafts[k - 1]).sum(1)
            causal = np.full(n, np.nan) if k == 1 else np.square(drafts[k - 1] - drafts[k - 2]).sum(1)
            error = risk - variance - bias
            assert np.max(abs(error)) < 1e-10
            np.savez_compressed(
                out / f"k{k}.npz",
                mean=mean.astype(np.float32),
                V=variance / denominator,
                V_channel=variance_channel / denominator,
                R=risk / denominator,
                B=bias / denominator,
                L=loss / denominator,
                S=stability / denominator,
                S_causal=causal / denominator,
                V_raw=variance,
                V_channel_raw=variance_channel,
                R_raw=risk,
                B_raw=bias,
                L_raw=loss,
                S_raw=stability,
                S_causal_raw=causal,
                denominator=np.array(denominator),
            )
            row = {
                "scene": scene,
                "k": k,
                "snapshot_index": k - 1,
                "branch_k_field": k,
                "branch_file_ids": list(range(8)),
                "branch_math_ids": list(range(1, 9)),
                "tokens": n,
                "channels_per_packed_token": 96,
                "physical_latent_channels": 24,
                "patch_hw": [2, 2],
                "branches": 8,
                "grid": list(shape),
                "condition_rows_excluded": cv,
                "normalizer": denominator,
                "V_ddof": 0,
                "identity_max_abs_raw": float(abs(error).max()),
                "identity_max_abs_normalized": float(abs(error).max() / denominator),
                "S_equals_L": bool(np.array_equal(stability, loss)),
                "mean_V": float(variance.mean() / denominator),
                "mean_R": float(risk.mean() / denominator),
                "mean_L": float(loss.mean() / denominator),
            }
            steps.append(row)
        write(out / "geometry.json", geom)
        write(out / "steps.json", steps)
        write(out / "request.json", dense["request"])
        validations.extend(steps)
        print(
            "VALIDATED_SCENE",
            scene,
            n,
            "72/57/37 temporal grids; k3 S=L",
            steps[-1]["S_equals_L"],
            flush=True,
        )
    write(WORK / "source_files.json", manifest)
    write(WORK / "validation.json", validations)
    csv_rows(WORK / "validation.csv", validations)
    shutil.copy2(SOURCE / "config.json", WORK / "config.json")
    tracked = subprocess.check_output(["git", "-c", f"safe.directory={ROOT}", "-C", str(ROOT), "ls-files", "-z"]).decode().split(chr(0))
    write(
        WORK / "repository_manifest.json",
        {p: digest(ROOT / p) for p in tracked if (ROOT / p).is_file()},
    )
    write(
        WORK / "metadata.json",
        {
            "branch": "spec-h3",
            "head": subprocess.check_output(
                [
                    "git",
                    "-c",
                    f"safe.directory={ROOT}",
                    "-C",
                    str(ROOT),
                    "rev-parse",
                    "HEAD",
                ]
            )
            .decode()
            .strip(),
            "source": str(SOURCE),
            "new_denoising_branches_generated": 0,
            "decision_index": "k=1/2/3 maps snapshots[0/1/2], source field step=1/2/3; source filename b0..b7 maps math b1..b8",
            "variance": "population mean squared vector deviation; ddof=0; 96 packed coordinates=24channels x2x2; per-coordinate variance saved",
            "normalization": "torch float64 lower median of dense-final packed token L2 norms squared",
            "S": "squared forward difference d[k+1]-d[k]; S3 equals L3 exactly; all S forward-looking and analysis-only",
            "labels": "L high if exceeding whole-video step-specific75th percentile; fixed threshold for region subsets and bootstrap",
            "sample_independence": "requested token bootstrap; neighbouring tokens correlated, CI describes token-resampling uncertainty, not prompt generalization",
            "classification": [
                "dense oracle analysis",
                "oracle replay",
                "real inference only after gates",
            ],
            "stopping_rule": "any requested stop condition blocks learned-head training",
        },
    )
    (WORK / "STATUS.md").write_text("# 上下文确认实验\n\n第一阶段已完成，只读取原72分支，无新分支。k=3的S与L同量。统计与重放待完成。\n")


if __name__ == "__main__":
    main()
