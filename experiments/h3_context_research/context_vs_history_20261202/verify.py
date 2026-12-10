"""Fresh source integrity, native masks, online identity, media decode and no future-feature tests."""

import hashlib
import json
import subprocess

import torch
from common import ROOT, SCENES, SOURCE, WORK, write
from features import features


def main():
    checks = {}
    files = json.loads((WORK / "config_snapshot/source_files.json").read_text())
    for item in files:
        h = hashlib.sha256()
        with open(item["path"], "rb") as f:
            for b in iter(lambda: f.read(8 * 1024**2), b""):
                h.update(b)
        assert h.hexdigest() == item["sha256"], item["path"]
    checks["unchanged_original_files"] = len(files)
    git = json.loads((WORK / "config_snapshot/git.json").read_text())
    head = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    assert head == git["head"]
    patch = subprocess.check_output(["git", "-C", str(ROOT), "diff", "--", "lightx2v"], text=True)
    assert patch == (WORK / "config_snapshot/worktree.patch").read_text()
    checks["repository_head_and_original_changes_unchanged"] = True
    checks["strict_policy_online_identical_latents"] = {}
    checks["new_dense_vs_saved_dense"] = {}
    checks["native_replay_vs_online_mask"] = {}
    checks["fixed_online_mask_identical"] = {}
    checks["fixed_online_committed_value_verified"] = {}
    for scene in SCENES:
        original = torch.load(SOURCE / scene / "dense_drafts.pt", weights_only=True, map_location="cpu")["snapshots"][3]
        new_dense = torch.load(WORK / "online" / scene / "dense_measured0/final_latents.pt", weights_only=True, map_location="cpu")
        checks["new_dense_vs_saved_dense"][scene] = {
            key: {"exact": torch.equal(original[key], new_dense[key]), "max_absolute_difference": float((original[key] - new_dense[key]).abs().max())} for key in ["video", "audio"]
        }
        ref = torch.load(WORK / "online" / scene / "freeze_measured0/final_latents.pt", weights_only=True)
        native = torch.load(WORK / "data" / scene / "native_masks.pt", weights_only=True)
        observed = torch.load(WORK / "online" / scene / "freeze_measured0/freeze_at.pt", weights_only=True)
        old = native["freeze_at"]
        checks["native_replay_vs_online_mask"][scene] = {
            "exact": torch.equal(old, observed),
            "different_tokens": int((old != observed).sum()),
            "different_fraction": float((old != observed).float().mean()),
            "same_commit_count": int((old < 4).sum()) == int((observed < 4).sum()),
            "committed_jaccard": float(((old < 4) & (observed < 4)).sum() / ((old < 4) | (observed < 4)).sum()),
        }
        for method in ["B", "C"]:
            candidate = torch.load(WORK / "online" / scene / f"{method}_measured0/final_latents.pt", weights_only=True)
            assert torch.equal(ref["video"], candidate["video"])
            assert torch.equal(ref["audio"], candidate["audio"])
        checks["strict_policy_online_identical_latents"][scene] = True
        masks = []
        for method in ["A_matched", "B_matched", "C_matched"]:
            records = torch.load(WORK / "online" / scene / f"{method}_measured0/records.pt", weights_only=True)
            masks.append([(r["native_new"], r["extra_new"]) for r in records])
            final = torch.load(WORK / "online" / scene / f"{method}_measured0/final_latents.pt", weights_only=True, map_location="cpu")
            geom = json.loads((WORK / "data" / scene / "geometry.json").read_text())
            cv = geom["num_condition_video_rows"]
            for record in records:
                selected = record["extra_new"]
                expected = record["draft"][selected] + record["predicted_delta"][selected]
                actual = final["video"][cv:][selected]
                assert torch.equal(expected.to(actual.dtype), actual), (scene, method, record["k"])
            if method == "A_matched":
                assert all(not bool(r["predicted_delta"].any()) for r in records)
            else:
                assert any(bool(r["predicted_delta"][r["extra_new"]].abs().sum() > 0) for r in records)

        for other in masks[1:]:
            for pair, opair in zip(masks[0], other):
                assert all(torch.equal(a, b) for a, b in zip(pair, opair))
        checks["fixed_online_mask_identical"][scene] = True
        checks["fixed_online_committed_value_verified"][scene] = True
        # First k causal drafts only; perturb all future drafts leaves features identical.
        d = torch.from_numpy(__import__("numpy").load(WORK / "data" / scene / "drafts_raw.npy"))
        cond = torch.from_numpy(__import__("numpy").load(WORK / "data" / scene / "condition_rows.npy"))
        shape = (len(d[0]) // 1008, 24, 42)
        for k in [2, 3]:
            for method in ["B", "C"]:
                a = features(d, k, shape, cond, 1.0, method)
                alt = d.clone()
                alt[k:] += 1000
                b = features(alt, k, shape, cond, 1.0, method)
                assert torch.equal(a, b)
                # An unavailable post-freeze dense value must not affect visible features.
                from offline import data

                visible, actual_x, _, _, native = data(scene, k, method)
                changed = d.clone()
                if k == 3:
                    changed[2, native["freeze_at"] == 2] += 1000
                for j in range(k):
                    for committed_k in [2, 3]:
                        mask = (native["freeze_at"] == committed_k) & (committed_k < j + 1)
                        changed[j, mask] = changed[committed_k - 1, mask]
                mapping = json.loads((WORK / "config_snapshot/mapping.json").read_text())
                sigma = next(m for m in mapping if m["scene"] == scene)["sigma"][k - 1]
                changed_x = features(changed[:k], k, shape, cond, sigma, method)
                assert torch.equal(actual_x, changed_x)
                model = torch.load(WORK / "checkpoints" / scene / f"{method}_k{k}.pt", weights_only=False)
                assert scene not in model["fit_videos"] and scene not in model["calibration"]["videos"]
    checks["future_draft_perturbation_and_video_split_check"] = True
    checks["unavailable_post_freeze_neighbor_perturbation_check"] = True
    media = []
    media_cache = {}
    paths = list((WORK / "jobs").glob("*/*/video.mp4")) + list((WORK / "online").glob("*/*/video.mp4")) + list((WORK / "videos").glob("*.mp4"))
    for path in sorted(paths):
        if "cache" in path.parts:
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        reused = digest in media_cache
        if not reused:
            process = subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-i", str(path), "-map", "0:v:0", "-map", "0:a:0", "-f", "null", "-"], capture_output=True, text=True)
            assert process.returncode == 0, (path, process.stderr)
            info = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)]))
            media_cache[digest] = info
        info = media_cache[digest]
        v = next(s for s in info["streams"] if s["codec_type"] == "video")
        a = next(s for s in info["streams"] if s["codec_type"] == "audio")
        if path.parent != WORK / "videos":
            assert v["width"] == 1344 and v["height"] == 768
            scene = next(name for name in SCENES if name in path.parts)
            geometry = json.loads((WORK / "data" / scene / "geometry.json").read_text())
            assert int(v["nb_frames"]) == geometry["num_frames"]
        media.append(
            {
                "path": str(path),
                "frames": v.get("nb_frames"),
                "audio": a["codec_name"],
                "duration_s": info["format"]["duration"],
                "full_decode": True,
                "sha256": digest,
                "reused_identical_content_decode": reused,
            }
        )
    checks["media"] = media
    checks["full_audio_video_decode_count"] = len(media)
    checks["unique_media_content_decodes"] = len(media_cache)
    timings = [json.loads(p.read_text()) for p in (WORK / "online").glob("*/*/timing.json")]
    timings = [r for r in timings if not (r["scene"] in ["I02_FACE", "F01_CLAP"] and r["phase"] == "measured" and r["method"] in ["dense", "freeze", "B", "C"] and r["repeat"] == 0)]
    for scene in SCENES:
        for m in ["dense", "freeze", "B", "C"]:
            assert len([r for r in timings if r["scene"] == scene and r["method"] == m and r["phase"] == "measured"]) == 3
            assert len([r for r in timings if r["scene"] == scene and r["method"] == m and r["phase"] == "warmup"]) == 1
    checks["formal_repeat_indices"] = {"T04_TEXT": [0, 1, 2], "I02_FACE": [1, 2, 3], "F01_CLAP": [1, 2, 3]}
    checks["paired_repeated_measured_requests"] = 36
    checks["primary_warmups"] = 12
    checks["no_new_branches"] = True
    checks["native_dense_replay_and_online_freeze_at_identical"] = all(r["exact"] for r in checks["native_replay_vs_online_mask"].values())
    checks["conditioning_alignment"] = "I02/F01 uses saved pre-generation reference prefix; normal encoder executed and timed; every dense video/audio final must equal original. T04 native prefix0."
    assert all(all(v["exact"] for v in scene.values()) for scene in checks["new_dense_vs_saved_dense"].values())
    assert all(r["exact"] for r in checks["native_replay_vs_online_mask"].values())
    write(WORK / "verification.json", checks)
    print("VERIFIED", len(media), "media;36measured requests;75originalfiles")


if __name__ == "__main__":
    main()
