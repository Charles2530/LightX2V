"""Read-only file, tensor, trajectory and repository audit before decisions."""

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import torch
from common import ROOT, SCENES, SOURCE, WORK, csv_rows, write

PRIOR = WORK.parent / "contextual_repair_20261201"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as file:
        for b in iter(lambda: file.read(8 * 1024**2), b""):
            h.update(b)
    return h.hexdigest()


def tensors(value, prefix=""):
    out = []
    if isinstance(value, torch.Tensor):
        return [
            {
                "key": prefix,
                "shape": list(value.shape),
                "dtype": str(value.dtype),
                "finite": bool(torch.isfinite(value).all()),
            }
        ]
    if isinstance(value, dict):
        for key, v in value.items():
            out.extend(tensors(v, prefix + "." + str(key)))
    if isinstance(value, (list, tuple)):
        for key, v in enumerate(value):
            out.extend(tensors(v, prefix + "." + str(key)))
    return out


def git(*args):
    return subprocess.check_output(["git", "-c", f"safe.directory={ROOT}", "-C", str(ROOT), *args]).decode()


def main():
    torch.set_num_threads(4)
    files = []
    mapping = []
    old = {r["path"]: r for r in json.loads((PRIOR / "source_files.json").read_text())}
    for scene in SCENES:
        folder = SOURCE / scene
        densepath = folder / "dense_drafts.pt"
        dense = torch.load(densepath, map_location="cpu", weights_only=True)
        g = dense["geometry"]
        cv = g["num_condition_video_rows"]
        n = g["num_latent_frames"] * (g["latent_height"] // 2) * (g["latent_width"] // 2)
        snaps = dense["snapshots"]
        assert len(snaps) == 4 and [s["step"] for s in snaps] == [1, 2, 3, 4]
        assert all(s["video"].shape == (n + cv, 96) for s in snaps)
        for path in [densepath] + sorted(folder.glob("full_k*_b*.pt")):
            value = dense if path == densepath else torch.load(path, map_location="cpu", weights_only=True)
            digest = sha(path)
            assert digest == old[str(path)]["sha256"]
            files.append(
                {
                    "path": str(path),
                    "bytes": path.stat().st_size,
                    "sha256": digest,
                    "tensors": tensors(value),
                }
            )
            if path != densepath:
                assert value["video"].shape == snaps[0]["video"].shape and value["mode"] == "full"
                assert torch.equal(value["video"][:cv], snaps[0]["video"][:cv])
        for k in [1, 2, 3]:
            branches = [torch.load(p, map_location="cpu", weights_only=True)["branch"] for p in folder.glob(f"full_k{k}_b*.pt")]
            assert sorted(branches) == list(range(8))
        mapping.append(
            {
                "scene": scene,
                "request": dense["request"],
                "geometry": g,
                "tokens": n,
                "packed_coordinates": 96,
                "grid": [
                    g["num_latent_frames"],
                    g["latent_height"] // 2,
                    g["latent_width"] // 2,
                ],
                "index_mapping": "token i -> t=i//1008; y=(i%1008)//42; x=i%42; coordinates=24channels x2x2patch",
                "steps": [
                    {
                        "k": s["step"],
                        "snapshot_index": j,
                        "sigma_video": s["sigma_video"],
                        "sigma_audio": s["sigma_audio"],
                    }
                    for j, s in enumerate(snaps)
                ],
            }
        )
        out = WORK / "data" / scene
        out.mkdir(parents=True, exist_ok=True)
        for name in [
            "geometry.json",
            "request.json",
            "drafts_raw.npy",
            "condition_rows.npy",
            "initial_noise.npy",
            "regions.npz",
            "dense_audio.npz",
        ]:
            shutil.copy2(PRIOR / "data" / scene / name, out / name)
        for k in [1, 2, 3]:
            shutil.copy2(PRIOR / "data" / scene / f"k{k}.npz", out / f"k{k}.npz")
        print("AUDIT_SCENE_PASS", scene, n, "branches24", flush=True)
    assert len(files) == 75
    status = git("status", "--porcelain=v1", "--untracked-files=no")
    write(
        WORK / "audit.json",
        {
            "commit": git("rev-parse", "HEAD").strip(),
            "branch": git("branch", "--show-current").strip(),
            "tracked_worktree_status": status,
            "worktree_clean": not bool(status),
            "source_files": files,
            "mapping": mapping,
            "new_branches_generated": 0,
            "entrypoints": {
                "sampler": str(ROOT / "lightx2v/models/schedulers/minimax_h3/token_saturation.py"),
                "source_capture": str(SOURCE / "run_branches.py"),
                "hidden_observation": str(PRIOR / "capture_hidden.py"),
            },
            "original_dense_hook_verified": {scene: json.loads((SOURCE / scene / "validation.json").read_text()) for scene in SCENES},
        },
    )
    csv_rows(
        WORK / "data_files.csv",
        [
            {
                "path": r["path"],
                "bytes": r["bytes"],
                "sha256": r["sha256"],
                "tensor_shapes": json.dumps(r["tensors"]),
            }
            for r in files
        ],
    )
    shutil.copy2(
        PRIOR / "repository_manifest.json",
        WORK / "config_snapshot/repository_manifest.json",
    )
    shutil.copy2(PRIOR / "config.json", WORK / "config_snapshot/h3_config.json")
    write(
        WORK / "config_snapshot/git.json",
        {
            "branch": git("branch", "--show-current").strip(),
            "commit": git("rev-parse", "HEAD").strip(),
            "status": status,
            "diff_stat": git("diff", "--stat"),
        },
    )
    (WORK / "config_snapshot/worktree.patch").write_text(git("diff", "--", "lightx2v"))
    print("AUDIT_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
