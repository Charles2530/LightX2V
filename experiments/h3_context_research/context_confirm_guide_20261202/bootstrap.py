"""Read-only code/data audit; preserve dirty worktree, prompt separation and source artifacts."""

import datetime
import hashlib
import json
import shutil
import subprocess

import torch
from common import ITEMS, OLD, PRIOR, ROOT, SEEDS, SPLITS, WORK, write


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(8 * 1024**2), b""):
            h.update(b)
    return h.hexdigest()


def main():
    torch.set_num_threads(8)
    out = WORK / "audit"
    out.mkdir(exist_ok=True)

    def git(*a):
        return subprocess.check_output(["git", "-C", str(ROOT), *a], text=True)

    write(
        out / "git.json",
        {
            "commit": git("rev-parse", "HEAD").strip(),
            "branch": git("branch", "--show-current").strip(),
            "status": git("status", "--short", "--untracked-files=no"),
            "utc": str(datetime.datetime.now(datetime.timezone.utc)),
        },
    )
    (out / "worktree.patch").write_text(git("diff", "--", "lightx2v"))
    rows = []
    for row in json.loads((PRIOR / "config_snapshot/source_files.json").read_text()):
        actual = sha(row["path"])
        assert actual == row["sha256"]
        rows.append(row)
    write(out / "original_files.json", rows)
    frozen = {k: [{"id": s, **ITEMS[s]} for s in ids] for k, ids in SPLITS.items()}
    write(
        WORK / "split.json",
        {
            "created_utc": str(datetime.datetime.now(datetime.timezone.utc)),
            "seeds": SEEDS,
            "splits": frozen,
            "test_policy": "T04 prior labels not used to choose candidates; beta0/causality only. test metrics after frozen_parameters.json. Images ship/snake absent train/cal; bakery train/cal references overlap disclosed.",
        },
    )
    for scene in ["I02_FACE", "F01_CLAP"]:
        p = OLD / scene / "dense_drafts.pt"
        dense = torch.load(p, weights_only=True, map_location="cpu")
        g = dense["geometry"]
        cv = g["num_condition_video_rows"]
        folder = WORK / "trajectories" / scene / "seed_0"
        folder.mkdir(parents=True, exist_ok=True)
        if not (folder / "trajectory.pt").exists():
            saved = {
                "geometry": g,
                "request": dense["request"],
                "drafts": torch.stack([s["video"][cv:] for s in dense["snapshots"]]),
                "xt_video": torch.stack([s["xt_video"] for s in dense["snapshots"]]),
                "xt_audio": torch.stack([s["xt_audio"] for s in dense["snapshots"]]),
                "draft_audio": torch.stack([s["audio"] for s in dense["snapshots"]]),
                "condition": dense["snapshots"][0]["video"][:cv],
                "sigmas": [s["sigma_video"] for s in dense["snapshots"]],
                "classification": "normal dense4step, reused original",
                "source": str(p),
            }
            torch.save(saved, folder / "trajectory.pt")
            shutil.copy2(OLD / scene / "dense_control.mp4", folder / "video.mp4")
            write(folder / "metadata.json", {"reused": True, "source": str(p), "sha256": sha(p), "steps": [1, 2, 3, 4]})
    config = json.loads((WORK / "config.json").read_text())
    write(out / "config.json", config)
    versions = {"torch": torch.__version__, "cuda": torch.version.cuda}
    write(out / "versions.json", versions)
    docs = []
    for p in (WORK / "documents").glob("*outline.json"):
        r = json.loads(p.read_text())
        docs.append({"file": str(p), "title": r.get("title"), "revision": r.get("revision_id"), "url": r.get("document_url"), "sha256": sha(p)})
    write(out / "document_versions.json", docs)
    print("AUDIT", len(rows), "source files", docs, flush=True)


if __name__ == "__main__":
    main()
