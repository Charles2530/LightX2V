"""Check policy budgets, immutable commits, paired probes, and complete media."""

import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

WORK = Path(__file__).resolve().parent
ROOT = WORK.parents[2]


def decode(path):
    result = subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-i", str(path), "-map", "0:v:0", "-map", "0:a:0", "-threads", "2", "-f", "null", "-"], check=False, capture_output=True, text=True)
    return {"path": str(path.relative_to(WORK)), "returncode": result.returncode, "error": result.stderr}


def main():
    torch.set_num_threads(8)
    checks = []
    for scene in ["T04_TEXT", "I02_FACE", "F01_CLAP"]:
        folder = WORK / "online" / scene
        source = torch.load(WORK / "raw_latents" / scene / "dense_drafts.pt", map_location="cpu", weights_only=True)
        cv = source["geometry"]["num_condition_video_rows"]
        for budget in [30, 50]:
            curves = []
            records = {}
            for strategy in ["A", "B", "C", "D"]:
                dest = folder / f"{strategy}_{budget}_seed0"
                timing = json.loads((dest / "timing.json").read_text())
                curve = [r["frozen_after"] for r in timing["curve"]]
                assert curve == sorted(curve)
                curves.append(curve)
                assert timing["model_forward_count"] == (4 if strategy == "A" else 12)
                saved = torch.load(dest / "scores_and_commits.pt", map_location="cpu", weights_only=True)
                final = torch.load(dest / "final_latents.pt", map_location="cpu", weights_only=True)["video"][cv:]
                for r in saved:
                    assert torch.equal(final[r["chosen_ids"]], r["committed"]), (scene, strategy, budget, "frozen commit changed")
                    if strategy != "D":
                        assert torch.equal(r["committed"], r["draft_at_commit"])
                    else:
                        positions = torch.searchsorted(r["active_ids"], r["chosen_ids"])
                        assert torch.equal(r["committed"], r["probe_mean"][positions])
                records[strategy] = saved
            assert all(np.allclose(curves[0], c, rtol=0, atol=1e-9) for c in curves[1:]), (scene, budget, curves)
            assert torch.equal(records["A"][0]["chosen_ids"], records["D"][0]["chosen_ids"]), (scene, budget, "A and D first selection differs")
            assert torch.equal(records["B"][0]["probe_mean"], records["C"][0]["probe_mean"]), (scene, budget, "B/C shared probes differ")
            # Independently check the risk = biased variance + squared mean-bias identity.
            b, c = records["B"][0], records["C"][0]
            ids = c["chosen_ids"]
            positions = torch.searchsorted(c["active_ids"], ids)
            drafts = torch.load(folder / "dense_seed0/drafts.pt", map_location="cpu", weights_only=True)
            scale = drafts[1]["video_x0"].norm(dim=1).median().clamp_min(1e-6)
            expected = 0.75 * b["raw_score"][positions] + (b["probe_mean"][positions] - c["draft_at_commit"]).square().sum(dim=1) / scale.square()
            maximum = float((expected - c["raw_score"][positions]).abs().max())
            assert maximum < 1e-5, (scene, budget, maximum)
            checks.append(
                {
                    "scene": scene,
                    "budget": budget,
                    "curve": curves[0],
                    "commits_immutable": True,
                    "A_D_first_selection_equal": True,
                    "B_C_first_probe_means_equal": True,
                    "online_risk_identity_max_error": maximum,
                }
            )
    original = json.loads((WORK / "source_manifest.json").read_text())
    changed = [name for name, digest in original.items() if not (ROOT / name).is_file() or hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest]
    assert not changed, changed
    videos = sorted((WORK / "online").glob("*/*/video.mp4")) + sorted((WORK / "assets").glob("*local_video_grid.mp4"))
    assert len(list((WORK / "online").glob("*/*/timing.json"))) == 33
    assert len(list((WORK / "online").glob("*/*/quality.json"))) == 33
    assert len(list((WORK / "online/I02_FACE").glob("*/sync.json"))) == 11
    with ThreadPoolExecutor(max_workers=4) as pool:
        media = list(pool.map(decode, videos))
    assert all(r["returncode"] == 0 and not r["error"] for r in media)
    result = {"policy_checks": checks, "tracked_source_changes": changed, "media": media, "media_count": len(media), "quality_count": 33, "sync_count": 11, "passed": True}
    (WORK / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print("VERIFIED", len(checks), "matched budgets;", len(media), "complete videos;", "33 quality and 11 sync results", flush=True)


if __name__ == "__main__":
    main()
