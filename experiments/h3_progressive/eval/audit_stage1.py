"""Check phase-one acceptance criteria without inventing absent stages."""

import hashlib
import json
from pathlib import Path

WORK = Path(__file__).parents[1]
manifest = json.loads((WORK / "eval_set.json").read_text())
assert len(manifest["prompts"]) == 16 and manifest["seeds"] == [0, 1, 2]
assert {t: sum(p["task"] == t for p in manifest["prompts"]) for t in manifest["task_counts"]} == manifest["task_counts"]
assert hashlib.sha256((WORK / "eval_set.json").read_bytes()).hexdigest() == (WORK / "stage1/eval_set_sha256.txt").read_text().strip()
items = []
for item in manifest["prompts"]:
    for seed in manifest["seeds"]:
        folder = WORK / "stage1/baseline" / item["id"] / f"seed_{seed}"
        row = json.loads((folder / "metrics.json").read_text())
        assert row["changing_resolution"] is False and len(row["steps"]) == 4
        assert row["resource"]["boundary_checks_pass"] and not row["resource"]["continuous_exclusivity_verified"]
        metric = json.loads((WORK / "stage1/metrics" / item["id"] / f"seed_{seed}.json").read_text())
        assert metric["consistency_sampling_fps"] == 4 and len(metric["quality_frame_indices"]) == 16
        assert (WORK / "stage1/flow" / item["id"] / f"seed_{seed}" / "flow.json").exists()
        assert all(metric[k] is None for k in ["clap_similarity", "desync", "face_identity_cosine"])
        items.append((item["id"], seed))
assert len(items) == 48
invariance = json.loads((WORK / "stage1/baseline/invariance_instrumented/metrics.json").read_text())["latent_regression"]
assert all(x["equal"] and x["max_abs_diff"] == 0 for x in invariance.values())
assert json.loads((WORK / "stage1/task_suite.json").read_text())["returncode"] == 0
assert len(list((WORK / "stage1/contact_sheets").glob("*.png"))) == 16
floor = list((WORK / "stage1/floor").glob("rate_*/repeat_*/metrics.json"))
complete = len(floor) == 15 and (WORK / "stage1/hardware_transfer.json").exists()
result = {
    "baseline_samples_verified": 48,
    "frozen_manifest_unchanged": True,
    "final_latent_max_abs_diff_video": 0,
    "final_latent_max_abs_diff_audio": 0,
    "quality_samples": 48,
    "flow_samples": 48,
    "contact_sheets": 16,
    "floor_requests": len(floor),
    "phase1_complete": complete,
    "phase2_optimizations_complete": False,
    "phase3_gate": "not_started",
    "training_checkpoint": None,
    "missing_metrics": ["CLAP", "Synchformer DeSync", "face identity"],
    "manual_GSB": "baseline-repeat pair only; actual candidate comparison deferred until stage 3",
}
(WORK / "stage1/acceptance.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
