"""Validate selected-step captures/identity and keep resource limits explicit."""

import gzip
import json
from pathlib import Path

WORK = Path(__file__).parents[1]
rows = []
for base in ["sp1_selected", "sp2_scoped"]:
    folder = WORK / "stage2" / base
    for session_path in sorted(folder.glob("*/*/rank_*/session.json")):
        session = json.loads(session_path.read_text())
        assert session["status"] == "complete" and session["captured"] == 1 and session["failed_calls"] == 0
        traces = session["trace_files"]
        assert len(traces) == 1
        trace = json.load(gzip.open(session_path.parent / traces[0], "rt"))
        kernels = sum(event.get("cat") == "kernel" for event in trace["traceEvents"])
        request = json.loads((session_path.parents[1] / "request_0.json").read_text())
        rows.append(
            {
                "capture": str(session_path.parent),
                "kernels": kernels,
                "gpu_events_present": kernels > 0,
                "record_shapes": session["record_shapes"],
                "rank": session["metadata"]["rank"],
                "boundary_checks_pass": request["resource"]["boundary_checks_pass"],
                "metadata_identity_present": bool(session["metadata"].get("identity")),
            }
        )
for task in ["task_sp1_clean.json", "task_sp1_selected.json", "task_sp2_scoped.json"]:
    assert json.loads((WORK / "stage2" / task).read_text())["returncode"] == 0
result = {
    "sessions": rows,
    "known_missing_first_single_step_clean": True,
    "single_rank_low_uses_original_segment_trace": True,
    "all_dual_rank_scopes_have_gpu_events": all(row["gpu_events_present"] for row in rows if "sp2_scoped" in row["capture"]),
    "resource_protocol": "boundary-only, user requested",
    "performance_not_profiler_latency": True,
    "optimizations_validated": False,
}
(WORK / "stage2/acceptance_profile.json").write_text(json.dumps(result, indent=2) + "\n")
print("sessions", len(rows), "dual GPU coverage", result["all_dual_rank_scopes_have_gpu_events"])
