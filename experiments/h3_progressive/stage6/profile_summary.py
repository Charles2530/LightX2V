"""Extract explicitly associated Ulysses collectives using existing profile tools."""

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))


def main():
    from tools.profile.parallel_report import collective_facts
    from tools.profile.trace_report import GPU_CATEGORIES, read_trace, union_us

    rows = []
    common = {}
    for variant in ["HHHH", "HHH", "HH"]:
        for rank in [0, 1]:
            folder = HERE / "A_profile_sp2_retry/profile" / variant / f"rank{rank}"
            session = json.loads((folder / "session.json").read_text())
            assert session["status"] == "complete" and session["captured"] == 1 and len(session["trace_files"]) == 1
            path = folder / session["trace_files"][0]
            trace = read_trace(path)
            assert trace["lightx2v_capture"]["metadata"] == session["metadata"]
            identity = session["metadata"]["identity"]
            if variant in common:
                assert identity == common[variant]
            common[variant] = identity
            events = trace["traceEvents"]
            selected = {i for i, e in enumerate(events) if e.get("ph") == "X" and e.get("cat") in GPU_CATEGORIES}
            collectives, communication, gaps = collective_facts(events, selected)
            names = sorted({str(r["collective"]) for r in collectives})
            calls = [r for r in collectives if "alltoall" in str(r["collective"]).lower().replace("_", "")]
            if not calls:
                raise ValueError(f"No explicitly linked all-to-all in {variant} rank{rank}: {names}")
            intervals = [(events[i]["ts"], events[i]["ts"] + events[i]["dur"]) for c in calls for i in c["gpu_event_indices"]]
            row = dict(
                variant=variant,
                rank=rank,
                ulysses_gpu_s=union_us(intervals) / 1e6,
                collective_count=len(calls),
                collective_names=names,
                binding_gaps=len(gaps),
                trace_path=str(path.resolve()),
                trace_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                run_id=session["metadata"]["run_id"],
                scope="separate full-request capture; explicit record_param_comms correlation; Ulysses all-to-all GPU interval union overlaps DiT",
            )
            out = HERE / "A_communication_facts" / variant / f"rank{rank}.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(dict(summary=row, ulysses_collectives=calls, all_collectives=collectives, binding_gaps=gaps), ensure_ascii=False, indent=2) + "\n")
            rows.append(row)
            print("COMMUNICATION", variant, rank, row["ulysses_gpu_s"], row["collective_count"], flush=True)
            del trace, events, collectives, calls
    (HERE / "communication_summary.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
