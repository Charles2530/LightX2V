"""Audit stage-3 deliverables without declaring human or missing-metric gates passed."""

import argparse
import json
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]
S = WORK / "stage3"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    selection = json.loads((S / "selection.json").read_text())
    variants = selection["selected_for_full"]
    result = {"screen": {}, "full": {}, "gsb_collected": False, "missing_metrics": ["CLAP", "Synchformer DeSync", "face identity"], "repair_training_started": False, "selection_reuses_subset": True}
    for variant in ["LLHH050", "LLHH050FRESH", "LLLH050", "L0375L050HH", "LLHH0375", "HHH", "HH"]:
        rows = [json.loads(p.read_text()) for p in (S / "screen" / variant).glob("*/seed_0/metrics.json")]
        assert len(rows) == 7
        result["screen"][variant] = {"n": len(rows), "boundary_pass": sum(r["resource"]["boundary_checks_pass"] for r in rows)}
    baseline = json.loads((S / "screen/hhhh_regression/metrics.json").read_text())["latent_regression"]
    assert all(v["equal"] and v["max_abs_diff"] == 0 for v in baseline.values())
    result["hhhh_regression"] = baseline
    replay = json.loads((S / "audio_replay_decision.json").read_text())
    result["audio_replay"] = {"n": replay["n"], "skip_B_C_D": replay["skip_B_C_D"], "unrestored_over_half_sigma": replay["n_cases_over_half_sigma"]}
    for variant in variants:
        rows = [json.loads(p.read_text()) for p in (S / "full" / variant).glob("*/seed_*/metrics.json")]
        quality = list((S / "full_eval" / variant / "quality").glob("*/seed_*.json"))
        flow = list((S / "full_eval" / variant / "flow").glob("*/seed_*/flow.json"))
        result["full"][variant] = {
            "n": len(rows),
            "n_quality": len(quality),
            "n_flow": len(flow),
            "boundary_pass": sum(r["resource"]["boundary_checks_pass"] for r in rows),
            "reused_screen_pairs": len([p for p in (S / "full" / variant).glob("*/seed_*") if p.is_symlink()]),
        }
        if args.final:
            assert len(rows) == len(quality) == len(flow) == 48 and all(r["resource"]["boundary_checks_pass"] for r in rows), variant
    if args.final:
        progressive = [v for v in variants if v not in ["HHH", "HH"]]
        for v in progressive:
            for rival in ["HHHH", "HH" if v.startswith("LLLH") else "HHH"]:
                root = S / "blind_review" / f"{v}_vs_{rival}"
                assert len(list((root / "pairs").glob("*/A.mp4"))) == 48
                assert len(list((root / "pairs").glob("*/B.mp4"))) == 48
                assert len(list((root / "pairs").glob("*/side_by_side_silent.mp4"))) == 48
                assert (root / "gsb_form.csv").exists()
                assert (S / "blind_keys" / (root.name + "_blind_key.csv")).exists()
        assert (WORK / "decision.md").exists() and (WORK / "audio_coupling.md").exists()
    result["automatic_deliverables_complete"] = args.final
    (S / "acceptance.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
