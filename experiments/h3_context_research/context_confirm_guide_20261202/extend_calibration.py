from pathlib import Path

p = Path(__file__).parent
f = p / "pilot.py"
s = f.read_text().replace("    a = p.parse_args()", '    p.add_argument("--selected", action="store_true")\n    p.add_argument("--seeds", nargs="+", type=int, default=[0])\n    a = p.parse_args()')
s = s.replace(
    '    groups = {"early": [0, 1], "middle": [24, 25], "late": [48, 49]}',
    '    groups = {"early": [0, 1], "middle": [24, 25], "late": [48, 49]}\n    if a.selected:\n        params = json.loads((WORK / "screened_parameters.json").read_text())\n        groups = {params["guide_group"]: params["guide_layers"]}',
)
s = s.replace(
    '        for scene in a.ids:\n            assert scene not in SPLITS["test"]\n            seed = 0',
    '        for scene, seed in [(scene, seed) for scene in a.ids for seed in a.seeds]:\n            assert scene not in SPLITS["test"]',
)
s = s.replace('out = WORK / "pilot" / scene / source', 'out = WORK / "pilot" / scene / (f"{source}_seed{seed}" if a.selected else source)')
s = s.replace(
    "for beta in [0.0] if len(scheduler.context_ids) == 0 else [0.0, 0.25, 0.75]:",
    'for beta in [0.0] if len(scheduler.context_ids) == 0 else ([0.0, params["guide_beta"]] if a.selected else [0.0, 0.25, 0.75]):',
)
s = s.replace(
    "                        grid=scheduler.grid_shape,",
    "                        grid=scheduler.grid_shape,\n                        seed=seed,\n                        scene=scene,\n                        source=source,",
)
f.write_text(s)
f = p / "analyze_pilot.py"
s = f.read_text().replace('    p.add_argument("--freeze", action="store_true")', '    p.add_argument("--freeze", action="store_true")\n    p.add_argument("--screen", action="store_true")')
s = s.replace('                            "source": source,', '                            "source": source,\n                            "seed": t.get("seed", 0),')
start = s.index("    if a.freeze:")
end = s.index("\n\n\nif __name__", start)
s = (
    s[:start]
    + """    if a.screen:
        groups = {}
        for r in rows:
            if r["source"] == "native" and r["region"] == "all" and r["point"] == params["point"] and r["method"] == "B1":
                groups.setdefault((r["group"], r["beta"]), []).append(r)
        stable = [(key, vs) for key, vs in groups.items() if len(vs) == 2 and all(v["relative_error_gain"] > 0 and v["net_fraction_full"] > 0 for v in vs)]
        # Test the best actual nonzero operator even if screening gains are weak.
        # Recommendation remains separate from measurement of the experimental operator.
        pool = stable or [(key, vs) for key, vs in groups.items() if len(vs) == 2]
        key, vs = max(pool, key=lambda kv: np.mean([v["relative_error_gain"] for v in kv[1]]))
        params.update(guide_group=key[0], guide_beta=key[1],
            guide_layers={"early":[0,1],"middle":[24,25],"late":[48,49]}[key[0]],
            guide_selection="training mean paired error gain; measure nonzero operator despite weak coverage",
            guide_is_fallback=False, guide_training_stable=bool(stable), enable_extra_verify=True)
        write(WORK / "screened_parameters.json", params)
        print("SCREENED", key, bool(stable), flush=True)
    if a.freeze:
        params = json.loads((WORK / "screened_parameters.json").read_text())
        cal = [r for r in rows if r["scene"] in __import__("common").SPLITS["calibration"] and r["region"]=="all" and r["point"]==params["point"] and r["method"]=="B1"]
        params["guide_calibration_samples"] = len(cal)
        params["guide_recommended"] = bool(cal and all(r["relative_error_gain"]>0 and r["net_fraction_full"]>0 for r in cal))
        params["frozen_utc"] = __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat()
        params["test_seen"] = False
        params["test_policy"] = "no parameter changes after this file"
        write(WORK / "frozen_parameters.json", params)
        print("FROZEN", params["first_method"], params["guide_beta"], params["guide_layers"], "recommended", params["guide_recommended"], flush=True)
"""
    + s[end:]
)
f.write_text(s)
f = p / "compare_mechanisms.py"
s = f.read_text().replace('"seed_0/trajectory.pt"', 'f"seed_{pair.get("seed",0)}/trajectory.pt"')
# f-string quote escaping manually avoid nested same quote.
s = s.replace('f"seed_{pair.get("seed",0)}/trajectory.pt"', "f\"seed_{pair.get('seed',0)}/trajectory.pt\"")
f.write_text(s)
f = p / "after_pilot.sh"
s = f.read_text()
i = s.index("OMP_NUM_THREADS=8 .venv_h3_runtime/bin/python")
s = s[i:]
s = (
    """#!/usr/bin/env bash
set -euo pipefail
cd /mnt/afs_1/charles/codes/5090/LightX2V-main
OMP_NUM_THREADS=8 .venv_h3_runtime/bin/python /mnt/afs_1/charles/experiments/context_confirm_guide_20261202/analyze_pilot.py --screen > /mnt/afs_1/charles/experiments/context_confirm_guide_20261202/pilot_screen.log 2>&1
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 MASTER_ADDR=127.0.0.1 MASTER_PORT=29913 RANK=0 WORLD_SIZE=1 LOCAL_RANK=0 .venv_h3_runtime/bin/python /mnt/afs_1/charles/experiments/context_confirm_guide_20261202/pilot.py --ids T03_FACE I01_P5 F02_RAMEN F03_BAKERY --sources native --seeds 0 1 --selected > /mnt/afs_1/charles/experiments/context_confirm_guide_20261202/pilot_calibration.log 2>&1
"""
    + s
)
f.write_text(s)
