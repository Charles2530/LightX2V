"""Paired AV blind review sets with keys separated from review files."""

import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / "experiments/h3_progressive"
S = WORK / "stage3"


def main():
    selection = json.loads((S / "selection.json").read_text())
    names = selection["selected_for_full"]
    progressive = [x for x in names if x not in ["HHH", "HH"]]
    for name in progressive:
        rival = "HH" if name.startswith("LLLH") else "HHH"
        for opponent, root in [("HHHH", WORK / "stage1/baseline"), (rival, S / "full" / rival)]:
            target = S / "blind_review" / f"{name}_vs_{opponent}"
            if target.exists():
                if len(list((target / "pairs").glob("*/side_by_side_silent.mp4"))) == 48:
                    continue
                raise RuntimeError("Partial blind material: inspect before resuming " + str(target))
            subprocess.run(
                [str(ROOT / ".venv_h3_runtime/bin/python"), str(WORK / "eval/blind_materials.py"), "--baseline", str(root), "--candidate", str(S / "full" / name), "--output", str(target)], check=True
            )
            key_path = target.parent / "blind_keys" / (target.name + "_blind_key.csv")
            keys = S / "blind_keys"
            keys.mkdir(exist_ok=True)
            shutil.move(key_path, keys / key_path.name)
            if len(list((target / "pairs").glob("*/A.mp4"))) != 48:
                raise RuntimeError("Missing blind pairs")
    folder = S / "blind_review"
    folder.mkdir(parents=True, exist_ok=True)
    # The helper creates a staging key subdirectory; all files were moved to
    # stage3/blind_keys above. Remove the now-empty directory from review data.
    staging_keys = folder / "blind_keys"
    if staging_keys.exists() and not any(staging_keys.iterdir()):
        staging_keys.rmdir()
    (folder / "README.md").write_text("""# GSB盲测说明

每个pair文件夹有独立带音频A.mp4、B.mp4，以及无声side_by_side_silent.mp4（左A右B）。

请分别填写B相对A的画质、音频、同步G/S/B：G表示B更好，S接近，B表示B更差。不要将画质判断代替音频或同步判断。GSB空表在每套gsb_form.csv。

顺序已随机，真实候选和基线可能在A或B。解盲时按候选所在侧换算候选Bad率，不能直接把表中B项数量当候选Bad率。密钥在stage3/blind_keys，审查时不查看。

CLAP/DeSync/身份模型缺失，自动指标不能代替人工。每套48对，16prompt×3seed；种子相关性和筛选样本重用仍有解释限制。
""")
    spec = importlib.util.spec_from_file_location("blind_materials", WORK / "eval/blind_materials.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.contact_sheets({"HHHH": WORK / "stage1/baseline", **{name: S / "full" / name for name in names}}, S / "contact_sheets_full")
    (S / "blind_materials_done.json").write_text(json.dumps({"comparisons": len(progressive) * 2, "pairs_per_comparison": 48, "gsb_collected": False}) + "\n")


if __name__ == "__main__":
    main()
