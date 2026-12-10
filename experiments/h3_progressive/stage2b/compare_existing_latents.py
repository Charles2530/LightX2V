"""CPU-only comparison of existing P1 states; does not use the second GPU."""

import json
from pathlib import Path

import torch
import torch.nn.functional as F

WORK = Path(__file__).resolve().parents[1]
paths = {
    "single_LLHH050": WORK / "stage3/screen/LLHH050/T01_P1/seed_0/latents.pt",
    "SP2_LLHH050": WORK / "stage2/lowres_rank0/LLHH050/latents.pt",
    "SP2_LLHH050_rank0": WORK / "stage2/lowres_rank0/LLHH050_rank0/latents.pt",
    "single_HHHH": WORK / "stage1/baseline/T01_P1/seed_0/latents.pt",
    "SP2_HHHH": WORK / "stage2/lowres_rank0/HHHH/latents.pt",
}
values = {k: torch.load(p, map_location="cpu", weights_only=True) for k, p in paths.items()}
rows = []
for a, b in [("SP2_LLHH050_rank0", "single_LLHH050"), ("SP2_LLHH050", "single_LLHH050"), ("SP2_LLHH050_rank0", "SP2_LLHH050"), ("SP2_HHHH", "single_HHHH")]:
    for modality in ["video", "audio"]:
        x, y = values[a][modality].double().flatten(), values[b][modality].double().flatten()
        rows.append({"a": a, "b": b, "modality": modality, "max_abs_diff": float((x - y).abs().max()), "cosine": float(F.cosine_similarity(x, y, dim=0)), "equal": torch.equal(x, y)})
output = WORK / "stage2b"
(output / "latent_comparison.json").write_text(
    json.dumps(
        {
            "n_prompt_seed_pairs": 1,
            "case": "P1 seed0",
            "new_gpu_runs": 0,
            "source_paths": {k: str(p) for k, p in paths.items()},
            "rows": rows,
            "limitations": "Existing runs; no new matched-state per-layer replay. Numerical closeness on one sample cannot establish audiovisual quality equivalence across all prompts or directly transfer the full single-GPU acceptance gate.",
        },
        indent=2,
    )
    + "\n"
)
s = "# 原有单卡/SP2 latent偏差\n\n仅CPU读取已有P1 seed0，n=1，不启动任何新GPU任务；未做新的SP2通信优化。数据来源见JSON，资源状态沿各原任务记录。\n\n| A | B | 模态 | 余弦 | 最大差 |\n|---|---|---|---:|---:|\n"
for row in rows:
    s += f"| {row['a']} | {row['b']} | {row['modality']} | {row['cosine']:.6f} | {row['max_abs_diff']:.6f} |\n"
s += "\n数值更接近单卡可支持“部分差异来自SP路径”的解释，但没有同状态逐层消融，不能唯一归因于FP8交换，更不能据一个seed让单卡全量画质结论直接覆盖SP2。SP2通信合并与去重编译不属于本轮单卡主线，尚未执行。\n"
(output / "results.md").write_text(s)
print([(r["a"], r["b"], r["modality"], round(r["cosine"], 6)) for r in rows])
