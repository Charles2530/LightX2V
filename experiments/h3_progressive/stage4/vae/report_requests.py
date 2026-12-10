"""Summarize actual request comparisons and decoder limitations."""

import json
import statistics
from pathlib import Path

WORK = Path(__file__).resolve().parents[2]
S = WORK / "stage4/vae"
allrows = []
for sp in [1, 2]:
    rows = json.loads((S / f"requests_sp{sp}/report.json").read_text())
    allrows.extend(rows)
text = "\n## 实际整请求对照\n\nP1 seed0，n=1prompt×1seed，每配置完整warmup+3次请求，单卡或SP2各自独立批次。wall取各rank最大值的中位；不把单卡与双卡数据混成纯扩展倍率。前后资源观察均保留，不声明连续独占。\n\n| 硬件 | 配置 | 请求中位 / s | 视频VAE中位 / s | 峰值显存各rank / GiB | 边界通过 |\n|---|---|---:|---:|---|---|\n"
for row in allrows:
    vals = row["requests"]
    count = len(vals[0]["ranks"])
    vae = statistics.median(sum(v["ranks"][0]["profiles"].get("Run Video VAE Decoder", [])) for v in vals)
    memory = [max(v["ranks"][rank]["peak_gib"] for v in vals) for rank in range(count)]
    text += (
        f"| {row['hardware']} | {row['variant']} | {row['median_wall_s']:.3f} | {vae:.3f} | "
        + ", ".join(f"{v:.3f}" for v in memory)
        + f" | {sum(v['resource']['boundary_checks_pass'] for v in vals)}/3 |\n"
    )
text += "\n核心decoder FP8在本P1请求中有收益，但decoded RGB不是逐元素相等，LPIPS/PSNR见上方七prompt replay表。所有候选的DiT最终video/audio latent与其baseline逐元素相等、最大差0；单卡HHHH baseline另与stage1相等。只证明采样路径未改，不能证明解码语义质量相同。默认关闭，不把这个数据写成HH等质或HHHH零损替代。\n"
text += "\n## 其他候选边界\n\n- 原生SP2的tile-parallel decoder已存在，并按统一时空tile列表分配、回收后原序stitch/blend，保留token_overlap2、frame_overlap5、token_drop3等causal边界，没有自行切无重叠片段。此处SP2对照已经包含这条现有路径，不能当本次新加速。\n- 实际运行设decode tile为304×320、空间重叠64×64；runtime_inventory加载时默认256×256不能冒充生产使用tile。两者明确分开。\n- 本FP8请求批次没有使用流式decode/编码重叠；原runner先完整VAE和uint8/D2H再进入CPU libx264编码。新增任务内流式候选的等值、资源与整请求独立记录见stage4/vae/stream_followup/results.md，不把它混入此批收益。\n- NVENC列表可见但实际初始化缺libnvidia-encode.so.1，probe失败，不算可用后端。原stdout/stderr在nvenc_probe.log。\n- channels_last_3d没有稳定收益，uint8 PSNR约65dB以上仍非完全相等，不改默认。全decoder FP8在proj_in形状报CUTLASS不能实现，原失败保留；只核心block FP8是有实际可执行的独立候选。\n"
p = WORK / "vae_breakdown.md"
original = p.read_text().split("\n## 实际整请求对照")[0]
p.write_text(original + text)
(S / "full_request_summary.json").write_text(
    json.dumps(
        {
            "requests": allrows,
            "default_enabled": False,
            "n_unique_prompt_seed_pairs": 1,
            "n_requests_per_configuration": 3,
            "streaming_overlap_implemented": False,
            "nvenc_available": False,
            "decode_quality_human_approved": False,
        },
        indent=2,
    )
    + "\n"
)
print("Full VAE request report", [(r["hardware"], r["variant"], r["median_wall_s"]) for r in allrows])
