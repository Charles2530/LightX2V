"""Interpret standalone decode timings; never extrapolate them into request wins."""

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
WORK = ROOT / "experiments/h3_progressive"
S = WORK / "stage4/vae"
sys.path.insert(0, str(ROOT))
from tools.profile.trace_report import analyze, intervals, read_trace, union_us

rows = [json.loads(p.read_text()) for p in S.glob("*/*/metrics.json")]
quality = json.loads((S / "decode_quality.json").read_text()) if (S / "decode_quality.json").exists() else []
q = {(r["variant"], r["id"]): r for r in quality}
text = "# HH VAE解码回放\n\n真实stage3 HH seed0 latent，单卡RTX5090。每输入完整warmup、3次decode replay；下面不是完整请求测速，不能直接称HH/HHHH端到端收益。每样本资源边界记录，非连续独占。原LightVAE替换后decoder Linear为FP16，敏感层FP32；encoder仍原FP8。\n\n| 路径 | 输入 | n replay | decode中位 / s | uint8+D2H / s | x264保存 / s | PSNR / dB | LPIPS | uint8相等 |\n|---|---|---:|---:|---:|---:|---:|---:|---|\n"
for r in rows:
    x = q.get((r["variant"], r["id"]), {})
    psnr = r["psnr_uint8_vs_baseline"]
    lp = x.get("lpips_decoded_256x448")
    text += (
        f"| {r['variant']} | {r['id']} | 3 | {statistics.median(x['decode_s'] for x in r['decode_requests']):.3f} | {r['postprocess_uint8_d2h_s']:.3f} | {r['cpu_x264_save_s']:.3f} | "
        + ("参考" if psnr is None else f"{psnr:.3f}")
        + " | "
        + ("待算" if lp is None else f"{lp:.6f}")
        + f" | {r['equal_uint8_vs_baseline']} |\n"
    )
text += "\n## 配置与比较边界\n\n运行时dtype/tile/overlap/compile见runtime_inventory.json。channels_last_3d只是显式改变Conv3D权重/输入布局，模型已compile；不能把本来开启compile说成新收益。fp8_decoder从官方LightVAE实际权重在线量化，使用现有FP8-F16算子；不把原36层VAE checkpoint当作12层LightVAE权重。存在差异时与噪声底比较只是诊断，仍需人工质量许可，不改默认。\n"
profile = S / "profile/session.json"
if profile.exists():
    session = json.loads(profile.read_text())
    if session.get("status") == "complete":
        trace = read_trace(S / "profile" / session["trace_files"][0])
        facts = analyze(trace)
        (S / "profile_facts.json").write_text(json.dumps(facts, ensure_ascii=False, indent=2) + "\n")
        text += "\n## 解码真实时间线\n\n| kernel类别 | GPU覆盖 / ms | 次数 |\n|---|---:|---:|\n"
        groups = {}
        for r in facts["gpu_groups"]:
            name = r["short_name"].lower()
            category = (
                "conv3d"
                if "conv" in name
                else "upsample"
                if any(t in name for t in ["upsample", "interpol", "pixel_shuffle"])
                else "norm/pointwise/layout"
                if r["family"] in ["auxiliary", "unknown"]
                else r["family"]
            )
            entry = groups.setdefault(category, {"events": set(), "count": 0})
            entry["events"].update(r["event_indices"])
            entry["count"] += r["count"]
        events = trace["traceEvents"]
        for k, v in groups.items():
            text += f"| {k} | {union_us(intervals([events[i] for i in v['events']])) / 1000:.3f} | {v['count']} |\n"
        text += "\nprofiler与正式decode replay分开；compiled融合可能把tiling/norm并入同一kernel，不能把未识别分类当独立算子精确时间。CPU uint8/D2H、x264单独用真实wall记录，不与GPU覆盖简单相加。\n"
text += "\n## 尚未验证\n\n原生SP2 tile-parallel保留causal overlap。HHHH/HH单卡与SP2完整请求已完成，见下方实际整请求对照。新流式decode/编码重叠另在stream_followup记录，不混入旧批次；NVENC初始化失败，不报收益。所有非等价候选保持默认关闭。\n"
(WORK / "vae_breakdown.md").write_text(text)
print("VAE report rows", len(rows))
