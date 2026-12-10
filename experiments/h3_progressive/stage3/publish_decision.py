"""Concise Feishu final automatic gate draft; human GSB remains unfilled."""

import json
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]
S = WORK / "stage3"
summary = json.loads((S / "full_report/paired_summary.json").read_text())
comparisons = json.loads((S / "full_comparisons.json").read_text())
categories = json.loads((S / "category_comparisons.json").read_text())
replay = json.loads((S / "audio_replay_decision.json").read_text())
s = """#### 阶段3全集自动决策初稿\n\n- n=16 prompt×3 seed，每配置48条；单卡RTX5090、另一卡空闲，同形状完整预热，原Turbo-SLA合并FP8权重、90% Sage2、LightVAE、Euler。所有正式请求资源状态见表，只有前后边界观察，不声称连续独占。\n- 全集全部重新生成，不混用筛选视频。筛选prompt/seed仍在全集内，存在选择影响；bootstrap以(prompt,seed)为单位，不保证同prompt各seed独立。\n- 此处是自动证据初稿，等用户回收GSB再定稿；CLAP/DeSync/身份指标缺失均未验证。没有启动LoRA训练。\n\n| 配置 | n | 请求均值 / s | 请求中位 / s | DiT均值 / s | 边界通过 |\n|---|---|---:|---:|---:|---|\n"""
for name, row in summary.items():
    s += f"| {name} | 16×3 | {row['mean_wall_s']:.3f} | {row['median_wall_s']:.3f} | {row['mean_dit_s']:.3f} | {row['boundary_pass']}/48 |\n"
s += """\n- BUMP010是请求+0.10，单调性上限使实际切换video σ裁剪到约0.946368（实际抬升约0.089226）；后缀同比缩放。报告用每条实测sigma，不称未裁剪+0.10。\n\n下表为关键同速对手比较；各行n=48或有端点时的实际配对数，硬件/资源同上。CI为候选−对手原单位差值，质量方向另按指标解释。\n\n| 候选 | 对手 | 指标 | n | 差值 | 95% CI（10k） | 方向调整非劣条件 |
|---|---|---|---:|---:|---|---|\n"""
focus = ["subject_consistency", "background_consistency", "musiq", "aesthetic", "first_lpips_256x448", "last_lpips_256x448", "lufs_abs_delta"]
for row in comparisons:
    rival = "HH" if row["variant"].startswith("LLLH") else "HHH"
    if row["opponent"] != rival or row["metric"] not in focus or not row.get("n_pairs"):
        continue
    s += f"| {row['variant']} | {rival} | {row['metric']} | {row['n_pairs']} | {row['mean_delta_candidate_minus_baseline']:.6f} | [{row['ci95'][0]:.6f},{row['ci95'][1]:.6f}] | {row.get('noninferiority_automatic', '未定义')} |\n"
s += "\n- 主体/背景/MUSIQ/美学越高越好，LPIPS和相对HHHH的LUFS绝对偏离越低越好。非劣按方向调整CI下界≥−0.5σ；对HHHH的双侧等价判定另存在结果JSON。\n- 速度加速与DiT加速分开，任何配置都不能只据比四步更快就宣称优于同速直接减步。\n\n- 类别中最弱的自动维度如下（每条完整n和CI见category_results.csv）：\n"
for name in [k for k in summary if k not in ["HHH", "HH"]]:
    rival = "HH" if name.startswith("LLLH") else "HHH"
    items = [r for r in categories if r["variant"] == name and r["opponent"] == rival and r.get("oriented_delta_sigma") is not None and r["metric"] not in ["wall_s", "dit_s"]]
    items.sort(key=lambda x: x["oriented_delta_sigma"])
    s += "  - " + name + "：" + "；".join(f"{r['category']}/{r['metric']} {r['oriented_delta_sigma']:.2f}σ" for r in items[:3]) + "。\n"
s += f"\n- 回放A切换音频逐元素恢复，但仍{replay['n_cases_over_half_sigma']}/7样本最终LUFS超过0.5σ，按事先规则停止B/C/D；低步音频更新不能解释全部响度偏离，高步对视频轨迹的响应也需关注。回放不是可部署加速，缺失语义音质/同步指标不由latent余弦替代。\n"
s += "\n- 盲测材料为6套×48对，三种渐进分别对HHHH和同速HHH/HH。每对独立原声A/B、无声并排；密钥单独保存。GSB让用户填写B相对A，解盲时再换算候选Bad率。目前全部空表，不能填“通过”。\n- 本地交付：`decision.md`、`audio_coupling.md`、`stage3/paired_results.csv`、`stage3/category_results.csv`、`stage3/category_speed.md`、`stage3/blind_review/`、`stage3/contact_sheets_full/`、`STATUS.md`。\n- 原声视频已按配置独立全集表上传，避免在本结论再次复制240条。源码feature提交cf6706b3，T2AV条件no-op修正f49c85ec，测试不上传。失败/重试与编译记录在abnormal_runs.md、compile_fallbacks.json；没有把缺失数据或非零退出当通过。\n"
(S / "feishu_decision_draft.md").write_text(s)
print("Final automatic draft ready")
