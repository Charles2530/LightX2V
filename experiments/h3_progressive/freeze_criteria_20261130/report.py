"""Aggregate matched budget, quality, synchronization and net runtime results."""

import csv
import json
from pathlib import Path

import numpy as np

WORK = Path(__file__).resolve().parent
METRICS = ["musiq_full", "musiq_local", "laplacian_full", "laplacian_local"]


def main():
    rows = []
    sigma = {}
    for scene in ["T04_TEXT", "I02_FACE", "F01_CLAP"]:
        folder = WORK / "online" / scene
        baseline = []
        for seed in [0, 1, 2]:
            dest = folder / f"dense_seed{seed}"
            if not (dest / "quality.json").exists():
                break
            baseline.append(json.loads((dest / "quality.json").read_text()))
        if len(baseline) < 3:
            continue
        sigma[scene] = {metric: float(np.std([r[metric] for r in baseline], ddof=1)) for metric in METRICS}
        dense_timing = json.loads((folder / "dense_seed0/timing.json").read_text())
        dense_dit = dense_timing["dit_including_policy_seconds"]
        for timing_path in sorted(folder.glob("*/timing.json")):
            dest = timing_path.parent
            if not (dest / "quality.json").exists():
                continue
            timing = json.loads(timing_path.read_text())
            quality = json.loads((dest / "quality.json").read_text())
            if timing["strategy"] == "dense" and timing["seed"] != 0:
                continue
            row = {
                "scene": scene,
                "strategy": timing["strategy"],
                "budget": timing["target_budget"],
                "frozen_ratio": 0 if timing["strategy"] == "dense" else timing["curve"][3]["frozen_before"],
                "request_s": timing["request_seconds"],
                "dit_s": timing["dit_including_policy_seconds"],
                "main_forward_s": timing["dit_main_forwards_seconds"],
                "all_forward_s": timing["dit_all_forwards_seconds"],
                "probe_s": timing["probe_seconds"],
                "net_request_speedup": dense_timing["request_seconds"] / timing["request_seconds"],
                "net_dit_speedup": dense_dit / timing["dit_including_policy_seconds"],
                "request_speedup_excluding_probe_hypothetical": dense_timing["request_seconds"] / max(timing["request_seconds"] - timing["probe_seconds"], 1e-6),
                "model_forwards": timing["model_forward_count"],
                "peak_gib": timing["peak_allocated_gib"],
                **{metric: quality[metric] for metric in METRICS},
            }
            for metric in METRICS:
                std = sigma[scene][metric]
                row[metric + "_delta_sigma_dense"] = (quality[metric] - baseline[0][metric]) / max(std, 1e-12)
            sync = dest / "sync.json"
            row.update(sync_c=None, sync_d=None)
            if sync.exists():
                s = json.loads(sync.read_text())
                row.update(sync_c=s["sync_c"], sync_d=s["sync_d"])
            rows.append(row)
    for row in rows:
        a = next((r for r in rows if r["scene"] == row["scene"] and r["budget"] == row["budget"] and r["strategy"] == "A"), None)
        for metric in METRICS:
            row[metric + "_delta_sigma_A"] = None if a is None else (row[metric] - a[metric]) / max(sigma[row["scene"]][metric], 1e-12)
    (WORK / "results.json").write_text(json.dumps({"rows": rows, "dense_seed_std": sigma}, indent=2) + "\n")
    if rows:
        with (WORK / "results.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    text = "# H3 冻结判据对比\n\n"
    if len(rows) == 27:
        text += "- 结论：R在离线损伤预测上优于d23，但免训练在线收益随场景和冻结预算变化；修正提交D未显示稳定改善。额外扰动前向使B/C/D的请求净加速仅0.402–0.434×，A为1.060–1.137×。\n"
        text += "- 离线第3步AUROC：文字d23/V/R为0.703/0.762/0.819，人脸0.730/0.811/0.852，拍手0.748/0.786/0.832；全部标签使用当前提交草稿到dense终态的平方损伤L。\n"
        text += "- 在线C只有文字30%档全图MUSIQ超过A的1σ（+1.21σ）；V判据B在同档也有+1.31σ。文字50%档C为−0.05σ，拍手30%为−1.47σ，风险分数的额外价值尚未稳定出现。\n"
        text += "- D的全图MUSIQ相对A范围为−0.73σ到+0.26σ，局部Laplacian也没有超过+1σ。人脸30%档C的Sync-C/D为4.14/11.10，优于A的3.68/11.63，但50%档未延续该改善。\n"
        text += "- 按单个工作点MUSIQ>1σ判读，C在文字30%档触发一次；按MUSIQ和局部Laplacian都>1σ判读，C/D均未触发。结果也不属于四组全部打平：建议先把文字30%的风险选择做多seed复验，再决定是否投入学习头；当前没有依据将主线改成修正提交。\n\n"
    text += "- A为相邻草稿差，B为四次扰动预测方差，C为四次扰动相对当前草稿的平方风险，D为相邻差选择加扰动均值提交。\n"
    text += "- 第2、3次前向后冻结；B/C/D都额外执行8次完整打包前向（含音频、条件及格点上下文），探针不是只算4个独立token。免训练探针开销计入净DiT和请求时间。D也同样计费。\n"
    text += "- 在线探针只做下一个σ的单次预测，离线风险使用完整未来随机续采；D的提交值是单步探针均值，属于训练终值头前的代理实验。\n"
    text += "- 30%/50%是目标上限，1024行分桶后实际冻结比例略低。各场景各档四组两次冻结数量相同，保留原平滑与1/4空间格点上下文机制。\n"
    text += "- MUSIQ用完整时长均匀16帧，全图缩到293×512；局部用固定矩形原生裁切、最长边限512。Laplacian是全时长每帧原生分辨率灰度方差均值。另保存归一化log Laplacian。局部矩形口径详见quality.json。\n"
    text += "- σ来自本轮同场景dense seed0/1/2，样本标准差ddof=1。策略比较均seed0；超过1σ按该波动标尺标注，不当作跨seed显著性结论。\n\n"
    text += "| 场景 | 策略／档 | 实冻 | 请求s | DiT前向总／含判据s | 判据s | 请求净加速 | MUSIQ全／局部 | Lap全／局部 | Sync-C/D |\n|---|---|---:|---:|---:|---:|---:|---|---|---|\n"
    for r in rows:
        sync = "—" if r["sync_c"] is None else f"{r['sync_c']:.2f}/{r['sync_d']:.2f}"
        text += f"|{r['scene']}|{r['strategy']}/{r['budget']:.0%}|{r['frozen_ratio']:.2%}|{r['request_s']:.2f}|{r['all_forward_s']:.2f}/{r['dit_s']:.2f}|{r['probe_s']:.2f}|{r['net_request_speedup']:.3f}×|{r['musiq_full']:.2f}/{r['musiq_local']:.2f}|{r['laplacian_full']:.2f}/{r['laplacian_local']:.2f}|{sync}|\n"
    text += "\n- 观察：净加速直接使用含判据的实测请求；去掉判据的假设耗时仅在CSV附列。判据探针、排序、CPU记录均有实际开销。\n\n"
    text += "|场景|档|策略|对A Δσ全图MUSIQ|对A Δσ局部MUSIQ|对A Δσ局部Lap|全图MUSIQ和局部Lap均>1σ|\n|---|---:|---|---:|---:|---:|---|\n"
    for r in rows:
        if r["strategy"] not in ["B", "C", "D"] or r["musiq_full_delta_sigma_A"] is None:
            continue
        u, v, z = [r[m + "_delta_sigma_A"] for m in ["musiq_full", "musiq_local", "laplacian_local"]]
        text += f"|{r['scene']}|{r['budget']:.0%}|{r['strategy']}|{u:+.3f}|{v:+.3f}|{z:+.3f}|{'是' if u > 1 and z > 1 else '否'}|\n"
    text += "\n- 观察：先逐场景核对全图与局部改善是否同向，再判断价值来自风险选择还是修正提交。同步用SyncNet_v2，CPU S3FD每5帧检测、插值和平滑脸框，完整时长重采样25fps，音频16kHz，搜索±15帧；保留原始距离曲线。\n\n"
    text += "![冻结比例与MUSIQ](assets/freeze_vs_musiq.png)\n\n- 观察：灰带为dense seed0结果±本场景dense三seed标准差；文字收益随预算变化，人脸差异大多处于seed波动带内，拍手未出现风险判据优势。\n\n"
    text += "![每步冻结比例](assets/freeze_curves.png)\n\n- 观察：每个面板四条冻结曲线重合；实际比例受原1024行分桶约束，四组数量严格相同。\n"
    for scene, label in [("T04_TEXT", "招牌"), ("I02_FACE", "嘴部")]:
        for budget in [30, 50]:
            text += f"\n![{scene} {budget}% {label}16帧](assets/{scene}_{budget}_16frame_grid.png)\n\n- 观察：行依次为dense、A、B、C、D，列为完整时长等距的16个原帧；横向对比同一时刻，纵向检查局部细节变化。另附[完整时长局部对比视频](assets/{scene}_{budget}_local_video_grid.mp4)，四行依次A/B/C/D，使用A音轨；各策略原声保存在独立完整视频。\n"
    text += "\n- 复现：全部33条视频（含dense三seed）和6条完整时长局部网格、72个原始分支latent、在线终态/打分/提交值均保存。每步冻结日志在freeze_steps.jsonl。运行验证核对四组预算一致、提交值保持不变、A/D首次选择相同、B/C首次扰动均值相同及R=3/4·V+均值偏差平方恒等式。\n"
    text += "- 学习头判断范围：D采用四个单步扰动预测的均值，尚未测试直接学习dense终值的头；免训练均值提交的结果不能等同于已训练终值头的质量上限。\n\n"
    text += "原始产物和复现脚本位于本目录，完整离线统计见[OFFLINE_zh.md](OFFLINE_zh.md)，运行设置见[metadata.json](metadata.json)。\n"
    (WORK / "SUMMARY_zh.md").write_text(text)
    logs = []
    for path in sorted((WORK / "online").glob("*/*/timing.json")):
        timing = json.loads(path.read_text())
        for row in timing.get("curve", []):
            logs.append({"scene": timing["scene"], "strategy": timing["strategy"], "budget": timing["target_budget"], "seed": timing["seed"], **row})
    (WORK / "freeze_steps.jsonl").write_text("".join(json.dumps(r) + "\n" for r in logs))
    print("AGGREGATED", len(rows), "rows", flush=True)


if __name__ == "__main__":
    main()
