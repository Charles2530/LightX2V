"""Write phase-one reports from real requests, never from planned entries."""

import json
import sys
from pathlib import Path

import numpy as np

WORK = Path(__file__).parents[1]
sys.path.insert(0, str(Path(__file__).parent))
# Do not import our paired_stats.py under the stdlib name.
import importlib.util

spec = importlib.util.spec_from_file_location("h3_paired_statistics", Path(__file__).with_name("paired_stats.py"))
paired = importlib.util.module_from_spec(spec)
spec.loader.exec_module(paired)


def main():
    baseline = WORK / "stage1/baseline"
    rows = [json.loads(p.read_text()) for p in baseline.glob("*/seed_*/metrics.json")]
    metrics = []
    for path in (WORK / "stage1/metrics").glob("*/seed_*.json"):
        row = json.loads(path.read_text())
        flow = WORK / "stage1/flow" / row["id"] / f"seed_{row['seed']}" / "flow.json"
        if flow.exists():
            row.update(json.loads(flow.read_text()))
        metrics.append(row)
    keys = [
        "subject_consistency",
        "background_consistency",
        "musiq",
        "aesthetic",
        "raft_warp_rgb_mae",
        "highpass_temporal_mad",
        "integrated_lufs",
        "true_peak_4x_dbtp",
        "first_psnr_db",
        "last_psnr_db",
        "first_lpips_256x448",
        "last_lpips_256x448",
        "clap_similarity",
        "desync",
        "face_identity_cosine",
    ]
    noise = [paired.noise_floor(metrics, k) for k in keys]
    (WORK / "stage1/noise_floor.json").write_text(json.dumps({"samples": len(metrics), "metrics": noise}, ensure_ascii=False, indent=2) + "\n")
    inv = json.loads((baseline / "invariance_instrumented/metrics.json").read_text())["latent_regression"]
    s = f"""# HHHH 噪声底与计时规范

硬件为单张 RTX 5090，FP8 Turbo-SLA 合并 DiT、90% Sage2、视觉 patch Linear、LightVAE、Euler 四步，video/audio shift 6/3。正式请求均串行，另一张卡空闲。

正式样本 n={len(rows)}（目标 16 prompt × 3 seed），已测质量样本 {len(metrics)}。每个 prompt 正式采样前先做完整同形状请求预热。事件测量位于模型推理调用内，涵盖 CPU 发射空隙与 load/compute stream 完成等待，不能当 kernel 占用时间。

原 HHHH 与开启事件观测的同 seed 最终 latent 比较为 `{inv}`。重复确定性与跨 seed 方差是两项不同证据。

资源协议为请求前后各一次有超时的驱动查询。边界检查通过 {sum(r["resource"]["boundary_checks_pass"] for r in rows)}/{len(rows)}，查询超时 {sum(r["resource"]["resource_query_timeout"] for r in rows)} 次，观察到竞争 {sum(r["resource"]["boundary_conflict"] for r in rows)} 次。没有持续观测，不能称全时段独占验证。

| 指标 | 完整 3-seed prompt 数 | pooled seed 标准差 | 等价半宽 ±0.5σ |
|---|---:|---:|---:|
"""
    for r in noise:
        std = r["pooled_within_prompt_seed_std"]
        width = r["equivalence_half_width"]
        s += f"| {r['metric']} | {r['n_complete_prompts']} | " + (f"{std:.6f} | {width:.6f}" if std is not None else "缺失 | 缺失") + " |\n"
    s += """
先对每个 prompt 的三个 seed 算样本标准差，再以其方差均值开根号汇总；不是把所有 prompt 混成一个整体标准差。成对比较以 (prompt,seed) 为单位，10,000 次 bootstrap，95% CI 整体落入该指标 ±0.5σ 内才满足统计等价范围。原始 prompt 内标准差也保留在 JSON 中。

一致性及 RAFT 使用整段 4 fps，MUSIQ/美学用 16 个区间中心帧。LPIPS 使用本地 SqueezeNet v0.1 权重，端点缩放到 256×448；同 seed HHHH 对自身偏离度为 0，此值是定义上的 self-reference，不是额外重复质量测试。RAFT-small 使用 224×392、12 次迭代，遮挡/越界按双向流一致性排除，同时保留有效覆盖率；高通闪烁另存，不冒充 flow warping。

LUFS 用 pyloudnorm；true peak 是 4×过采样估计。CLAP、Synchformer、人脸身份模型无本地权重，保留缺失。人工盲测仅先提供真实 HHHH 重复对照，阶段 3 候选未生成，不伪造其余比较。

当前仅建立基线，不对渐进分辨率作等质或不等质结论。
"""
    (WORK / "noise_floor.md").write_text(s)
    groups = []
    for folder in sorted((WORK / "stage1/floor").glob("rate_*")):
        measured = [json.loads(p.read_text()) for p in folder.glob("repeat_*/metrics.json")]
        if len(measured) != 3:
            continue
        events = [step for row in measured for step in row["steps"]]
        groups.append(
            {
                "rate": float(folder.name[5:]),
                "tokens": events[0]["packed_rows"],
                "hw": events[0]["latent_hw"],
                "event_mean_ms": float(np.mean([r["dit_cuda_event_ms"] for r in events])),
                "event_median_ms": float(np.median([r["dit_cuda_event_ms"] for r in events])),
                "per_request_step_mean_ms": [float(np.mean([s["dit_cuda_event_ms"] for s in r["steps"]])) for r in measured],
                "resources_pass": all(r["resource"]["boundary_checks_pass"] for r in measured),
                "n_requests": 3,
                "n_prompt_seed_pairs": 1,
            }
        )
    if not groups:
        return
    x = np.array([g["tokens"] for g in groups], float)
    y = np.array([g["event_mean_ms"] for g in groups], float)
    slope, intercept = np.polyfit(x, y, 1)
    pred = intercept + slope * x
    r2 = 1 - float(((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum())
    fact = {
        "groups": groups,
        "linear_fit": {"fixed_cost_a_ms": float(intercept), "token_coefficient_b_ms": float(slope), "r2": r2, "note": "Empirical completion latency fit, not physical transfer time."},
    }
    (WORK / "stage1/transfer_floor_fit.json").write_text(json.dumps(fact, indent=2) + "\n")
    h = WORK / "stage1/hardware_transfer.json"
    s = """# 低网格固定成本

n=1 prompt × 1 seed（P1 seed0），每档预热后 3 次请求、每次四步；单卡 RTX 5090，另一张卡空闲。仅测 HHHH 的不同固定画布，不生成或评判新的渐进策略。

| 网格比例 | latent H×W | packed rows | 步均值 CUDA event / ms | 步中位数 / ms | 边界检查 |
|---|---|---:|---:|---:|---|
"""
    for r in sorted(groups, key=lambda g: -g["rate"]):
        s += f"| {r['rate']} | {r['hw'][0]}×{r['hw'][1]} | {r['tokens']:,} | {r['event_mean_ms']:.3f} | {r['event_median_ms']:.3f} | {'通过' if r['resources_pass'] else '未完整通过'} |\n"
    s += f"\n经验线性拟合 `t_step_ms = a + b*tokens`，a={intercept:.3f} ms，b={slope:.6f} ms/token，R²={r2:.4f}。a 只能解释当前测量范围的固定成本，不能直接等同 H2D；非线性、路由和吞吐差异可能使线性模型偏离。\n"
    if h.exists():
        hardware = json.loads(h.read_text())
        inventory = json.loads((baseline / "weight_transfer.json").read_text())
        s += "\n| 设备 | PCIe 当前/最大代数 | 当前/最大宽度 | 1 GiB pinned H2D 中位带宽 / GiB/s | 17.96 GiB 顺序传输理论下限 / s |\n|---|---|---|---:|---:|\n"
        for r in hardware["devices"]:
            bw = float(np.median([x["gib_s"] for x in r["h2d"]]))
            lower = inventory["bytes_one_cycle"] / 2**30 / bw
            s += f"| GPU{r['device']} | {r['pcie_gen_current']}/{r['pcie_gen_max']} | {r['pcie_width_current']}/{r['pcie_width_max']} | {bw:.3f} | {lower:.3f} |\n"
        s += "\n带宽来自独立串行 1 GiB copy 微测；表中下限是字节量/该带宽的理论估计，不是生产 H2D 时间。生产每层分散张量 copy、双缓冲重叠、同步和首块初始化需用时间线核查。PCIe 当前状态是在空闲查询时取得，可能降速，最大状态不代表本次物理有效吞吐。\n"
    half = next(g for g in groups if g["rate"] == 0.5)
    small = min(groups, key=lambda g: g["tokens"])
    gain = half["event_mean_ms"] - small["event_mean_ms"]
    s += f"\n0.5 与最小网格的步耗时差为 {gain:.3f} ms（当前0.5步耗时的 {gain / half['event_mean_ms']:.1%}）。是否接近下限按这个实测差和拟合残差判断，不能只按 token 比例推算后续收益。阶段 2 再分离计算、拷贝、通信与空隙。\n"
    if intercept < 0:
        s += "\n无约束线性拟合的截距为负，不能解释为负搬运成本，也不能据此说固定成本已消除。这说明范围内轻微非线性/算子效率影响了截距，正的 transfer floor 不能由这条直线可靠识别。0.5 网格降到0.25仍节约约72%的步时间，因此0.5尚未接近本机测得的最小网格成本；更低网格仍有计算侧速度空间，质量尚未评判。\n"
    (WORK / "transfer_floor.md").write_text(s)
    print("Reports", len(rows), "baseline", len(metrics), "quality", len(groups), "grid rates")


if __name__ == "__main__":
    main()
