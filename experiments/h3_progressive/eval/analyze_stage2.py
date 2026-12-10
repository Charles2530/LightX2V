"""Consume official trace facts for the low/high real H3 scopes."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / "experiments/h3_progressive"
sys.path.insert(0, str(ROOT))
from tools.profile.parallel_report import collective_facts
from tools.profile.trace_report import CPU_CATEGORIES, _inside, _kernel_family, analyze, associate, intervals, read_trace, union_us


def analyze_step(trace, step, stage):
    facts = analyze(trace, scope=f"h3.step_{step}.{stage}")
    if not facts["devices"]:
        return {"step": step, "stage": stage, "coverage_missing": "No correlated GPU events for this scope; not zero GPU cost", "devices": {}, "official_facts": facts}
    events = trace["traceEvents"]
    selected = {i for row in facts["gpu_groups"] for i in row["event_indices"]}
    communication, comm_ids, missing = collective_facts(events, selected)
    scope_event = events[facts["scope"]["event_index"]]
    cpu = {i for i, e in enumerate(events) if e.get("ph") == "X" and e.get("cat") in CPU_CATEGORIES and _inside(e, scope_event)}
    links, _ = associate(events)
    sparse_scopes = [events[i] for i in cpu if events[i].get("name") == "lightx2v::dynamic_sparse_sage2"]
    categories = {k: [] for k in ["weight_h2d", "other_copy", "gemm", "sage2_attention", "sla_routing", "communication", "pointwise_norm", "other_kernel"]}
    for i in selected:
        event = events[i]
        name = event.get("name", "").lower()
        native = {events[j].get("name", "") for j in links[i] if events[j].get("cat") == "cpu_op"}
        if i in comm_ids:
            category = "communication"
        elif event["cat"] == "gpu_memcpy":
            category = "weight_h2d" if "htod" in name or "h2d" in name else "other_copy"
        elif event["cat"] == "gpu_memset":
            category = "pointwise_norm"
        else:
            family = _kernel_family(event["name"], native)
            routed = any(_inside(events[j], owner) for j in links[i] for owner in sparse_scopes)
            if family == "gemm":
                category = "sla_routing" if routed else "gemm"
            elif family == "attention":
                category = "sage2_attention"
            elif routed:
                category = "sla_routing"
            elif family == "auxiliary":
                category = "pointwise_norm"
            else:
                category = "other_kernel"
        categories[category].append(i)
    values = {}
    for device, total in facts["devices"].items():
        local = {i for i in selected if str(events[i].get("args", {}).get("device", "unknown")) == device}
        times = {name: union_us(intervals([events[i] for i in local & set(ids)])) / 1000 for name, ids in categories.items()}
        times.update(gpu_span_ms=total["span_ms"], gpu_activity_union_ms=total["activity_union_ms"], visible_gpu_gap_ms=total["observed_gap_ms"])
        kernel_ids = {i for i in local if events[i]["cat"] == "kernel"}
        h2d_ids = local & set(categories["weight_h2d"])
        kernel_ms = union_us(intervals([events[i] for i in kernel_ids])) / 1000
        combined_ms = union_us(intervals([events[i] for i in kernel_ids | h2d_ids])) / 1000
        times["h2d_kernel_overlap_ms"] = max(0.0, kernel_ms + times["weight_h2d"] - combined_ms)
        times["category_sum_ms_not_additive"] = sum(v for k, v in times.items() if k in categories)
        values[device] = times
    copies = [events[i] for i in categories["weight_h2d"]]
    # Keep native memcpy byte counters only when the trace actually has one.
    byte_values = [e.get("args", {}).get("bytes") for e in copies]
    return {
        "step": step,
        "stage": stage,
        "devices": values,
        "communication": communication,
        "communication_binding_gaps": missing,
        "h2d_event_count": len(copies),
        "h2d_bytes": sum(byte_values) if byte_values and all(isinstance(x, (int, float)) for x in byte_values) else None,
        "official_facts": facts,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("capture", type=Path, nargs="+")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for directory in args.capture:
        for rank_path in sorted(directory.glob("rank_*")):
            session = json.loads((rank_path / "session.json").read_text())
            if session["status"] != "complete" or session["captured"] != 1:
                raise ValueError(rank_path)
            trace = read_trace(rank_path / session["trace_files"][0])
            rank = session["metadata"]["rank"]
            world = len(session["metadata"]["sp_ranks"])
            modes = [(0, "low")] if "step_0_low" in str(rank_path) else [(2, "high")] if "step_2_high" in str(rank_path) else [(0, "low"), (2, "high")]
            for step, stage in modes:
                result = analyze_step(trace, step, stage)
                result.update(rank=rank, sp=world, record_shapes=session["record_shapes"], trace=str(rank_path / session["trace_files"][0]), capture=str(directory))
                rows.append(result)
    (args.output / "breakdown_facts.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n")
    s = """# H3 低网格固定成本剖析

真实 P1 seed0、LLHH050、243 帧、1344×768、FP8+90% Sage2+LightVAE；每种 SP 配置在同一模型进程先完整预热；原整段用 profiler warmup+active，单步补采用初始化 session 后独立 active。只分析低阶段第 1 步与高阶段第 3 步。诊断时间含 profiler 扰动，不能代替正式 CUDA event 请求计时。

资源协议为用户指定的请求前后各一次驱动查询；逐 capture 的 boundary 判定见 request_0.json 或 request_1.json，不声称连续独占。

| 阶段 | 组成部分 | SP | rank | GPU 覆盖 / ms |
|---|---|---:|---:|---:|
"""
    labels = {
        "gemm": "GEMM（SLA路由外）",
        "sage2_attention": "注意力主体",
        "sla_routing": "SLA 路由／辅助",
        "weight_h2d": "H2D 拷贝",
        "other_copy": "其他拷贝",
        "communication": "collective 通信",
        "pointwise_norm": "逐元素／norm／布局／填充",
        "other_kernel": "其他／未识别 kernel",
        "visible_gpu_gap_ms": "可见 GPU 空隙",
        "gpu_span_ms": "GPU 首末跨度",
        "gpu_activity_union_ms": "GPU 活动并集",
        "h2d_kernel_overlap_ms": "H2D/计算重叠（不加总）",
    }
    for row in rows:
        for device, times in row["devices"].items():
            for key, label in labels.items():
                s += f"| {row['stage']} | {label} | {row['sp']} | {row['rank']} | {times[key]:.3f} |\n"
    s += """
各类覆盖可重叠，不能相加得到总步时延。可见空隙只描述本 trace 的 GPU 无可见活动区间；CPU 同步时间与 GPU 空隙不能直接相加。`weight_h2d` 先按拷贝方向归类，实际是否全为权重还需核 native 调用链与字节数。

## 主体计算记录的边界

| 主体 / kernel | 输入 shape | 计算量 GFLOPs | GPU覆盖 ms | 计算效率 TFLOPS | 名义峰值比例 | 计算 / 累加精度 |
|---|---|---:|---:|---:|---:|---|
| FP8 GEMM 与稀疏注意力 | 见逐调用 trace；本次无计算量联合统计 | — | 见上表 | — | — | GEMM 配置 fp8-f16-accum；具体 kernel 以 facts 为准 |

本轮未采实际稀疏选区 FLOPs，不从另一进程或理论形状补造每次计算量。shape 记录仅作诊断；未统计部分明确保留缺口。

## 通信和同步证据

逐次 collective 的组、次数、输入输出字节和 GPU 事件关联保留在 breakdown_facts.json。字节未知时不从名称或相近形状猜测。每 rank 分别报告，不把双卡耗时相加；逻辑通信吞吐不等于物理 PCIe 带宽。`official_facts.gap_diagnostics` 保留 CPU 同步与 GPU 空隙的交集及调用者。

## 解释与下一步

先比较低/高阶段不随 token 数缩小的 H2D、通信和 launch 空隙，再选择单项优化。当前报告不等同于默认配置更新，不自动扩大静态常驻或批准非零数值差异。任何功能优化后必须重新做 HHHH 最终 latent 一致性检查。
"""
    tb = WORK / "stage2/tensorboard_verified.json"
    if tb.exists():
        entry = json.loads(tb.read_text())
        s += (
            "\n## 原始时间线入口\n\n统一 TensorBoard logdir 为 `experiments/h3_progressive/stage2/tensorboard_entry`。现有单卡低/高 trace 已由 torch-tb-profiler 解析；短时本地 HTTP 和 profiler runs 接口读回验证成功，随后服务已停止。未宣称外部浏览器或 IDE 已打开。启动命令如下。\n\n```bash\n"
            + entry["command"]
            + "\n```\n"
        )
    s += "\n## 采集异常说明\n\n表中仅显示有GPU关联事件的范围。原单卡整段采集的high范围无GPU事件，已明确排除，不写成零耗时；单卡high使用单步补采。为控制事件量，补采显式完整模型预热后采用单step active，PyTorch会提示没有profiler scheduler warmup，诊断耗时可能受扰动。第一轮profiler无GPU事件已用独立小张量复现，初始化session不作为模型数据。完整命令、异常退出与切换理由见stage2/capture_limits.md。\n"
    (WORK / "breakdown.md").write_text(s)
    print("Analyzed", len(rows), "step/rank captures")


if __name__ == "__main__":
    main()
