"""Summarize the fixed VAE equivalence gate, worst cases and stacked requests."""

import csv
import hashlib
import importlib.util
import json
import secrets
import shutil
import statistics as stats
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
WORK = ROOT / "experiments/h3_progressive"
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(WORK / "eval"))
from paired_stats import paired_summary  # noqa: E402

METRICS = ["subject_consistency", "background_consistency", "musiq", "aesthetic", "laplacian_log_mean"]


def media_identity(path):
    import av

    with av.open(str(path)) as container:
        hashes = {stream.type: hashlib.sha256() for stream in container.streams}
        metadata = {stream.type: {"codec": stream.codec_context.name, "frames": stream.frames, "duration_s": float(stream.duration * stream.time_base)} for stream in container.streams}
        for packet in container.demux():
            if packet.size:
                hashes[packet.stream.type].update(bytes(packet))
    return {"metadata": metadata, "payload_sha256": {key: value.hexdigest() for key, value in hashes.items()}}


def build_review(quality):
    folder = OUT / "review"
    if (folder / "review_identity.json").exists():
        return
    ranked = sorted(quality, key=lambda row: row["lpips_decoded_256x448_16frames"], reverse=True)
    chosen = []
    for predicate in [lambda row: row["id"] == "T04_TEXT", lambda row: "FACE" in row["id"]]:
        chosen.append(next(row for row in ranked if predicate(row) and row not in chosen))
    chosen += [row for row in ranked if row not in chosen][:3]
    spec = importlib.util.spec_from_file_location("stage4_review", WORK / "stage4/build_review.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    template = module.TEMPLATE.replace(
        "48 对视频；同一冻结评测集 16 个输入 × 3 个随机种子，单卡 RTX 5090 生成，原请求前后边界资源检查通过。", "5 对视频，覆盖文字、人脸及自动指标最差样本。同一采样 latent 的两种解码路径，原声一致。"
    )
    template = template.replace('max="48"', 'max="5"')
    pairs = []
    key = []
    review_id = secrets.token_hex(8)
    for row in chosen:
        pair_id = secrets.token_hex(6)
        dst = folder / "videos" / pair_id
        dst.mkdir(parents=True)
        source = OUT / "replay" / row["source"] / row["id"] / f"seed_{row['seed']}"
        order = [("reference", source / "fp16.mp4"), ("candidate", source / "fp8.mp4")]
        secrets.SystemRandom().shuffle(order)
        for label, (role, path) in zip(["A", "B"], order):
            shutil.copyfile(path, dst / f"{label}.mp4")
            key.append({"review_id": review_id, "pair_id": pair_id, "label": label, "role": role, "source": row["source"], "id": row["id"], "seed": row["seed"]})
        pairs.append({"pair_id": pair_id, "a": f"videos/{pair_id}/A.mp4", "b": f"videos/{pair_id}/B.mp4"})
    markup = template.replace("__TITLE__", "解码审查").replace("__DATA__", json.dumps({"review_id": review_id, "pairs": pairs}))
    for marker, name in [("__QUALITY__", "quality"), ("__AUDIO__", "audio"), ("__SYNC__", "sync")]:
        markup = markup.replace(
            marker, "".join(f'<label class="choice"><input type="radio" name="{name}" value="{value}">{value} · {label}</label>' for value, label in [("G", "B 更好"), ("S", "接近"), ("B", "B 更差")])
        )
    (folder / "index.html").write_text(markup)
    (folder / "review_identity.json").write_text(json.dumps({"review_id": review_id, "n_pairs": 5, "anonymous": True, "gsb_filled": False}, indent=2) + "\n")
    keys = OUT / "review_keys"
    keys.mkdir(exist_ok=True)
    with (keys / "blind_key.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(key[0]))
        writer.writeheader()
        writer.writerows(key)


def main():
    pairs = [json.loads(path.read_text()) for path in sorted((OUT / "replay").glob("*/*/seed_*/pair.json"))]
    quality = [json.loads(path.read_text()) for path in sorted((OUT / "replay").glob("*/*/seed_*/quality.json"))]
    noise = json.loads((WORK / "stage1/noise_floor.json").read_text())["metrics"] + json.loads((WORK / "stage4/anti_noise.json").read_text())
    sigma = {row["metric"]: row["pooled_within_prompt_seed_std"] for row in noise}
    if quality:
        sample_rows = []
        for row in quality:
            flat = {key: row[key] for key in ["source", "id", "seed", "task", "psnr_uint8", "lpips_decoded_256x448_16frames", "laplacian_delta"]}
            flat["categories"] = ",".join(row["categories"])
            for metric in METRICS:
                delta = row["metrics"]["fp8"][metric] - row["metrics"]["fp16"][metric]
                flat[metric + "_delta"] = delta
                flat[metric + "_delta_sigma"] = delta / sigma[metric]
            sample_rows.append(flat)
        with (OUT / "per_sample_quality.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(sample_rows[0]))
            writer.writeheader()
            writer.writerows(sample_rows)
    statistics = []
    for source in ["HHHH", "HH"]:
        rows = [row for row in quality if row["source"] == source]
        categories = ["all"] + sorted({category for row in rows for category in row["categories"]}) + ["t2av", "i2av", "fl2av"]
        for category in categories:
            subset = [row for row in rows if category == "all" or category in row["categories"] or category == row["task"]]
            for metric in METRICS:
                a = [row["metrics"]["fp16"] for row in subset]
                b = [row["metrics"]["fp8"] for row in subset]
                result = {"source": source, "category": category, **paired_summary(a, b, metric)}
                if result["n_pairs"] and sigma.get(metric):
                    result.update(mean_delta_sigma=result["mean_delta_candidate_minus_baseline"] / sigma[metric], ci95_sigma=[value / sigma[metric] for value in result["ci95"]])
                    result["equivalent_pm025sigma"] = result["ci95_sigma"][0] >= -0.25 and result["ci95_sigma"][1] <= 0.25
                statistics.append(result)
    complete = len(pairs) == len(quality) == 96 and all(sum(row["source"] == source for row in quality) == 48 for source in ["HHHH", "HH"])
    worst_psnr = min((row["psnr_uint8"] for row in pairs), default=None)
    overall = [row for row in statistics if row["category"] == "all"]
    automatic_pass = complete and worst_psnr >= 45 and len(overall) == 10 and all(row.get("equivalent_pm025sigma") for row in overall)
    replay_resource_checks = []
    for source in ["HHHH", "HH"]:
        resource_path = OUT / f"resources_replay_{source}.json"
        cleanup_path = OUT / f"cleanup_replay_{source}.json"
        resources = json.loads(resource_path.read_text()) if resource_path.exists() else {}
        cleanup = json.loads(cleanup_path.read_text()) if cleanup_path.exists() else {}
        replay_resource_checks.append({"source": source, "accepted": resources.get("resources_clear") is True and cleanup.get("task_returncode") == 0 and cleanup.get("task_process_exited") is True})
    verdict = "可选，画质统计通过，系统与人工验收待核" if automatic_pass else "不通过" if complete else "可选，验收未完整"
    gate = {
        "n_replay_pairs": len(pairs),
        "n_quality_pairs": len(quality),
        "complete": complete,
        "worst_psnr_db": worst_psnr,
        "min_required_psnr_db": 45,
        "automatic_quality_pass": automatic_pass,
        "classification": verdict,
        "manual_GSB_received": False,
        "production_default_changed": False,
        "replay_resources": replay_resource_checks,
    }
    (OUT / "quality_gate.json").write_text(json.dumps(gate, ensure_ascii=False, indent=2) + "\n")
    (OUT / "quality_paired.json").write_text(json.dumps(statistics, indent=2) + "\n")
    with (OUT / "quality_paired.csv").open("w", newline="") as handle:
        fields = sorted({key for row in statistics for key in row})
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: json.dumps(value) if isinstance(value, (list, dict)) else value for key, value in row.items()} for row in statistics)
    ranked = sorted(quality, key=lambda row: row["lpips_decoded_256x448_16frames"], reverse=True)
    category_worst = {}
    for row in ranked:
        for category in row["categories"]:
            category_worst.setdefault(category, row)
    (OUT / "worst_cases.json").write_text(json.dumps({"by_lpips": ranked[:12], "by_psnr": sorted(pairs, key=lambda row: row["psnr_uint8"])[:12], "by_category": category_worst}, indent=2) + "\n")
    psnr_label = f"{worst_psnr:.2f}" if worst_psnr is not None else "待测"
    text = f"# VAE 解码验收与系统叠加\n\n当前分类为 **{verdict}**。已完成 {len(pairs)}/96 对解码及 {len(quality)}/96 对完整画质指标；最差 PSNR 为 {psnr_label} dB。\n"
    if quality:
        distances = [row["lpips_decoded_256x448_16frames"] for row in quality]
        text += f"LPIPS 范围为 {min(distances):.6f}–{max(distances):.6f}。"
        if automatic_pass:
            text += "HHHH 与 HH 两组的四项画质和 Laplacian 共 10 个成对 CI 均落入 ±0.25σ，核心 FP8 通过预定自动画质门。"
        text += "\n"
    text += "\n## 核心 FP8 的画质影响\n\n| 采样路径 | 指标 | 配对数 | 均差 / σ | 95% CI / σ | ±0.25σ 等价 |\n|---|---|---:|---:|---|---|\n"
    for row in overall:
        if not row.get("n_pairs"):
            continue
        ci = row["ci95_sigma"]
        text += f"| {row['source']} | {row['metric']} | {row['n_pairs']} | {row['mean_delta_sigma']:.4f} | [{ci[0]:.4f},{ci[1]:.4f}] | {row['equivalent_pm025sigma']} |\n"
    text += "\n评测口径：冻结 16 个 prompt × 3 个 seed，两条采样路径分别成对比较；PSNR 与 Laplacian 使用全部原生 RGB 帧，LPIPS 使用 16 个区间中心帧、256×448。四项画质沿用既有模型与采样，10k 成对 bootstrap。逐类别及最差样本见 CSV/JSON。\n"
    if complete:
        build_review(quality)
        text += "\n5 对盲测位于 review/index.html，覆盖文字、人脸和最差 LPIPS 样本；密钥单独保存。\n"
    text += "\n## 请求速度与显存\n\n| GPU | 步数 | FP16 / s | FP8 / s | FP8+流式 / s | 组合加速 | 峰值 / GiB |\n|---|---|---:|---:|---:|---:|---|\n"
    stacked = []
    system_checks = []
    media_checks = []
    accepted_batch_labels = {1: "requests_sp1", 2: "requests_sp2_case_local"}
    for path in sorted(OUT.glob("requests_sp*/report.json")):
        rows = json.loads(path.read_text())
        resource_path = OUT / f"resources_{path.parent.name}.json"
        cleanup_path = OUT / f"cleanup_{path.parent.name}.json"
        resource = json.loads(resource_path.read_text()) if resource_path.exists() else {}
        cleanup = json.loads(cleanup_path.read_text()) if cleanup_path.exists() else {}
        sp = rows[0]["sp"] if rows else None
        designated = path.parent.name == accepted_batch_labels.get(sp)
        accepted = designated and resource.get("resources_clear") is True and cleanup.get("task_returncode") == 0 and cleanup.get("task_process_exited") is True
        valid_streams = [row for row in rows if row["mode"] == "fp8_stream"]
        numerical_ok = len(valid_streams) == 6 and all(row["stream_validation"]["equal_float"] and row["stream_validation"]["max_uint8_abs_diff"] == 0 for row in valid_streams)
        system_checks.append(
            {
                "batch": path.parent.name,
                "sp": sp,
                "designated_for_acceptance": designated,
                "resources_accepted": accepted,
                "all_request_rows_complete": len(rows) == 18,
                "stream_numerical_ok": numerical_ok,
            }
        )
        for row in rows:
            row["performance_accepted"] = accepted
            stacked.append(row)
            if row["mode"] == "fp8_stream":
                for repeat in range(row["n_requests"]):
                    relative = Path(row["steps"]) / row["id"] / f"measured_{repeat}.mp4"
                    serial = media_identity(path.parent / "fp8" / relative)
                    stream = media_identity(path.parent / "fp8_stream" / relative)
                    media_checks.append({"batch": path.parent.name, "steps": row["steps"], "id": row["id"], "repeat": repeat, "encoded_av_equal": serial == stream, "serial": serial, "stream": stream})
    speed_rows = []
    for row in stacked:
        memory = [max(request["ranks"][rank]["peak_gib"] for request in row["requests"]) for rank in range(row["sp"])]
        speed_rows.append({key: row[key] for key in ["sp", "steps", "id", "mode", "n_requests", "median_wall_s", "performance_accepted"]} | {"peak_gib_each_rank": memory})
    with (OUT / "speed_summary.csv").open("w", newline="") as handle:
        fields = ["sp", "steps", "id", "mode", "n_requests", "median_wall_s", "performance_accepted", "peak_gib_each_rank"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: json.dumps(value) if isinstance(value, list) else value for key, value in row.items()} for row in speed_rows)
    for sp in [1, 2]:
        for steps in ["HHHH", "HH"]:
            rows = {row["mode"]: row for row in speed_rows if row["sp"] == sp and row["steps"] == steps and row["id"] == "T01_P1" and row["performance_accepted"]}
            if set(rows) != {"fp16", "fp8", "fp8_stream"}:
                continue
            a, b, c = (rows[mode]["median_wall_s"] for mode in ["fp16", "fp8", "fp8_stream"])
            memory = rows["fp8_stream"]["peak_gib_each_rank"]
            text += f"| {sp} | {steps} | {a:.3f} | {b:.3f} | {c:.3f} | {a / c:.3f}× | " + ", ".join(f"{value:.2f}" for value in memory) + " |\n"
    text += "\n速度口径：P1 seed0 每配置预热后 3 次完整请求取中位，I01/F01 两种步数各 1 次，全部有效逐条速度与各 rank 峰值见 speed_summary.csv。完整 wall 含 DiT、AV 解码、编码保存，多 rank 取完成时间最大值；资源失败的批次只保留原始数据，不进入上表。\n"
    (OUT / "stacked_validation.json").write_text(json.dumps({"system": system_checks, "media": media_checks}, indent=2) + "\n")
    if system_checks:
        text += "\n各 rank 的完成耗时与原始峰值保存在请求 JSON；流式对同精度串行的全帧数值及编码 AV 载荷见 stacked_validation.json。\n"
    if media_checks:
        for label in accepted_batch_labels.values():
            checked = [row for row in media_checks if row["batch"] == label]
            text += f"{label} 已核 {len(checked)} 组编码 AV 载荷，全部相等={bool(checked) and all(row['encoded_av_equal'] for row in checked)}。\n"
    non_dit = []
    for row in stacked:
        if row["sp"] != 1 or row["mode"] != "fp8_stream" or row["steps"] != "HH" or row["id"] != "T01_P1":
            continue
        fields = {
            "文本/条件编码": lambda request: sum(request["ranks"][0]["profiles"].get("Run Input Encoder", [])),
            "音频 VAE": lambda request: sum(request["ranks"][0]["profiles"].get("Run Audio VAE Decoder", [])),
            "视频流水（含解码/拷贝/编码）": lambda request: request["ranks"][0]["stream_timings"].get("stream_decode_postprocess_encode_s"),
            "编码/mux线程活跃wall": lambda request: request["ranks"][0]["stream_timings"].get("encode_mux_active_host_wall_s"),
            "uint8/D2H（含等待GPU）": lambda request: request["ranks"][0]["stream_timings"].get("uint8_d2h_host_s"),
            "解码CPU提交wall": lambda request: request["ranks"][0]["stream_timings"].get("decoder_producer_host_submission_s"),
        }
        for name, getter in fields.items():
            values = [getter(request) for request in row["requests"]]
            if all(value is not None for value in values):
                non_dit.append({"component": name, "median_s": stats.median(values), "n_requests": len(values)})
    if non_dit:
        text += "\n## 两步单卡的非 DiT 开销\n\n| 分项 | 中位 / s |\n|---|---:|\n"
        for row in non_dit:
            text += f"| {row['component']} | {row['median_s']:.4f} |\n"
        text += "\n文本与音频 VAE 沿用同步 profiler region；视频流水与编码线程有重叠。D2H 计时包含等待前序 GPU，producer 只反映 CPU 提交，不能相加当作纯 kernel 时间。文件 mux/写盘包含在编码线程，Python 调度尚未与 GPU 等待完全分离；本阶段据实记录，不扩展优化。\n"
    (OUT / "non_dit_breakdown.json").write_text(json.dumps(non_dit, ensure_ascii=False, indent=2) + "\n")
    accepted_system = [row for row in system_checks if row["designated_for_acceptance"]]
    accepted_media = [row for row in media_checks if row["batch"] in accepted_batch_labels.values()]
    system_pass = (
        {row["sp"] for row in accepted_system} == {1, 2}
        and all(row["resources_accepted"] and row["all_request_rows_complete"] and row["stream_numerical_ok"] for row in accepted_system)
        and len(accepted_media) == 20
        and all(row["encoded_av_equal"] for row in accepted_media)
    )
    gate["system_acceptance_pass"] = system_pass
    gate["system_acceptance_scope"] = "SP1 mode-major and SP2 adjacent same-case paired requests; mixed-request SP2 state regression remains unresolved"
    gate["mixed_request_SP2_regression_resolved"] = False
    if automatic_pass and system_pass and all(row["accepted"] for row in replay_resource_checks):
        gate["classification"] = "可选，自动画质与指定系统对照通过，混合请求及人工审查待核"
    (OUT / "quality_gate.json").write_text(json.dumps(gate, ensure_ascii=False, indent=2) + "\n")
    text = text.replace(f"当前分类为 **{verdict}**", f"当前分类为 **{gate['classification']}**")
    text += "\n## 局限与待验证\n\n人工 GSB、CLAP、DeSync 和身份指标尚缺。FP8 量化差异与流式调度等值分别判断，默认配置保留。\n"
    text += "\nSP2 最终批按同一输入和步数相邻运行 FP16→FP8→FP8+流式，各自独立预热，再更换输入。原先先跑完所有 FP16 再切 FP8 的顺序在采样 latent 回归中失败；相邻配对对照不代表混合请求状态问题已解决。保留原全局 tile 归属会减少时间并行度，流式相对 FP8 单独开启的收益按实测判断。\n"
    hardware_path = OUT / "sp2_hardware_block.json"
    if hardware_path.exists():
        text += "\nSP2 首轮及 retry2 均在 FP8 四步 P1 保存后停止推进，速度全部不采纳。retry2 的 SIGUSR1 栈显示 rank0 已在异常收尾的 destroy_process_group，rank1 在下一次请求的 barrier；原始异常被非对称收尾遮住。新诊断先记录异常及回归冲突，并让两 rank 一致退出。进程退出后的 GPU1 无 PID/100% 状态已通过新 CUDA context 同步探针恢复，双 rank collective 探针通过；这不代表完整 SP2 叠加通过。原始日志、硬件状态及失败记录保留在 sp2_hardware_block.json、abnormal_runs.md。\n"
    conflict = OUT / "requests_sp2_diagnostic/stream_numerical_conflict.json"
    if conflict.exists():
        failure = json.loads(conflict.read_text())
        text += f"\nP1 子集诊断的 FP16/FP8 两步及四步 latent 全部精确等值；其旧版 SP2 FP8+stream 四步 warmup 与原生同精度 RGB 不等，最大 uint8 差 {failure['max_uint8_abs_diff']}，该批速度不采纳。\n"
    fixed_probe = OUT / "sp2_decode_probe_fixed/stream_probe.json"
    if fixed_probe.exists():
        probe = json.loads(fixed_probe.read_text())
        passed = all(row["float_equal"] and row["uint8_max"] == 0 for row in probe["chunks"])
        text += f"\n冻结 P1 的修后 SP2 VAE 回放已保留原生全局 tile 执行 rank，15 个 chunk、243 帧全 float/uint8 精确等值={passed}。旧逐 clip 重分配改变执行 rank；同输入和已核权重的跨 rank decoder 输出不同，保留归属恢复等值。完整请求正式批次另行验收，详见 SP2_DIAGNOSIS.md。\n"
    text += "\n## 复现与产物\n\nreplay.py 生成固定 latent 解码对；evaluate.py 支持 CPU 分片；stacked_requests.py 运行完整请求，streaming.py 提供任务内单/双卡因果流式接线。完整逐条结果在 replay/、quality_paired.csv、worst_cases.json，预先门槛见 preregister.md。\n"
    (OUT / "REPORT.md").write_text(text)
    print("VAE_GATE", gate)


if __name__ == "__main__":
    main()
