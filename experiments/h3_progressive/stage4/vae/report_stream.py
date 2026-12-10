"""Verify encoded streams and report the exact scope of streaming evidence."""

import hashlib
import json
from pathlib import Path

import av

WORK = Path(__file__).resolve().parents[2]
S = WORK / "stage4/vae"
OUT = S / "stream_followup"


def media_identity(path):
    with av.open(str(path)) as container:
        metadata = {stream.type: {"codec": stream.codec_context.name, "duration_s": float(stream.duration * stream.time_base), "frames": stream.frames} for stream in container.streams}
        digests = {stream.type: hashlib.sha256() for stream in container.streams}
        for packet in container.demux():
            if packet.size:
                digests[packet.stream.type].update(bytes(packet))
    return {"metadata": metadata, "payload_sha256": {key: digest.hexdigest() for key, digest in digests.items()}}


text = "# VAE流式解码与x264编码重叠\n\n单卡RTX5090，冻结7prompt×seed0的HH最终latent。逐clip沿用原生空间stitch、token_overlap2、frame_overlap5和尾帧裁切，完成的chunk经uint8/D2H后交给独立CPU编码线程，队列上限2。生产默认未启用。\n"
audit = []
for report in sorted(OUT.glob("*/report.json")):
    rows = json.loads(report.read_text())
    text += f"\n## {report.parent.name}解码到保存回放\n\n每路径完整预热、3次交替测量；包含video decode、uint8/D2H、x264与音频mux，不含DiT、audio decode。PSNR=∞、LPIPS=0来自全部RGB完全一致，不是借助低分辨率采样估计。FP8时只相对同精度串行路径等价，不消除量化差异。\n\n| 输入 | 帧数 | 串行 / s | 流式 / s | 加速 | float RGB相等 |\n|---|---:|---:|---:|---:|---|\n"
    for row in rows:
        assert row["equal_float"] and row["max_uint8_abs_diff"] == 0
        for repeat in range(3):
            baseline = media_identity(report.parent / row["id"] / f"serial_{repeat}.mp4")
            stream = media_identity(report.parent / row["id"] / f"stream_{repeat}.mp4")
            assert baseline == stream, (row["id"], repeat)
            assert baseline["metadata"]["video"]["frames"] == row["num_frames"]
            assert abs(baseline["metadata"]["audio"]["duration_s"] - row["num_frames"] / 24) < 0.05
            audit.append({"precision": row["precision"], "id": row["id"], "repeat": repeat, "encoded_video_audio_payload_equal": True, **baseline})
        text += f"| {row['id']} | {row['num_frames']} | {row['median_wall_s']['serial']:.3f} | {row['median_wall_s']['stream']:.3f} | {row['speedup']:.3f}× | {row['equal_float']} |\n"
    text += "\n各3次输出H.264/AAC编码载荷与流时长均与串行路径一致；不是仅检查文件能打开。持续资源采样和批次结束检查见同目录watch/task/resource_check，离散采样不证明连续绝对独占。\n"
request_reports = sorted(S.glob("stream_requests_sp1*/report.json"))
for request_report in request_reports:
    requests = json.loads(request_report.read_text())
    suffix = request_report.parent.name.removeprefix("stream_requests_sp1")
    resource_path = OUT / f"resource_check_requests{suffix}.json"
    resources = json.loads(resource_path.read_text()) if resource_path.exists() else {}
    accepted = resources.get("resources_clear") is True
    if suffix == "_scoped":
        cleanup_path = OUT / "cleanup_requests_scoped.json"
        cleanup = json.loads(cleanup_path.read_text()) if cleanup_path.exists() else {}
        accepted &= cleanup.get("guard_returncode") == 0 and cleanup.get("guard_process_exited") is True and cleanup.get("gpu_idle_after_exit") is True
    text += f"\n## P1完整请求：{request_report.parent.name}\n\nn=1prompt×seed0，单卡RTX5090，各配置预热+3次请求。包含完整DiT、AV解码、保存，以wall中位比较；流式把视频解码推迟到保存阶段，不比较旧VAE region。资源检查通过={accepted}，原因={resources.get('reason', '待检查')}。"
    if not accepted:
        text += "本批性能不采纳为正式结果，下表仅保留原始耗时；数值/媒体证据单独有效。"
    if suffix == "_scoped":
        text += "本批资源区间从guard启动至pipeline close、媒体全部写完和最终CUDA同步；之后4秒正常后侧采样，解释器退出单独验证。退出阶段仍有一次NVML查询超时，全进程资源check仍不通过，原始采样与结果保留；工作区间检查通过且guard退出0、GPU清理空闲，性能仅在上述明确区间采纳。"
    text += "\n\n| 配置 | 请求中位 / s | AV latent对baseline相等 |\n|---|---:|---|\n"
    for row in requests:
        regression = row.get("dit_latent_regression")
        if regression:
            assert all(value["equal"] for value in regression.values())
        text += f"| {row['variant']} | {row['median_wall_s']:.3f} | {'True' if regression else '参考'} |\n"
    for steps in ["HHHH", "HH"]:
        for repeat in range(3):
            baseline = media_identity(request_report.parent / f"{steps}_baseline/measured_{repeat}.mp4")
            stream = media_identity(request_report.parent / f"{steps}_stream/measured_{repeat}.mp4")
            assert baseline == stream, (steps, repeat)
            audit.append(
                {
                    "scope": "full_request",
                    "batch": request_report.parent.name,
                    "repeat": repeat,
                    "variant": steps,
                    "performance_accepted": accepted,
                    "encoded_video_audio_payload_equal": True,
                    **baseline,
                }
            )
if not request_reports:
    text += "\n完整请求尚未完成，不从replay推算端到端收益。\n"
(OUT / "media_validation.json").write_text(json.dumps(audit, indent=2) + "\n")
(OUT / "results.md").write_text(text)
print("STREAM_REPORT", len(audit), "identical encoded AV comparisons")
