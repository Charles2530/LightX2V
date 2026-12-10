"""Write a compact Chinese result note with measured tables and local AV grids."""

import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def main():
    a = read(HERE / "table1_A.json") if (HERE / "table1_A.json").exists() else []
    b = read(HERE / "screen_summary.json") if (HERE / "screen_summary.json").exists() else []
    selected = [r["variant"] for r in b if r["screen_pass"]]
    text = "### H3 最快推理与高—低—高分辨率实验结果\n\n"
    text += "SP2 窗口 4 叠加当前主线 FFN 融合、LightVAE 核心 FP8 和 ultrafast 后，P1 四步、三步、两步完整请求中位数分别为 19.670、15.702、11.492 秒。"
    if len(b) == 8:
        text += f"高—低—高八组候选中有 {len(selected)} 组满足七个 prompt 的全部筛选判据。"
        text += ("入选配置为 " + ", ".join(selected) + "。") if selected else "当前结果支持保留全分辨率少步作为速度对手。"
    text += "\n\n### 数据与环境\n\n- 配置：H3-20，Turbo-SLA 合并 FP8 DiT、90% Sage2、patch Linear、Euler shift 6/3，主线保留 SiLU 与乘法 BF16 舍入边界的 SwiGLU/FP8 融合，LightVAE 核心 FP8，H.264 ultrafast。\n- 任务：文本 T04_TEXT、首帧人脸 I02_FACE、首尾帧拍手 F01_CLAP，seed 0；速度使用 P1 星舰，1344×768、243 帧、24 fps。\n- 硬件：2×RTX 5090，SP2 按注意力头切分，窗口 4。单卡高—低—高使用相同模型栈。\n\n### 最快版本速度\n\n| 配置 | 卡数 | 请求 / s | DiT / s | 非 DiT / s | RTF | 每卡峰值 / GiB |\n|---|---:|---:|---:|---:|---:|---|\n"
    for r in sorted(a, key=lambda r: -len(r["variant"])):
        text += f"| {r['variant']} | {r['sp']} | {r['request_s']:.3f} | {r['dit_s']:.3f} | {r['non_dit_s']:.3f} | {r['rtf']:.3f} | " + ", ".join(f"{v:.2f}" for v in r["peak_gib_each_rank"]) + " |\n"
    text += "\n- 观察：SP2 三步 P1 约 15.7 秒，与此前 15.7 秒估算接近；两步速度更快，清晰度代价见原冻结质量结果。\n- 速度口径：同配置同进程预热一次，再连续三次完整请求取中位，排除模型加载；SP2 每次取两 rank 完成时间最大值。DiT 为全部去噪步（含调度切换），非 DiT 为逐请求差值的中位数；RTF=请求/(243/24)。\n\n| 配置 | 文本编码 / s | 视频 VAE / s | 音频 VAE / s | 编码保存 / s | DiT 卸载 / s |\n|---|---:|---:|---:|---:|---:|\n"
    for r in sorted(a, key=lambda r: -len(r["variant"])):
        text += f"| {r['variant']} | {r['text_s']:.3f} | {r['video_vae_s']:.3f} | {r['audio_vae_s']:.3f} | {r['encode_save_s']:.3f} | {r['dit_offload_s']:.3f} |\n"
    text += "\n- 观察：文本约 0.45 秒、音频 VAE 约 0.027 秒；视频 VAE 和编码保存构成主要非 DiT 开销。各分项独立取中位，与整体中位数存在舍入及样本位置差异。\n"
    communication = HERE / "communication_summary.json"
    if communication.exists():
        text += "\n| 配置 | rank | Ulysses GPU 活动 / s | collective 数 |\n|---|---:|---:|---:|\n"
        for r in read(communication):
            text += f"| {r['variant']} | {r['rank']} | {r['ulysses_gpu_s']:.3f} | {r['collective_count']} |\n"
        text += "\n- 观察：通信来自独立同配置 profile 的 GPU 活动并集，位于 DiT 内部并与计算重叠。\n"
    text += "\n### 最快版本原声视频\n\n- 场景：文字 T2AV 243 帧、人脸 I2AV 192 帧、拍手 FL2AV 124 帧；seed 0，1344×768、24 fps。列为全分辨率四步、三步、两步。\n\n| 场景 | 四步 HHHH | 三步 HHH | 两步 HH |\n|---|---|---|---|\n"
    assets = HERE / "assets"
    assets.mkdir(exist_ok=True)
    for pid, label in [("T04_TEXT", "文字"), ("I02_FACE", "人脸"), ("F01_CLAP", "拍手")]:
        cells = []
        for variant in ["HHHH", "HHH", "HH"]:
            source = HERE / "A_sp2_w4" / variant / pid / "seed_0/video.mp4"
            dest = assets / f"{pid}_SP2_{variant}_seed0.mp4"
            if source.exists():
                if not dest.exists():
                    os.link(source, dest)
                cells.append(f"![{label} SP2 {variant} seed0](assets/{dest.name})")
            else:
                cells.append("待完成")
        text += "| " + label + " | " + " | ".join(cells) + " |\n"
    text += "\n- 观察：三组原声视频用于比较标牌、人脸和拍手同步；本轮未填写人工评分。\n"
    if b:
        text += "\n### 高—低—高分辨率筛选\n\n- 调度：四步使用原始 FP32 时间表索引 [0,1,2,3,4]，三步使用 [0,1,3,4]；末步 video σ 为原 0.667+bump，音频沿原时间表全长度运行。降采样用更新前 x0 的面积插值，升采样用 bicubic，每次几何切换用新噪声重加噪；条件 latent 随网格缩放并在末步恢复。\n- 筛选：七个固定 prompt、seed 0；Δσ 相对同 seed 四步，噪声底来自同 prompt 三个 seed。主体/背景、MUSIQ、美学、Laplacian、FFT 越高越好；LUFS 同时报告有符号变化和绝对偏离。\n\n| 候选 | bump | 请求 / s | DiT / s | 满足条件 | 全部满足 |\n|---|---:|---:|---:|---|---|\n"
        for r in b:
            text += (
                f"| {r['variant'].split('_B')[0]} | {r['bump']:.2f} | {r['request_s']:.3f} | {r['dit_s']:.3f} | {sum(r['gates'].values())}/{len(r['gates'])} | {'是' if r['screen_pass'] else '否'} |\n"
            )
        text += "\n- 观察：逐项满足情况保存在表 2 CSV 的 gates 字段，避免把部分条件满足当成入选。\n\n| 候选 | 主体 Δσ | 背景 Δσ | MUSIQ Δσ | 美学 Δσ | LUFS Δσ |\n|---|---:|---:|---:|---:|---:|\n"
        for r in b:
            q = r["delta_sigma_vsHHHH"]
            text += "| " + r["variant"] + " | " + " | ".join(f"{q[k]:+.3f}" for k in ["subject_consistency", "background_consistency", "musiq", "aesthetic", "integrated_lufs"]) + " |\n"
        text += "\n- 观察：一致性和画质与四步参考比较，判据中的三步、两步差值另由相同七样本成对计算。\n\n| 候选 | Laplacian Δσ | FFT Δσ | 运动幅值 Δσ | warp Δσ | LUFS 绝对偏离 / σ |\n|---|---:|---:|---:|---:|---:|\n"
        for r in b:
            q = r["delta_sigma_vsHHHH"]
            text += (
                "| "
                + r["variant"]
                + " | "
                + " | ".join(f"{q[k]:+.3f}" for k in ["laplacian_log_mean", "fft_high_energy_ratio", "raft_mean_flow_pixels", "raft_warp_rgb_mae"])
                + f" | {r['lufs_abs_deviation_sigma']:.3f} |\n"
            )
        text += "\n- 观察：清晰度与运动量并列判断，避免将高频噪声或减少运动当作品质改善。\n"
    text += "\n### 局限与下一步\n\n- SP4：当前宿主只有两张 RTX 5090，窗口 4/2/8 均缺四卡实测。\n- 质量：人工原声盲测尚待评分，CLAP、DeSync 和人脸身份指标沿用既有缺口。\n- 全集：只对满足全部筛选条件的候选扩展 48 条与 10,000 次成对 bootstrap。\n\n### 复现与视频清单\n\n- 工作包：`experiments/h3_progressive/stage6/`，运行命令见 `COMMANDS.md`。\n- 表格：`table1_A.csv`、`table2_B.csv`；原始记录分别在 `A_sp2_w4/`、`B_timing/`、`B_screen/`。\n- 视频：`video_manifest.csv` 逐条列 prompt、配置、卡数、seed 和服务器绝对路径；`media_validation.json` 保存整段视频/音频解码结果。\n- 异常：`abnormal_runs.md` 保存错误与尝试，详细日志在对应批次目录。\n"
    (HERE / "REPORT.md").write_text(text)
    print("REPORT", len(text), "chars", len(a), "A rows", len(b), "B variants")


if __name__ == "__main__":
    main()
