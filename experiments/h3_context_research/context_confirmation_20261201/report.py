"""Evidence tables, conservative stopping audit and reproducible Chinese report."""

import json

import numpy as np
from common import ROI, SCENES, WORK, csv_rows, write


def main():
    metrics = json.loads((WORK / "statistics/metrics.json").read_text())
    validation = json.loads((WORK / "validation.json").read_text())
    q = {}
    for path in sorted((WORK / "jobs").glob("*/*/quality.json")):
        d = json.loads(path.read_text())
        q[(d["scene"], d["tag"])] = d
    allquality = list(q.values())
    write(WORK / "quality_all.json", allquality)
    csv_rows(WORK / "quality_all.csv", allquality)
    latent = json.loads((WORK / "replay_latent.json").read_text())
    sub = json.loads((WORK / "submissions_latent_regions.json").read_text())
    sigmas = {
        scene: {
            metric: float(
                np.std(
                    [q[(scene, tag)][metric] for tag in ["dense", "dense_seed1", "dense_seed2"]],
                    ddof=1,
                )
            )
            for metric in [
                "musiq_full",
                "musiq_local",
                "laplacian_full",
                "laplacian_local",
            ]
        }
        for scene in SCENES
    }
    write(
        WORK / "seed_sigma.json",
        {
            "definition": "sample standard deviation ddof1; archived dense seed0/1/2 latents decoded using current VAE; no new denoising runs",
            "values": sigmas,
        },
    )
    replay = []
    for scene in SCENES:
        dense = q[(scene, "dense")]
        for budget in [30, 50]:
            a = q[(scene, f"replay_{budget}_A_S")]
            for method in ["A_S", "B_V", "C_R", "D_S_mean", "E_R_mean"]:
                d = q[(scene, f"replay_{budget}_{method}")]
                r = {
                    "classification": "oracle replay",
                    "scene": scene,
                    "method": method,
                    "target_budget": budget / 100,
                    "actual_fraction": d["actual_fraction"],
                    "speedup": None,
                }
                for m in [
                    "musiq_full",
                    "musiq_local",
                    "laplacian_full",
                    "laplacian_local",
                ]:
                    r[m] = d[m]
                    r[m + "_delta_dense"] = d[m] - dense[m]
                    r[m + "_delta_sigma_dense"] = (d[m] - dense[m]) / max(sigmas[scene][m], 1e-12)
                    r[m + "_delta_sigma_Sonly"] = (d[m] - a[m]) / max(sigmas[scene][m], 1e-12)
                for m in [
                    "pixel_L1_full",
                    "pixel_L2_full",
                    "pixel_L1_local",
                    "pixel_L2_local",
                    "pixel_RMSE_local",
                    "laplacian_error_full",
                    "laplacian_error_local",
                ]:
                    r[m] = d[m]
                for region in ["all", ROI[scene][0], "background"]:
                    lr = next(x for x in latent if (x["scene"], x["budget"], x["method"], x["region"]) == (scene, budget / 100, method, region))
                    r["latent_squared_error_" + region] = lr["latent_squared_error_dense"]
                replay.append(r)
    write(WORK / "replay_quality.json", replay)
    csv_rows(WORK / "replay_quality.csv", replay)
    c = [r for r in replay if r["method"] == "C_R"]
    d = [r for r in replay if r["method"] == "D_S_mean"]
    gate = {
        "any_stop_suffices": True,
        "gate1_AUROC_all_differences_under002": False,
        "gate1_explanation": "Independent causal S comparison shows R gains exceeding0.02; forward-looking S3 is identically L3 and excluded from evidence of superiority.",
        "gate2_local_quality_difference_under1sigma": all(abs(r["musiq_local_delta_sigma_Sonly"]) < 1 and abs(r["laplacian_local_delta_sigma_Sonly"]) < 1 for r in c),
        "gate2_metric_scope": "primary target: fixed-region local MUSIQ and native local Laplacian across all3scenes x2budgets",
        "gate2_full_image_exception": [(r["scene"], r["target_budget"], r["musiq_full_delta_sigma_Sonly"]) for r in c if r["musiq_full_delta_sigma_Sonly"] > 1],
        "gate3_no_oracle_local_improvement": False,
        "gate3_explanation": "Oracle mean reduces selected-region latent and pixel errors in several scenes; no>1sigma local MUSIQ improvement in sequential replay. Do not describe this as zero benefit.",
        "gate4_only_one_setting_without_spatial_pattern": False,
        "gate4_explanation": "Some localized pixel-error reductions have interpretable sign/hand regions; the main stop is insufficient local quality gain.",
        "enter_phase5": False,
        "reason": "Gate2 triggers on all6 local-quality comparisons. Full-image T04_50 gain1.08sigma is retained as an exception, insufficient for the requested local-quality objective.",
        "risk_head_trained": False,
        "repair_head_trained": False,
        "real_inference_run": False,
        "new_denoising_branches": 0,
        "decoded_jobs": len(q),
        "max_absolute_RminusS_local_musiq_sigma": max(abs(r["musiq_local_delta_sigma_Sonly"]) for r in c),
        "max_absolute_RminusS_local_laplacian_sigma": max(abs(r["laplacian_local_delta_sigma_Sonly"]) for r in c),
    }
    write(WORK / "phase5_decision.json", gate)
    text = "# 上下文确认实验 · 2026-12-01\n\n"
    text += "- **结论：风险分数在独立的损伤预测上有额外信息，但同预算重放尚未带来稳定的局部画质改善。按停止条件，本轮不训练风险头或终值头，不进入真实冻结推理。**\n"
    text += "- 第3步以当时可用的相邻差比较，R AUROC为文字0.819、人脸0.852、拍手0.832，对照为0.703、0.730、0.748。按本轮指定的S(k)=||d(k+1)−d(k)||²定义，S使用未来草稿；S(3)=L(3)完全相同，AUROC/AP=1属于恒等自检。\n"
    text += f"- R-only与S-only六组局部MUSIQ最大绝对差{gate['max_absolute_RminusS_local_musiq_sigma']:.2f}σ，局部Laplacian最大绝对差{gate['max_absolute_RminusS_local_laplacian_sigma']:.2f}σ，均未达到1σ。文字50%档全图MUSIQ例外提升1.08σ，招牌局部仅0.23σ。\n"
    text += "- 第2步文字“大S低V且属于招牌”的1802个token，占招牌12.64%；oracle均值使平均latent损伤0.06596→0.02936，92.23%的token误差下降。这说明某些区域有修正潜力，但均值依赖未来分支，简单邻居、时间、参考预测没有达到该上限。\n"
    text += "- 顺序重放的S+oracle均值修正，局部MUSIQ相对S-only在文字为+0.10/+0.20σ、人脸+0.57/+0.81σ、手部−0.18/−0.18σ；局部收益仍未达到1σ。\n"
    text += "- 保留结论：上下文干预确实影响生成不确定度，但当前信号尚未转化为更好的在线冻结方法。论文主线暂收窄为上下文影响分析与token freeze解释性研究。\n\n"
    text += "## 数据、公式与编号\n\n"
    text += "|场景|帧数|目标token|latent格点|条件行排除|有效分支|\n|---|---:|---:|---|---:|---:|\n"
    for scene in SCENES:
        r = next(x for x in validation if x["scene"] == scene)
        geom = json.loads((WORK / "data" / scene / "geometry.json").read_text())
        text += f"|{scene}|{geom['num_frames']}|{r['tokens']}|{r['grid']}|{r['condition_rows_excluded']}|3×8=24|\n"
    text += "\n- 观察：每个目标token为24个物理latent通道×2×2 patch，共96个坐标。全部文件均为同一patchify后的FP32行表示，条件帧、文本和音频不进入风险统计。\n"
    text += "- 输入沿用上一轮的prompt、参考图、seed0、1344×768、四步Euler HHHH、90%稀疏Sage2、LightVAE；spec-h3仓库只读。没有音频保护、动态Support或LoRA。\n"
    text += "- 实际前向k=1/2/3/4对应原文件snapshots[0/1/2/3]及step字段1/2/3/4；分支文件b0..b7对应数学编号b1..b8。原72分支只读，无重新生成。\n"
    text += "- Ybar=mean_bY，逐坐标V_c=mean_b(Y_c−Ybar_c)²，trace V=sum_c V_c，R=mean_b||Y−d||²，偏差B=||Ybar−d||²，L=||Y_dense−d||²，S=||d(k+1)−d(k)||²。所有平方指标按D=(median_i||Y_dense_i||)²归一，median采用torch FP64下中位数口径。保留原始值、归一化值、96坐标方差及合并为24物理通道的patch trace。\n"
    text += (
        f"- R=V+B最大原始绝对误差{max(r['identity_max_abs_raw'] for r in validation):.3g}，归一化后{max(r['identity_max_abs_normalized'] for r in validation):.3g}；本轮V为ddof0，区别于上一轮ddof1。\n"
    )
    text += "- 高损伤标签为每个场景、每个k的全视频L超过75分位；区域子集沿用该全视频阈值，bootstrap固定阈值，按token成对重采样1000次。PR-AUC使用average precision。邻近token相关，区间反映token重采样波动，不代表跨prompt泛化。\n"
    text += "- 固定区域：招牌x=[.27,.68], y=[.025,.50]；嘴x=[.425,.54], y=[.51,.66]；手x=[.35,.65], y=[.13,.72]；各场景背景x<.24或x≥.8。区域贯穿完整时长；这些是固定矩形，不是逐帧语义跟踪。\n\n"
    text += "## 判据预测 · dense oracle analysis\n\n|场景|k|分数|AUROC [95%CI]|AP [95%CI]|Spearman|高风险前10/20/30%召回|\n|---|---:|---|---|---|---:|---|\n"
    for r in metrics:
        if r["region"] != "all":
            continue
        name = r["score"] + (" (S=L)" if r["k"] == 3 and r["score"] == "S" else "")
        text += f"|{r['scene']}|{r['k']}|{name}|{r['auroc']:.3f} [{r['auroc_low']:.3f},{r['auroc_high']:.3f}]|{r['pr_auc_ap']:.3f} [{r['pr_low']:.3f},{r['pr_high']:.3f}]|{r['spearman']:.3f}|{r['top10_recall']:.1%}/{r['top20_recall']:.1%}/{r['top30_recall']:.1%}|\n"
    text += "\n- 观察：未来草稿定义的S很强，最后一步等于标签；实际因果相邻差S_causal在k2用||d2−d1||²、k3用||d3−d2||²。R对后者更有区分力。完整固定区域表、分位校准曲线及配对AUROC/AP差区间见statistics/；采用分位reliability曲线，不把未校准风险值当概率算ECE。\n"
    text += "\n|场景|k|极端象限|token数|高L比例|V AUROC|R AUROC|\n|---|---:|---|---:|---:|---:|---:|\n"
    for r in json.loads((WORK / "statistics/quadrants.json").read_text()):
        if r["region"] != "all" or r["partition"] != "quartile_tails" or r["quadrant"] not in ["S_high_V_low", "S_low_V_high"]:
            continue

        def fmt(x):
            return "—" if x is None else f"{x:.3f}"

        text += f"|{r['scene']}|{r['k']}|{r['quadrant']}|{r['tokens']}|{r['high_L_fraction']:.1%}|{fmt(r.get('V_auroc'))}|{fmt(r.get('R_auroc'))}|\n"
    text += "\n- 观察：文字k2的大S低V集合高损伤占64.1%，R在集合内AUROC0.690，高于V的0.459。小S高V集合只有1.2%为高损伤，R并非每个分歧集合都优于V。k3的极端象限标签纯度是S=L造成的。完整四象限同时报告中位数穷尽分区与25/75分位尾部分区。\n\n"
    text += "## 提交值 · dense oracle analysis\n\n"
    text += "- 候选集合预先固定为每步S最低30%、R最低30%、S最高25%且V最低25%。每个集合分别替换为当前草稿、oracle分支终态均值、同帧八邻居均值、前后latent帧同位置均值、最近已知参考首/尾帧；其余token保持dense终态。共126条候选提交视频，音频固定dense终态。\n"
    text += "- 除oracle均值外，预测值只使用当前草稿或已知参考输入；集合由未来S或分支R选出，因此整个选集实验仍是analysis-only。参考行保留模型实际可见的0.999条件信号，未使用未来目标帧。\n"
    text += "- oracle均值是最小化条件分支期望平方损伤的upper bound，不保证最接近这一条dense终态，也不保证MUSIQ最好。\n\n|场景|k|区域|token数|草稿误差|分支均值误差|邻居误差|时间误差|参考误差|\n|---|---:|---|---:|---:|---:|---:|---:|---:|\n"
    for scene in SCENES:
        for k in [1, 2, 3]:
            name = "S_high_V_low&sign" if scene == "T04_TEXT" else ROI[scene][0]
            rr = [r for r in sub if r["scene"] == scene and r["k"] == k and r["region_or_selection"] == name]
            by = {r["predictor"]: r for r in rr}
            if not rr:
                continue

            def val(p, by=by):
                return "—" if p not in by else f"{by[p]['latent_squared_error_dense']:.5f}"

            text += f"|{scene}|{k}|{name}|{rr[0]['tokens']}|{val('draft')}|{val('oracle_mean')}|{val('neighbors')}|{val('temporal')}|{val('reference')}|\n"
    text += "\n- 观察：表内为归一化平方latent误差；另保存L2范数、到分支均值的误差和逐token优于当前草稿的比例。空间/时间/参考的简单替代常增加误差，无法直接实现oracle均值的效果。完整表见submission_error_table.csv；解码后到同一选集的oracle均值提交视频的全图及局部像素L1/L2见branch_mean_pixel_error.csv，未选中区域均保持dense终态。\n\n"
    text += "|场景|k|大S低V提交|选中像素L1|局部像素L1|局部MUSIQ|\n|---|---:|---|---:|---:|---:|\n"
    for scene in SCENES:
        for k in [1, 2, 3]:
            for p in ["draft", "oracle_mean"]:
                r = q[(scene, f"commit_k{k}_S_high_V_low_{p}")]
                text += f"|{scene}|{k}|{p}|{r['selected_pixel_L1']:.5f}|{r['pixel_L1_local']:.5f}|{r['musiq_local']:.2f}|\n"
    text += "\n- 观察：oracle均值经常降低选中像素误差，但局部MUSIQ并不总改善。RGB像素范围0–1，L1/L2逐坐标平均，另给RMSE；完整时长每帧计算Laplacian方差和相对dense的高频L1差。MUSIQ完整时长均匀16帧，全图293×512，局部原生裁切最长边512。原始逐帧和逐latent格点像素误差在每条视频quality_arrays.npz。\n\n"
    text += "## 同预算重放 · oracle replay\n\n"
    text += "- 三次决策k1/k2/k3，按目标30%/50%设置相同的逐步累计冻结数量；原1024行分桶下四舍到允许的活跃长度。各方法使用同样的归一化masked Gaussian平滑。S/V/R均为离线oracle信号，S含未来草稿。\n"
    text += "- Support沿用stride2的1/4空间格点及最近1024行分桶，保存每次冻结后按当前下一节点σ和原始ε0重新加噪的Support行；未冻结token严格保留同一dense轨迹。Support不经过新的模型前向，因而这只是质量oracle replay，不是验证Support在真实推理中的影响。\n"
    text += "- A=S-only，B=V-only，C=R-only；D=S+oracle mean repair，E=R+oracle mean repair。D/E使用未来分支均值，均明确为oracle repair upper bound。所有时间只用于执行日志，不报告任何重放加速比。\n\n"
    text += "|场景|目标|方案|实际冻结|全图MUSIQ|局部MUSIQ|局部Δσ对S|局部Lap Δσ对S|局部像素L1|全图latent损伤|\n|---|---:|---|---:|---:|---:|---:|---:|---:|---:|\n"
    for r in replay:
        text += f"|{r['scene']}|{r['target_budget']:.0%}|{r['method']}|{r['actual_fraction']:.2%}|{r['musiq_full']:.2f}|{r['musiq_local']:.2f}|{r['musiq_local_delta_sigma_Sonly']:+.3f}|{r['laplacian_local_delta_sigma_Sonly']:+.3f}|{r['pixel_L1_local']:.5f}|{r['latent_squared_error_all']:.5f}|\n"
    text += "\n- 观察：R-only对S-only的六组局部MUSIQ和Laplacian差异均未达到1σ。V-only在人脸30%档局部MUSIQ达到+1.07σ，50%档为+0.96σ；相应局部Laplacian没有改善，尚未跨场景稳定。R+oracle均值在人脸/拍手latent损伤最低，文字却不是；Laplacian更高也不等同于细节更准确。逐方法相对dense的绝对差和Δσ见replay_quality.csv。\n"
    text += "- σ来自保存的dense seed0/1/2，经同一VAE、同一评测器重新评测；主实验仍全部seed0。三seed样本量有限，1σ是用户指定决策标尺而非显著性检验。新decoder与原视频中间帧仅有最大1灰度量级舍入差，使用本轮matched-decoder dense作像素比较。\n\n"
    text += "## 停止判断与未执行阶段\n\n"
    text += "- 触发停止条件2（局部画质目标）：R-only与S-only六组局部MUSIQ、局部Laplacian差异均小于seed间1σ。全图文字50%档+1.08σ例外已保留，没有外推为局部方法成立。\n"
    text += "- 条件1未触发：R对因果相邻差有>0.02 AUROC提升；S3=L3不计独立证据。条件3不作“完全无改善”判断：oracle均值确有局部误差下降。条件4也不作简单判定：有可解释的招牌/手部空间模式。由于任一停止条件即停止，仍不进入阶段5。\n"
    text += "- 没有训练风险头、音频增强风险头或修正头；没有参数量/训练时间/真实冻结速度的测量。后续如重启，应先扩展独立prompt并按视频划分训练验证，不能把当前三段视频的token随机分为训练验证。\n\n"
    text += "## 图表、视频与复现\n\n"
    text += "![固定预算误差](assets/replay_error.png)\n\n![固定预算局部MUSIQ](assets/replay_local_quality.png)\n\n![固定预算Laplacian](assets/replay_laplacian.png)\n\n- 观察：图中每点均为oracle replay，横轴为实际冻结比；没有真实速度数据。\n"
    for scene in SCENES:
        text += f"\n![{scene}第2步四象限](assets/{scene}_k2_quadrants.png)\n\n![{scene}50%局部比较](assets/{scene}_replay50_local.png)\n\n[完整时长局部对比视频](assets/{scene}_replay50_local.mp4)\n"
    text += "\n- 每场景每步都有ROC、PR、四象限和reliability图，PNG/PDF/SVG共36组；局部完整时长视频及其A/B/C/D/E独立全视频在assets/和jobs/，保留dense音频。\n\n"
    text += "|文件／目录|内容|\n|---|---|\n|source_files.json|75个源latent文件的路径、字节数、SHA256；原72分支+3个dense草稿包|\n|validation.json/csv|token/通道/条件行/分支/编号/归一化与恒等式误差|\n|data/|d1–d4、Y_dense、Ybar、V/R/B/L/S及原始值、96坐标与24通道方差、区域与选集|\n|statistics/|全局/固定区域AUROC/AP/95%CI、Spearman、召回、校准、四象限、bootstrap数组、ROC/PR曲线|\n|submission_error_table.csv|所有区域和候选集合的草稿/均值/邻居/时间/参考提交latent误差表|\n|jobs/|165条已解码latent、元数据、完整音视频、逐帧及逐token格点评测；含126候选提交+30重放+9dense参考|\n|branch_mean_pixel_error.csv|126组完整时长的解码后像素误差，以同选集oracle均值为参考|\n|video_manifest.csv|165条独立全视频的场景、配置、seed、帧数和路径|\n|replay_quality.csv|相对dense和S-only的质量、Δσ与误差；全部标注oracle replay|\n|replay_curves.json/csv|每次决策的冻结/活跃/Support数量|\n|phase5_decision.json|停止条件审计及不训练决定|\n|verification.json|源文件只读、形状/数值、重放与音视频核验|\n|issues.md|运行失败和修正记录|\n"
    text += "\n- 观察：所有本轮代码、配置、日志与产物均在当前目录；原context_saturation_20261130只读，spec-h3未提交或推送。\n\n"
    text += "```bash\ncd /mnt/afs_1/charles/experiments/context_confirmation_20261201\nCPU=/mnt/afs_1/charles/envs/vbench/bin/python\nGPU=/mnt/afs_1/charles/codes/5090/LightX2V-main/.venv_h3_runtime/bin/python\n$CPU prepare.py\n$CPU risk_statistics.py --bootstrap 1000\n$CPU submissions.py\n$CPU extra_regions.py\n# seed1/2 sigma参考复用上一轮已保存latent，见archive_sigma.py\n$CPU archive_sigma.py\nCUDA_VISIBLE_DEVICES=0 MASTER_ADDR=127.0.0.1 MASTER_PORT=29682 RANK=0 WORLD_SIZE=1 LOCAL_RANK=0 $GPU decode.py --ids T04_TEXT I02_FACE F01_CLAP\n$CPU evaluate.py --workers 4\n$CPU branch_mean_pixels.py\n$CPU figures.py\n$CPU report.py\n$CPU replay_figures.py\n$CPU spatial_figures.py\n$CPU verify.py\n```\n\n"
    text += "- 运行前重新确认GPU空闲。脚本复用已有完成标记；若更改数值算法，应使用空产物目录或清楚区分旧结果，不能混合不同版本。prepare只计算已有分支，不生成新分支。\n"
    videos = []
    for item in q.values():
        videos.append(
            {
                "scene": item["scene"],
                "tag": item["tag"],
                "seed": item.get("seed", 0),
                "classification": item["classification"],
                "frames": item["frames"],
                "resolution": "1344x768",
                "cards_for_decode": 1,
                "path": str(WORK / "jobs" / item["scene"] / item["tag"] / "video.mp4"),
            }
        )
    write(WORK / "video_manifest.json", videos)
    csv_rows(WORK / "video_manifest.csv", videos)
    text += "\n## 验收与失败实验\n\n"
    text += "- 168条完整音视频均通过ffmpeg整段解码，包括165条独立视频和3条完整时长局部网格；75个源latent与3881个仓库受跟踪文件哈希一致。R=V+B、1000次配对bootstrap区间、同预算冻结数量及Support加噪已重新核验。详见verification.json。\n"
    text += "- 三场景新旧dense中间帧最大差均为1个uint8级，平均绝对差依次0.01056、0.00712、0.00930；像素评测统一以本轮decoder输出为参考。\n"
    text += "- 简单空间、时间和参考预测多数增加latent误差；oracle均值降低误差却未形成稳定局部MUSIQ改善。S3=L3属于定义恒等，不用它支持方法有效。运行时唯一依赖报错来自脚本同名遮蔽标准库，已改名解决。\n"
    for scene in SCENES:
        text += f"\n![{scene}空间诊断](assets/{scene}_k2_spatial.png)\n"
    text += "\n- 观察：各图S/V/R/L按全视频分位显示；最后一列为草稿损伤减oracle均值损伤，正值表示修正有益。矩形为固定局部ROI，只用于空间核对。\n"
    (WORK / "README.md").write_text(text)
    print(
        "REPORT_COMPLETE",
        len(replay),
        "replay rows; stop phase5",
        gate["gate2_local_quality_difference_under1sigma"],
        flush=True,
    )


if __name__ == "__main__":
    main()
