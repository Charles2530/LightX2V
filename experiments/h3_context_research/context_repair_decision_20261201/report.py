"""Decision report with fixed gates, full-region tables and absent online data explicit."""

import json
import shutil

from common import ROI, SCENES, WORK, csv_rows

PRIOR = WORK.parent / "contextual_repair_20261201"


def fmt(x, n=4):
    return "—" if x is None else f"{x:.{n}f}"


def main():
    audit = json.loads((WORK / "audit.json").read_text())
    risk = json.loads((WORK / "risk_metrics.json").read_text())
    pred = json.loads((WORK / "predictor_metrics.json").read_text())
    quality = json.loads((WORK / "method_comparison.json").read_text())
    decision = json.loads((WORK / "decision.json").read_text())
    identity = json.loads((WORK / "identity_checks.json").read_text())
    json.loads((WORK / "ridge_training.json").read_text())
    json.loads((WORK / "equal_quality_budget.json").read_text())
    json.loads((WORK / "predictor_choices.json").read_text())
    text = [
        "# Contextual Repair 决策实验",
        "",
        "**最终推荐：停止 Repair，保留现有 token freeze。**",
        "",
        "- 当前数据支持“相邻变化量与未来不确定性不同”，也支持部分区域存在可修正偏差；不支持将上下文修正提交作为已经成立的方法。",
        "- 固定全部token分母、d23前25%与V后25%时，三个场景跨步骤最大占比为5.96%/4.14%/2.67%。仅文字超过5%，预定条件1未通过。即使把三步取并集，占比为8.76%/4.31%/3.07%，结论也不变。不能用“占招牌比例”替代“占全部token比例”；旧33.39%来自不同阈值/区域口径，本轮不混用。",
        "- Oracle修正可降低分支期望风险；真实上下文预测器的留一场景收益不稳定，未恢复50%的oracle收益。固定条件3未通过。按阶段门槛不训练新MLP，不进入新在线三动作采样。",
        "- 报告中的风险、重放质量与历史真实速度分开。新实验没有Repair在线速度，不将replay执行时间或VAE解码时间记作加速。",
        "",
        "## 阶段0：数据和代码审计",
        "",
        f"- 分支{audit['branch']}，提交{audit['commit']}；工作区并非干净，5个既有受跟踪改动已保存至config_snapshot/worktree.patch。它们不由本轮回退、提交或覆盖。",
        "- 使用rg查到原始分支生成入口run_branches.py、原生token_saturation.py、72个full_k*_b*.pt及3个dense_drafts.pt；当前只读使用原始文件，逐文件SHA256与上一轮清单一致。审计完整路径、每个Tensor的shape/dtype/finite见audit.json和data_files.csv。",
        "- 每场景四份draft、3分叉点×8分支；编号k1/2/3对应snapshots[0/1/2]，k4为dense final。条件帧latent在每步与各分支不变并排除统计。video目标token顺序按时间/行/列，i→t=i//1008,y=(i%1008)//42,x=i%42，每行96坐标=24物理通道×2×2 patch。",
        "",
        "|场景|任务|输出帧|目标grid|目标token|条件行|分支|",
        "|---|---|---:|---|---:|---:|---:|",
    ]
    for m in audit["mapping"]:
        g = m["geometry"]
        text.append(f"|{m['scene']}|{m['request']['task']}|{g['num_frames']}|{m['grid']}|{m['tokens']}|{g['num_condition_video_rows']}|24|")
    text += [
        "",
        "- 观察：全部源video/xt视频为FP32 packed rows；音频独立长度和32坐标，完整shape在审计表。三场景单卡、seed0、1344×768、24fps；四步Euler，video σ=[1,.947368443,.857142866,.666666687,0]，audio σ=[1,.9,.75,.5,0]（原始FP32值见audit）。90% Sage2稀疏注意力、FP8合并DiT、patch Linear、LightVAE。",
        "- 源72分支对未来每步重新加噪，来自已有full模式。目标mu只代表该随机续采分布的均值；不是确定性Euler最终值，也不能单凭低V证明上下文已唯一决定终值。",
        "- 隐藏特征复用上轮9次观测的当前最后层64维固定投影，观测输出与原draft逐元素一致；本轮新增DiT分支数0。没有使用暂缓的密集注意力归因，也没有伪造原生sparse map。",
        "",
        "## 阶段1：真实提交风险",
        "",
        "- d为当前clean draft，Y_m为8个未来分支终态，mu=meanY；Delta=mu−d，V=mean||Y−mu||²（population trace，ddof0），B=||mu−d||²，R_direct=mean||Y−d||²=V+B；L=||Y_dense−d||²。另导出ddof1的V供口径核对，不混入恒等式。",
        "- 所有平方latent量除以D=(FP64 lower-median_i ||Y_dense_i||)²；latent L1按通道平均再除sqrtD，latent L2先逐token开方再平均。原值与norm值保留在data/风险NPZ。B大差低V相对其余区域的95%区间按4个连续latent帧块重采样1000次，见B_diff_blockCI列。d23固定为||d3−d2||²，逐步S(k)另存；S3=L3属恒等，不用于独立证明预测有效。",
        f"- 恒等核验最大原值误差{max(r['identity_max_abs'] for r in identity):.3e}，各步平均绝对误差最大{max(r['identity_mean_abs'] for r in identity):.3e}，最大相对误差{max(r['identity_max_relative'] for r in identity):.3e}；通过后才启动后续分析。",
        "",
        "|场景|k|大差低V占全部|B普通全部|B大差低V|大差低V R|Oracle期望风险降低|小差高V R/全部R|",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for scene in SCENES:
        for k in [1, 2, 3]:
            a = next(r for r in risk if (r["scene"], r["k"], r["group"]) == (scene, k, "all"))
            b = next(r for r in risk if (r["scene"], r["k"], r["group"]) == (scene, k, "large_low"))
            s = next(r for r in risk if (r["scene"], r["k"], r["group"]) == (scene, k, "small_high"))
            text.append(f"|{scene}|{k}|{b['fraction_all']:.2%}|{a['B']:.4f}|{b['B']:.4f}|{b['R_direct']:.4f}|{b['B'] / b['R_direct']:.1%}|{s['R_direct'] / a['R_direct']:.3f}|")
    text += [
        "",
        "- 观察：文字k2、人脸k2的大差低V偏差高于全图均值；这不是所有步骤都成立。拍手k1和k3的B更低。小差高V在人脸和文字的风险高于全图，拍手k1/k2反而低于全图。不能把两个象限直接变成统一动作规则。",
        "- 大差低V当前draft确实可能偏离mu，但“比普通区域更远”的结论仅在部分步骤成立；文字k2是最值得修正的较大集合，人脸嘴/拍手手部的极端交集样本较小。risk_by_region.csv保留所有区域和两个象限交集。",
        "",
        "|场景|k|固定区域|交集token|占全部|B|V|R|Oracle降低风险|",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for scene in SCENES:
        for k in [1, 2, 3]:
            for region in [ROI[scene][0], "background"]:
                rr = [r for r in risk if (r["scene"], r["k"], r["group"]) == (scene, k, region + "&large_low")]
                if rr and rr[0]["tokens"]:
                    r = rr[0]
                    text.append(f"|{scene}|{k}|{region}|{r['tokens']}|{r['fraction_all']:.2%}|{r['B']:.5f}|{r['V']:.5f}|{r['R_direct']:.5f}|{r['B'] / r['R_direct']:.1%}|")
    text += [
        "",
        "- 观察：以上不是只选修正有效的token，统一使用全视频固定分位。固定ROI为上一轮既定矩形，未根据本轮终态重新画mask。完整像素/局部指标以对应视频为准。",
        "",
        "![风险热图](figures/risk_heatmaps.png)",
        "",
        "## 阶段2：提交值与留一场景预测",
        "",
        "- 相同d、mu和分支对所有方法共享，误差定义为err_method=V+||z−mu||²；relative_gain=(R_direct−err_method)/R_direct，oracle_recovery=(R_direct−err_method)/B。另报到mu的L1/L2、到dense损伤；不同目标不混为一个“误差”。",
        "- 空间：3×3八邻居均值、距离加权、按当前draft latent距离最近邻、四个轴邻居构成旋转格点的双线性中心插值、八环邻居拟合空间线性平面。对称环的OLS中心截距恰等于邻居均值，此版本不是新的独立信号。空间估计的输入仅当前步。",
        "- 参考：当前任务已知首/尾条件，对应复制、固定0.5融合、reference+ringmean(d−reference)、3×3局部NN。NN只按当前draft匹配。无参考的T04相关输入为零差与不存在标志，不伪造参考。",
        "- 时间：前帧、后帧、双向均值；只读同一次去噪已存在的视频时间token。另试当前token范数图相位相关平移，response<.1或位移>4token判匹配失败并退回同位置；逐帧置信与失败见motion_k*.json，不能把未匹配帧解释成可靠运动补偿。",
        "- 学习型最小比较使用Ridge residual：两完整场景训练、剩余完整场景测试，三折；每训练场景每步采8192token，不影响训练测试隔离。标准化仅训练拟合，固定正则协方差λ=.01，无测试调参。self/空间/参考/空间+参考/空间+参考+时间五组；当前hidden64、draft、过去draft差、sigma与坐标为共同底座。checkpoint和split均保存。",
        "- 新MLP阶段5因门槛1与3失败而不启动；上轮6个两层MLP属于1训练/1验证/1测试的历史对照，不冒充本轮2训练/1测试。历史头在招牌k2约1.8%改善，加入上下文约0.08%，打乱不稳定变差，复用数值另存historical_head_metrics.csv。",
        "- 主方法不加音频。音频因干预分布混杂且视觉门槛失败而暂缓；没有音频预测收益排序或跨任务稳定性证据。source coverage/sparse map没有完整保存，不以密集注意力图代替。",
        "- 每方法95%CI用1000次四latent帧连续块重采样，避免把邻近token当独立视频；这仍不是跨prompt泛化区间。预测误差、残差偏差/方差、分组误差见predictor_metrics.csv与metrics.csv。",
        "",
        "|测试场景|k|方法|大差低V token|期望风险|相对Direct降低|Oracle恢复|收益95%CI|",
        "|---|---:|---|---:|---:|---:|---:|---|",
    ]
    for scene in SCENES:
        for k in [1, 2, 3]:
            for method in [
                "direct",
                "oracle",
                "spatial_distance",
                "reference_blend",
                "ridge_self",
                "ridge_spatial_reference_temporal",
            ]:
                rr = [r for r in pred if (r["scene"], r["k"], r["group"], r["method"]) == (scene, k, "large_low", method)]
                if rr:
                    r = rr[0]
                    text.append(f"|{scene}|{k}|{method}|{r['tokens']}|{r['expected_risk']:.5f}|{r['relative_gain']:.1%}|{r['oracle_recovery']:.1%}|[{r['gain_CI_low']:.5f},{r['gain_CI_high']:.5f}]|")
    text += [
        "",
        "- 观察：文字k2最好的Ridge self恢复约18.5%的oracle收益，低于50%线；跨三个决策步按token加权，self恢复率文字−0.02%、人脸−46.9%、拍手−34.3%，没有稳定正收益；人脸/拍手最优点仍负。简单邻居/参考未可靠重建未来残差；“确定路径还在补细节”仍是有效替代解释，不能从低V直接推出邻居能预测终值。",
        "",
        "![收益恢复](figures/oracle_recovery.png)",
        "",
        "## 阶段3：局部解码与替代解释",
        "",
        "- 每场景每步同一大差低V集合替换提交值，其余token保持dense final，音频固定dense。共36条局部提交比较，不在ROI里重新择优选token。最佳解析器由其他两场景的误差选择；测试场景不参与选法。富上下文Ridge为事先固定学习比较。",
        "- 六个重点/背景区域的draft、mu、真实残差和邻居预测残差范数见region_residuals图；下图与完整视频给Direct、Oracle、Best analytic、LOSO ridge和Dense。MUSIQ为完整时长均匀16帧，局部原生裁切最长边512；像素误差和Laplacian高频误差覆盖全部帧。文字清晰度使用招牌局部MUSIQ/高频/像素代理，不冒称OCR正确率；嘴和手同理。",
        "",
        "|场景|k|提交|局部MUSIQ|局部像素L1|局部像素L2|局部Lap|局部高频误差|",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for r in sorted(
        [r for r in quality if r["phase"] == "submission"],
        key=lambda r: (r["scene"], r["k"], r["method"]),
    ):
        text.append(f"|{r['scene']}|{r['k']}|{r['method']}|{r['musiq_local']:.2f}|{r['pixel_L1_local']:.5f}|{r['pixel_L2_local']:.6f}|{r['laplacian_local']:.6f}|{r['laplacian_error_local']:.5f}|")
    text += [
        "",
        "- 观察：oracle均值能降低部分latent误差，但不保证更接近单条dense终态或提高MUSIQ；latent上限和可见清晰度必须分别判断。预测器不能从邻居重建的细节，不计为“上下文已可预测”。",
        "",
        "![局部对比](figures/local_comparison.png)",
        "",
    ]
    for scene in SCENES:
        text += [f"[{scene}完整原声局部对比](videos/{scene}_k2_repair.mp4)", ""]
    text += [
        "## 阶段4：固定预算 Oracle Replay",
        "",
        "- 累计20/30/40/50%目标，共3场景×4预算×7策略=84条重放。1024活跃行桶导致实际略低；Support保留原1/4格点、最近1024桶、当前sigma重新加噪。未冻token严格保持原dense轨迹；无新DiT前向，重放时间不是速度。",
        "- S_direct用含未来的逐步S，V_direct用oracleV，R_direct用V+B；R_oracle、R_analytic、R_ridge共享R_direct的选择掩码和逐步active/support。它们仅改变提交内容。S/V选择作为单独策略比较，预算相同但不宣称mask相同。",
        "- three_oracle对每token比较当前draft与留一场景Ridge的oracle分支风险，选较小风险提交值，再按该最小风险排序得到同预算。Direct对应草稿风险更小，Repair对应校正风险更小，其他Active。未来标签参与动作，仅为oracle动作上限。",
        "- Sync-C/D仅对说话人I02有任务意义，CPU公开SyncNet_v2+S3FD完整视频检测/插值，与旧实验同预处理。T04无说话、F01非口型任务，标N/A，避免不适用分数混进平均。失败数是低于dense−0.5σ的全图或局部MUSIQ/Laplacian代理，不等于人工失败率。",
        "",
        "|场景|目标|方法|实提交|全图MUSIQ|局部MUSIQ|局部Δσ/Rdirect|局部像素L1|latent损伤|Sync-C/D|",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in sorted(
        [r for r in quality if r["phase"] == "replay"],
        key=lambda r: (r["scene"], r["target_budget"], r["method"]),
    ):
        sync = "N/A" if r["scene"] != "I02_FACE" else f"{fmt(r['sync_c'], 2)}/{fmt(r['sync_d'], 2)}"
        text.append(
            f"|{r['scene']}|{r['target_budget']:.0%}|{r['method']}|{r['actual_fraction']:.2%}|{r['musiq_full']:.2f}|{r['musiq_local']:.2f}|{fmt(r.get('musiq_local_delta_sigma_Rdirect'), 3)}|{r['pixel_L1_local']:.5f}|{r['latent_squared_error_all']:.5f}|{sync}|"
        )
    text += [
        "",
        "- 观察：同质量比较只检查实际20–50%离散点，不外推曲线。四项全图/局部MUSIQ+Laplacian均不低于某R-direct点才视为匹配；可多提交量见equal_quality_budget.csv。零星MUSIQ改善不自动满足跨场景收益。",
        "",
        "![预算曲线](figures/budget_quality.png)",
        "",
        "![动作比例](figures/action_ratios.png)",
        "",
        "## 预定决策表与方法选择",
        "",
        "|条件|实测|是否通过|",
        "|---|---|---|",
    ]
    for gate in decision["gates"]:
        text.append(f"|{gate['condition']}|{json.dumps(gate['measured'], ensure_ascii=False)}|{gate['status']} / {gate['passed']}|")
    text += [
        "",
        "- 观察：条件1与3已足以否决本轮Repair主方法选择。条件2只说明oracle上界；条件4在拍手的单点达到：解析修正30%档匹配R-direct20%档四项MUSIQ/Laplacian，可多提交10.98个百分点；按预设四指标保留这一例外，不事后加像素误差门槛抹去它。但这不能补偿条件1/3，也没有形成跨场景稳定收益。条件5未执行不是“达到1.2×”，也不是实测0收益。",
        "- **论文主线只选：停止 Repair，保留现有 token freeze。** 当前可执行动作继续采用既有因果相邻draft差：当前与前一步draft的L2差除全部目标draft范数中位数，在active格点归一化高斯平滑后，小于既有tau_stab=.2且未超过冻结上限/1024分桶时Direct Commit，否则Active。默认在实际第2/3次前向后判断，保留stride2空间Support，按当前sigma加噪；这些既有设置本轮不重标定。没有经过验证的Repair Commit动作，不把oracleR或未来S带上线。",
        "- 可比的LOSO Ridge特征消融排序在三场景一致：自身底座 > 加空间 > 加参考 > 加空间与参考 > 再加入相邻帧。这里按同一大差低V集合、跨步骤token加权的期望风险排序，完整数值见source_ranking.csv；这只是这些具体预测器的排名，不是上下文源的因果价值排名。音频未测，标N/A；学习型Ridge最优仍未超过Direct，旧MLP也是失败历史对照。",
        "",
        "## 阶段5–6：未执行项和真实速度边界",
        "",
        "- 阶段5额外MLP未训练：大差低V至少2场景>5%不成立，至少一个真实上下文稳定收益也不成立；阶段2Ridge属于用户指定的最小预测器比较。阶段6新在线风险头/修正/三动作未实施。",
        "- 既有跨任务全集请求均值HHHH29.867s、HHH23.828s、HH17.867s及HH质量下降是历史背景，不是本轮3视频replay的速度。约1.2×当前freeze是用户提供目标；可核对的另一组真实A冻结记录为1.060–1.137×，含探针B/C/D为0.402–0.434×。不同配置/口径不混算。",
        "- 历史真实速度、DiT、探针额外成本、峰值显存保存于historical_online_results.csv；图中只有历史实测点。本轮请求/净加速/head开销留空，不把CPU重放、VAE解码、Ridge拟合耗时伪装成推理成本。单卡无SP负载统计，新head打包/还原与KV效果未验证。",
        "",
        "![历史速度质量](figures/speed_quality_pareto.png)",
        "",
        "## 防泄漏与局限",
        "",
        "- 未来分支/mu只作标签、分析、oracle提交；V/B/R只作offline选择。Ridge输入只读当前或过去draft、当前hidden投影、参考条件、同一步存在的邻接视频帧和坐标。未来draft、dense final、完整四步mask没有进入特征。整场景LOSO，邻近帧不跨训练测试。",
        "- d23及逐步S本身含未来信息，只用于分组与oracle策略；S3=L3恒等单列，不能宣称AUC优势。每个paired repair与Direct比较同token集合、同k、同分支、同预算。",
        "- 只有3个视频、每任务1个、8分支和seed0，跨任务留一场景迁移并不等于同任务泛化；hidden64投影丢信息。阴性结果否定当前预定方法选择，不能证明所有上下文预测器理论上不可能。",
        "- 运动匹配置信低的帧标失败，不强行解释。密集注意力来源分解仍暂缓。音频混杂未解决，不进入主方法。人工文字正确性、真实在线Sync变化和部署速度没有新证据。",
        "",
        "## 下一步是否需要实验",
        "",
        "- 为本轮预设规则下的论文选择，不需要继续Repair训练或在线调优。保留已有token异质性、约1.2×freeze的历史实测、上下文干预影响不确定性、相邻差不等于不确定性等证据，并给足各自实验范围。",
        "- 若论文仍要精确声称1.2×无质量下降，唯一必需补充是锁定最终freeze配置，在同一评测集、同硬件、含全部开销下复测速质；不能靠本轮oracle replay替代。重新开启Repair应先独立扩充同任务多视频，重新预注册，不能事后移动5%/50%门槛。",
        "",
        "## 产物与复现",
        "",
        "- audit.json/data_files.csv含全部原文件shape/dtype、mapping和哈希；risk*.csv与data/*risk*.npz含逐token及区域风险；metrics.csv/predictor_metrics.csv含全部预测器分组；method_comparison.csv含84重放与36局部提交质量；decision_table.csv固定门槛；figures/为PNG/PDF/SVG。",
        "- config_snapshot/保存配置、git差异、依赖与命令；predictor_checkpoints/15个LOSO Ridge。run.log合并实际脚本日志，原始日志各自保留。完整视频在jobs/及videos/，新数据从不覆盖原context_saturation产物。",
        "",
        "```bash",
        "cd /mnt/afs_1/charles/experiments/context_repair_decision_20261201",
        "CPU=/mnt/afs_1/charles/envs/vbench/bin/python",
        "GPU=/mnt/afs_1/charles/codes/5090/LightX2V-main/.venv_h3_runtime/bin/python",
        "OPENBLAS_NUM_THREADS=8 $CPU audit.py",
        "OPENBLAS_NUM_THREADS=8 $CPU risk.py",
        "OPENBLAS_NUM_THREADS=8 $CPU fit_predictors.py",
        "OPENBLAS_NUM_THREADS=8 $CPU score_predictors.py",
        "OPENBLAS_NUM_THREADS=8 $CPU supplement.py",
        "$CPU make_jobs.py",
        "CUDA_VISIBLE_DEVICES=0 MASTER_ADDR=127.0.0.1 MASTER_PORT=29701 RANK=0 WORLD_SIZE=1 LOCAL_RANK=0 $GPU decode.py",
        "$CPU evaluate.py --workers 4",
        "$CPU sync_eval.py",
        "$CPU aggregate.py",
        "$CPU local_video.py",
        "$CPU figures.py",
        "$CPU report.py",
        "$CPU verify.py",
        "```",
        "",
        "- 验证证据见verification.json和verification.log；每次GPU执行前先nvidia-smi检查，不动gpukeep或他人进程。",
    ]
    (WORK / "decision_report.md").write_text("\n".join(text) + "\n")
    end = text.index("## 阶段2：提交值与留一场景预测")
    (WORK / "risk_report.md").write_text("\n".join(text[:end]) + "\n")
    for name in ["head_metrics.csv", "training_history.csv", "head_feature_audit.json"]:
        if (PRIOR / name).exists():
            shutil.copy2(PRIOR / name, WORK / ("historical_" + name))
    manifest = []
    for path in (WORK / "jobs").glob("*/*/job.json"):
        m = json.loads(path.read_text())
        manifest.append(
            {
                "scene": m["scene"],
                "tag": m["tag"],
                "phase": m["phase"],
                "classification": m["classification"],
                "seed": m.get("seed", 0),
                "path": str(path.parent / "video.mp4"),
            }
        )
    csv_rows(WORK / "video_manifest.csv", manifest)
    print("REPORT_COMPLETE", len(quality), "quality rows", flush=True)


if __name__ == "__main__":
    main()
