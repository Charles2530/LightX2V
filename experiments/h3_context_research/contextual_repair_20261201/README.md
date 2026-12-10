# Contextual Repair and Commitment · 上下文修正后确认

- **结论：oracle修正上限存在；本轮简单预测器和小residual head未在完整视频分离测试中稳定复现收益，打乱上下文也没有稳定削弱收益。判为情况C的受限实验结果，不进入在线三动作推理。**
- 文字k2“大差低V”招牌区域1802个token，占招牌12.64%；oracle均值的归一化平方损伤0.06596→0.02936，下降55.5%。这支持研究修正提交，但不证明分支均值可在线取得。
- 视觉自身小头在该区域仅改善约1.8%，加入上下文版约0.08%；在其他场景/步骤也未稳定优于Direct Commit。随机/打乱对照有时更好，尚未显示对应上下文带来可靠增益。
- 六个轻量头已训练并保存。只有三个视频，每折训练/验证/测试各一段且任务不同；结果同时受样本量、域差异及64维hidden投影限制，不能推出所有residual head都无效。
- 下文分为dense oracle analysis、带隔离测试预测器的oracle replay；没有真实冻结推理、在线加速比或速度收益。9次额外DiT前向仅用于观测hidden，未生成新分支。

## 设置、数据与定义

- 固定H3四步HHHH、Euler、90%稀疏Sage2、patch Linear、LightVAE、seed0、1344×768、单张RTX5090。两张空闲5090分别承担独立单卡观测/解码，没有SP。无音频特征、LoRA、动态Support。
- 原始72分支只读来自`/mnt/afs_1/charles/experiments/context_saturation_20261130/`；本轮全部脚本和新产物在当前目录。配置保存在config.json，仓库spec-h3提交为71b4e9dc03ac842ab6fa0743abb0410f7506a439；未提交或推送。

|场景|帧数|目标token|条件排除行|每步分支|有效步骤|
|---|---:|---:|---:|---:|---|
|T04_TEXT|243|72576|0|8|k1/k2/k3|
|I02_FACE|192|57456|1008|8|k1/k2/k3|
|F01_CLAP|124|37296|2016|8|k1/k2/k3|

- 观察：总计3×3×8=72分支；四步dense草稿逐元素对齐。token为24物理通道×2×2 patch，共96坐标。统计只包含目标视频token，不含条件帧、文本和音频。k1/2/3/4对应原snapshots[0/1/2/3]，原分支b0…b7对应数学b1…b8。
- d(k)为当前clean draft；Y(b,k)为从k步重新加噪后继续采样的分支终态；Ybar为8分支均值；Y_dense为原始稠密终态。B=||Ybar−d||²，V=mean_b||Y−Ybar||²，R=mean_b||Y−d||²，L=||Y_dense−d||²，S=||d(k+1)−d(k)||²。V使用ddof0。
- 距离原值保留；平方距离统一除以D=(median_i||Y_dense_i||)²，median采用FP64 torch lower median。另保存归一化值的log1p和原值的log1p；预测器、小头和重放距离表同样附原值/log1p列；L2为sqrt(归一化平方距离)，先逐token开方再平均。
- R=V+B：最大原值绝对误差2.842e-14，各步平均绝对误差的最大值1.522e-15，最大相对误差4.704e-16；完整逐场景/步误差见identity_checks.csv。
- **S使用未来草稿，S3=L3完全相同。S的AUROC=1、S选集和replay均不能当作在线判据证据。** risk_metrics.csv复用已核验的S/V/R与因果相邻差对L75标签的AUROC/AP、1000次成对token bootstrap、Spearman及召回统计；原计算位置在oracle_targets.json。
- 固定ROI：招牌x=.27–.68,y=.025–.50；嘴x=.425–.54,y=.51–.66；手x=.35–.65,y=.13–.72；背景x<.24或x≥.8。ROI贯穿完整时长，是固定矩形而非跟踪结果。

## 简单修正与负对照 · dense oracle analysis

- 空间：同帧3×3八邻居均值及1/距离加权，排除中心。边界reflect。参考：任务中可见的首/尾条件，固定对应位置与3×3窗口最近邻；最近邻只按当前draft匹配，双关键帧按时间选择最近锚点。
- 时间：前一latent帧、后一latent帧、双向均值；边界使用唯一相邻帧。这里的前后是视频时间，所有帧的当前草稿在同一次去噪中已同时存在，不读取后续去噪步骤。
- 残差：k2/k3计算邻居或相邻帧在当前与前一步的变化，均匀/空间距离权重汇聚后加到当前draft；k1没有前一步，残差对照退化为zero repair。当前数据未保存原生sparse block map，未用稠密注意力归因冒充该权重。
- 负对照：随机同帧远处非邻居、单视频同帧空间打乱（batch=1）、偏移约1/3时长的错误时间、参考打乱、残差打乱；均固定随机种子。
- 每个预测器的z及z−d保存在data/<scene>/predictors_k*/；输入不包含Ybar、分支终态、Y_dense、后续draft。oracle预测器是唯一明确例外。分析选集S高∩V低依赖未来，仅用来评价，未输入预测器。

|场景|k|重点区域|token数|占区域|Direct损伤|Oracle损伤|空间加权|参考局部NN|残差加权|
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
|T04_TEXT|1|sign|971|6.81%|0.1632|0.1141|0.2206|—|—|
|T04_TEXT|2|sign|1802|12.64%|0.0660|0.0294|0.2291|—|0.1246|
|T04_TEXT|3|sign|306|2.15%|0.0200|0.0168|0.1649|—|0.0301|
|I02_FACE|1|mouth|2|0.18%|0.1147|0.0420|0.1534|0.2166|—|
|I02_FACE|2|mouth|10|0.88%|0.0422|0.0166|0.1857|0.3066|0.0633|
|I02_FACE|3|mouth|30|2.63%|0.0181|0.0122|0.2070|0.3404|0.0315|
|F01_CLAP|1|hands|18|0.29%|0.0969|0.0133|0.1374|0.3106|—|
|F01_CLAP|2|hands|63|1.01%|0.0397|0.0202|0.1534|0.5108|0.0799|
|F01_CLAP|3|hands|70|1.13%|0.0207|0.0152|0.2381|0.5999|0.0269|

- 观察：oracle可降低部分高风险局部误差；简单预测器均未在这些重点局部优于当前draft。人脸嘴部k1/k2只有2/10个token，拍手手部k1/k2只有18/63个，不能把小集合结果写成稳定泛化。文字招牌k2集合较大，收益更值得后续验证。全图、背景及所有预测器的L2、到Ybar与到dense误差见predictor_errors.csv。
- 解码实验只替换同一S高低V集合，其余token保持dense终态，音频固定dense。像素L1/L2范围0–1，逐帧RGB坐标平均；高频误差为归一化灰度Laplacian与dense的L1差。局部MUSIQ取完整时长均匀16帧；MUSIQ升高不等于文字正确率或口型同步改善。oracle均值最小化条件分支期望平方误差，不保证更接近这一条dense终态，因而同预算全图损伤也可能增加。

## 轻量residual head · 按完整视频隔离

- 先通过oracle修正误差门槛，再进行9次观测前向，三个场景k1/k2/k3的草稿均与原始保存值逐元素相同。捕获最后一层、输出norm之前的hidden，用固定Rademacher投影压到64维；投影不使用标签学习。
- v1输入当前hidden64、draft96、当前与前一步draft差96、sigma及是否有前一步标志；v2增加同帧环邻居hidden的均值/最大/距离均值、相邻视频帧hidden均值、可见参考latent、draft与空间均值的差及参考存在标志。
- 两版都为LayerNorm→Linear128→SiLU→Linear96，预测残差Ybar−d；参数量分别46052/104422。未加音频。来源coverage/value novelty与原生稀疏map没有完整保存，未制作不等价的v3；本轮不能覆盖完整hidden/来源特征版本。
- 每折1视频训练、1视频验证、1视频测试，循环三折；split与checkpoint分别保存。训练每步最多21846个token，标准化特征仅在训练视频拟合；残差按训练视频各通道尺度标准化，用SmoothL1。AdamW lr=.001、wd=.001、batch2048、最多40epoch，patience6。
- 六折均在第1个epoch取得最低验证损失，随后6epoch未改善；保存最佳权重，7epoch为实际训练循环数。训练循环耗时0.27–1.01秒，不含CPU特征构造/文件读写；预测计时也不含完整特征提取，不能用来推算净加速。

|测试视频|k|区域|Direct损伤|Oracle损伤|v1损伤|v2损伤|v2打乱损伤|
|---|---:|---|---:|---:|---:|---:|---:|
|T04_TEXT|1|sign|0.16316|0.11411|0.15908|0.16246|0.16247|
|T04_TEXT|2|sign|0.06596|0.02936|0.06477|0.06590|0.06590|
|T04_TEXT|3|sign|0.02003|0.01683|0.02060|0.02009|0.02009|
|I02_FACE|1|mouth|0.11468|0.04198|0.11931|0.11900|0.11562|
|I02_FACE|2|mouth|0.04218|0.01661|0.04191|0.04230|0.04195|
|I02_FACE|3|mouth|0.01806|0.01217|0.01767|0.01777|0.01771|
|F01_CLAP|1|hands|0.09688|0.01334|0.09806|0.09698|0.09687|
|F01_CLAP|2|hands|0.03969|0.02018|0.03987|0.03947|0.03957|
|F01_CLAP|3|hands|0.02071|0.01522|0.02170|0.02080|0.02075|

- 观察：v2对齐与打乱上下文差异很小，部分设置打乱后更好；v1在文字k2招牌仅约1.8%改善，拍手部分设置反而变差。残差MAE、cosine、到Ybar/dense误差及1000次token bootstrap配对区间见head_metrics.csv和head_paired_gains.csv。token区间不表示跨prompt显著性。

![训练曲线](training_curves.png)

## 同预算三动作重放 · oracle replay

- A用未来S选集并直接提交；B用oracle R选集直接提交；C同一R选集提交oracle均值；D同一R选集提交简单上下文预测。D的预测器逐步在另一校准视频按到Ybar的平均误差选择，未用测试视频调优。
- E为三动作oracle：V低的token才有资格冻结；B低直接提交、B高提交oracle均值，其余Active。B界值为校准视频该步中位数，低V界值为转移的60%分位规则；测试V的分位仍来自oracle，不宣称泛化或可部署。训练/校准/测试按视频划分见splits.json。
- 各步累计冻结数量完全相同；1024活跃行分桶使实际最终比例略低30%/50%。Support沿用stride2空间1/4格点与最近1024桶，按下一节点当前sigma和原始epsilon0加噪；所有未冻token保持原dense轨迹。Support没有再过模型，不能说明真实KV影响或加速。
- 另对比同一R选集的v1、v2及v2随机/打乱/错误时间预测；R仍是oracle，故即使提交值可在线计算，整条replay也不是实际在线方法。

|场景|目标|方法|实际冻结|全图MUSIQ|局部MUSIQ|相对R-direct局部Δσ|局部像素L1|局部高频误差|全图latent损伤|
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
|T04_TEXT|30%|A_S_direct|29.45%|61.15|55.85|-0.162|0.01444|0.03113|0.01285|
|T04_TEXT|30%|B_R_direct|29.45%|63.87|56.99|0.000|0.01942|0.03347|0.01403|
|T04_TEXT|30%|C_R_oracle|29.45%|63.53|57.45|0.065|0.01661|0.03109|0.01466|
|T04_TEXT|30%|D_R_context|29.45%|64.11|56.72|-0.039|0.02904|0.03681|0.02473|
|T04_TEXT|30%|E_three_oracle|29.45%|63.81|59.97|0.424|0.02196|0.03341|0.01378|
|T04_TEXT|30%|H_R_head_v1|29.45%|63.37|57.20|0.030|0.01947|0.03358|0.01430|
|T04_TEXT|30%|H_R_head_v2|29.45%|63.87|56.85|-0.021|0.01941|0.03346|0.01403|
|T04_TEXT|50%|A_S_direct|49.21%|58.34|56.12|-0.211|0.01889|0.03368|0.02403|
|T04_TEXT|50%|B_R_direct|49.21%|63.25|57.60|0.000|0.02567|0.03667|0.02639|
|T04_TEXT|50%|C_R_oracle|49.21%|63.14|59.63|0.288|0.02170|0.03407|0.02769|
|T04_TEXT|50%|D_R_context|49.21%|61.05|55.38|-0.316|0.03832|0.04048|0.04425|
|T04_TEXT|50%|E_three_oracle|49.21%|61.98|60.94|0.475|0.02704|0.03606|0.02621|
|T04_TEXT|50%|H_R_head_v1|49.21%|63.57|57.73|0.019|0.02569|0.03688|0.02682|
|T04_TEXT|50%|H_R_head_v2|49.21%|63.27|57.70|0.014|0.02568|0.03675|0.02638|
|I02_FACE|30%|A_S_direct|28.71%|74.00|26.27|-0.317|0.01012|0.03155|0.00367|
|I02_FACE|30%|B_R_direct|28.71%|74.02|26.51|0.000|0.01031|0.03191|0.00362|
|I02_FACE|30%|C_R_oracle|28.71%|74.05|26.55|0.057|0.01015|0.03173|0.00323|
|I02_FACE|30%|D_R_context|28.71%|74.26|26.34|-0.228|0.01068|0.03208|0.01876|
|I02_FACE|30%|E_three_oracle|28.71%|74.01|26.23|-0.379|0.01103|0.03221|0.00378|
|I02_FACE|30%|H_R_head_v1|28.71%|74.00|26.41|-0.129|0.01030|0.03190|0.00388|
|I02_FACE|30%|H_R_head_v2|28.71%|73.94|26.56|0.067|0.01030|0.03190|0.00374|
|I02_FACE|50%|A_S_direct|48.32%|73.93|26.65|0.356|0.01020|0.03167|0.00764|
|I02_FACE|50%|B_R_direct|48.32%|73.99|26.39|0.000|0.01073|0.03206|0.00754|
|I02_FACE|50%|C_R_oracle|48.32%|74.00|26.38|-0.017|0.01041|0.03174|0.00707|
|I02_FACE|50%|D_R_context|48.32%|74.68|26.87|0.652|0.01181|0.03249|0.03001|
|I02_FACE|50%|E_three_oracle|48.32%|73.97|26.53|0.183|0.01237|0.03246|0.00792|
|I02_FACE|50%|H_R_head_v1|48.32%|74.00|26.76|0.498|0.01068|0.03196|0.00810|
|I02_FACE|50%|H_R_head_v2|48.32%|74.05|26.34|-0.071|0.01068|0.03204|0.00783|
|F01_CLAP|30%|A_S_direct|28.61%|69.38|40.95|-0.080|0.00881|0.01901|0.00433|
|F01_CLAP|30%|B_R_direct|28.61%|69.36|41.08|0.000|0.00931|0.01946|0.00393|
|F01_CLAP|30%|C_R_oracle|28.61%|69.34|40.74|-0.211|0.00913|0.01924|0.00367|
|F01_CLAP|30%|D_R_context|28.61%|69.97|40.85|-0.144|0.00950|0.01960|0.01268|
|F01_CLAP|30%|E_three_oracle|28.61%|69.14|40.63|-0.276|0.01003|0.01975|0.00380|
|F01_CLAP|30%|H_R_head_v1|28.61%|69.56|40.92|-0.098|0.00946|0.01957|0.00631|
|F01_CLAP|30%|H_R_head_v2|28.61%|69.28|40.98|-0.066|0.00931|0.01945|0.00402|
|F01_CLAP|50%|A_S_direct|47.83%|69.32|40.89|-0.235|0.00908|0.01924|0.00924|
|F01_CLAP|50%|B_R_direct|47.83%|69.44|41.28|0.000|0.01006|0.01974|0.00881|
|F01_CLAP|50%|C_R_oracle|47.83%|69.40|40.97|-0.189|0.00985|0.01967|0.00814|
|F01_CLAP|50%|D_R_context|47.83%|70.35|40.80|-0.294|0.01060|0.02016|0.02434|
|F01_CLAP|50%|E_three_oracle|47.83%|69.41|40.70|-0.354|0.01172|0.02045|0.00828|
|F01_CLAP|50%|H_R_head_v1|47.83%|69.57|40.80|-0.292|0.01035|0.02004|0.01306|
|F01_CLAP|50%|H_R_head_v2|47.83%|69.45|40.79|-0.299|0.01012|0.01979|0.00898|

- 观察：本轮v2对R-direct的局部MUSIQ差（30%/50%）为文字−0.02/+0.01σ、人脸+0.07/−0.07σ、拍手−0.07/−0.30σ；打乱有时更好。三动作oracle在文字为+0.42/+0.48σ，但人脸/拍手方向不稳定。完整表与负对照见replay_results.csv；sigma来自旧实验保存的dense seed0/1/2，本轮同decoder重新解码评测，主结果仍全部seed0。像素误差与局部MUSIQ可能方向不同，不能只挑单个指标宣布方法成立。

![固定预算质量](freeze_ratio_quality.png)

![动作分布](assets/action_maps.png)

- 动作按全区域分母统计，Direct+Repair+Active=1；逐区域数值见action_ratios.csv及head_action_ratios.csv，逐步累计数量与Support行数见replay_curves.csv及head_replay_curves.csv，完整逐步三动作比例见action_curves.csv。

## 下一阶段判断

- 条件1通过：oracle修正降低了足够多文字招牌token的提交误差，不能把“大差低V”一概视为方差估计假象。但这只是所用随机续采分布下的上限，不等同于证明终值可由轻量上下文模型确定。
- 条件2–4没有共同满足：简单上下文预测器未优于Direct；小头增益不跨视频/步骤稳定；对应上下文的打乱没有持续破坏收益。按情况C记录oracle上限与未复现结果，暂不把Repair Commit作为可部署主贡献。
- 未执行第七、八部分在线采样。没有在线risk、真实S-only/R-only/三动作速度、峰值显存、Sync-C/Sync-D或主体一致性结果；这些测量依赖在线门槛。没有把未来分支R、均值或完整四步mask送入预测器。
- 若继续，优先扩充独立prompt和同任务多视频，再评估保留更多hidden维度；本轮不继续加手工规则，不训练更复杂网络。

## 图、完整视频与文件

![四象限](quadrant_scatter.png)

![修正收益](repair_gain_heatmap.png)

![T04_TEXT局部16帧对比](assets/T04_TEXT_local_grid.png)

[T04_TEXT完整时长局部对比（保留原声）](videos/T04_TEXT_repair_comparison.mp4)

![I02_FACE局部16帧对比](assets/I02_FACE_local_grid.png)

[I02_FACE完整时长局部对比（保留原声）](videos/I02_FACE_repair_comparison.mp4)

![F01_CLAP局部16帧对比](assets/F01_CLAP_local_grid.png)

[F01_CLAP完整时长局部对比（保留原声）](videos/F01_CLAP_repair_comparison.mp4)

- 独立全分辨率视频共288条，含144条简单预测/直接/oracle选集提交、45条小头选集提交、90条重放和9条dense参考；每条视频的路径与配置见video_manifest.csv。局部网格另3条，不裁时长。

|文件|内容|
|---|---|
|oracle_targets.json、data/|每场景每步的draft、Ybar、V/B/R/L/S及原始/归一化/log1p值；预测z和correction|
|identity_checks.csv|R=V+B最大/平均/相对误差|
|predictor_errors.csv|简单预测器及零/随机/打乱/错位对照的全部区域误差|
|risk_metrics.csv、quadrant_statistics.csv|L标签预测质量及象限统计，含1000次token bootstrap|
|head_metrics.csv、head_paired_gains.csv|隔离测试小头误差、残差MAE/cosine、负对照及配对区间|
|predictor_checkpoints/、splits.json|六个轻量头、训练参数、三个完整视频split|
|replay_results.csv、local_quality_table.csv|解码后的全图和局部质量、误差；均非在线结果|
|jobs/、videos/、video_manifest.csv|288条完整音视频和3条局部网格，latent及逐帧/逐格点指标|
|stage_decision.json|在线门槛与不进入在线的判断|
|verification.json、issues.md|数值、只读、无未来输入、音视频解码核验及失败记录|

## 复现命令

```bash
cd /mnt/afs_1/charles/experiments/contextual_repair_20261201
CPU=/mnt/afs_1/charles/envs/vbench/bin/python
GPU=/mnt/afs_1/charles/codes/5090/LightX2V-main/.venv_h3_runtime/bin/python
$CPU prepare.py
$CPU setup_analysis.py
$CPU analyze_predictors.py
$CPU make_replays.py
$CPU archive_sigma.py
$CPU oracle_gate.py
# 先读oracle_gate.json；仅oracle修正收益成立时捕获特征及训练
CUDA_VISIBLE_DEVICES=0 MASTER_ADDR=127.0.0.1 MASTER_PORT=29691 RANK=0 WORLD_SIZE=1 LOCAL_RANK=0 $GPU capture_hidden.py
CUDA_VISIBLE_DEVICES=0 $GPU train_heads.py
$CPU add_head_replays.py
$CPU diagnose_heads.py
CUDA_VISIBLE_DEVICES=0 MASTER_ADDR=127.0.0.1 MASTER_PORT=29692 RANK=0 WORLD_SIZE=1 LOCAL_RANK=0 $GPU decode.py
$CPU evaluate.py --workers 4
$CPU make_report.py
$CPU export_distances.py
$CPU plot_results.py
$CPU local_videos.py
$CPU write_readme.py
$CPU verify.py
```

- 每次使用GPU前先确认空闲，勿动gpukeep或他人进程。准备、预测、重放等依赖步骤顺序执行。已有完成标记会跳过解码/评测；更改算法时须明确隔离旧结果。

## 失败与限制

- 初次预测分析与目标NPZ重写并发启动，读取到不完整新文件；顺序重跑后完成，源72分支未改。详见issues.md。
- 简单上下文外推不成立；小头跨任务迁移不稳定、早停在第1epoch最佳，未复现oracle修正。未因失败而调测试视频阈值或增加规则。
- 64维投影与单视频训练是本轮最小验证的限制；没有用假的attention coverage填补缺失v3，不能把失败归因为某一具体信息源。
- 最终验收见verification.json：原始75个latent、仓库受跟踪文件哈希、预测器未来draft扰动检查、split隔离、同预算和Support、291条完整音视频解码。
