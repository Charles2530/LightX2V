# 第一步上下文确认与已确认上下文引导：方法验证

- **推荐保留现有 token freeze，不把本轮两项机制组合为论文主方法。** 第一步参考修正没有在普通目标背景获得安全提交覆盖；后续可信来源引导只有很小且方向混合的草稿改善，未兑现额外跳步。最小线性上下文预测也未跨prompt稳定优于自身历史。
- 新实测完整请求均值：四步 29.527s，三步HHH 23.622s，freeze 25.695s，第一步 25.705s，后续引导 25.769s，联合 25.812s。当前freeze为dense的 1.149×，新增方案均未超过它的平均速度。
- 第一步全部实际提交占全片 0.338%，但排除关键帧时刻的背景达标提交为0；整条闭环平均多算 376 个目标token×步数。引导净新增达标平均 0.0018%全片，实际新增跳步为0。
- 需保留的局部适用结果：I05_SHIP第一步参考融合比freeze全局MUSIQ +2.080，局部 +0.374，请求变化 +11.2ms。
- 需保留的局部适用结果：F04_SHIP第一步参考融合比freeze全局MUSIQ +1.599，局部 +1.335，请求变化 +50.2ms。两prompt共享星舰参考，不能当作两个独立参考族的泛化；这更接近特定参考族的质量修正。
- 三步HHH平均更快，但各prompt质量差异明显；本轮只有每prompt两个seed，不能据此完成可靠的总体非劣证明。嘴/手只有训练机制样例，正式留出集不支持其跨prompt结论。

- 结论必须同时检查覆盖、留出质量和实际请求时间。当前结果只覆盖此处列明的24条正常dense轨迹；历史约1.2×另列，不混入新实测。
- 产物目录 `/mnt/afs_1/charles/experiments/context_confirm_guide_20261202`。飞书只读，论文计划v2 revision34，H3论文计划 revision578。原始75文件、72分支审计和工作区原有修改见audit。

## 一、主表：真实闭环

| 方法 | 第一步普通背景达标/全部实际提交 | 后续净新增达标占全片 | 质量 | 完整请求秒数 | 额外策略/打包开销 |
| --- | --- | --- | --- | --- | --- |
| 正常四步 | 0.000%（实际 0.000%） | 不适用 | MUSIQ 60.230（Δ 0.000）；局部 55.946；Laplacian Δ 0.00% | 29.527 ± 0.036 | 策略 0.0 ms；引导核 0.0 ms |
| 三步 HHH | 0.000%（实际 0.000%） | 不适用 | MUSIQ 58.813（Δ -1.417）；局部 55.615；Laplacian Δ -4.87% | 23.622 ± 0.026 | 策略 0.0 ms；引导核 0.0 ms |
| 现有 freeze | 0.000%（实际 0.000%） | 不适用 | MUSIQ 57.988（Δ -2.242）；局部 54.730；Laplacian Δ -7.79% | 25.695 ± 0.035 | 策略 6.5 ms；引导核 0.0 ms |
| freeze＋第一步参考修正 | 0.000%（实际 0.338%） | 不适用 | MUSIQ 58.908（Δ -1.323）；局部 55.158；Laplacian Δ -7.66% | 25.705 ± 0.030 | 策略 11.0 ms；引导核 0.0 ms |
| freeze＋后续可信引导 | 0.000%（实际 0.000%） | 0.002% | MUSIQ 57.931（Δ -2.299）；局部 54.581；Laplacian Δ -7.97% | 25.769 ± 0.032 | 策略 11.0 ms；引导核 52.0 ms |
| 两方法联合 | 0.000%（实际 0.338%） | -0.003% | MUSIQ 58.619（Δ -1.611）；局部 55.052；Laplacian Δ -7.90% | 25.812 ± 0.037 | 策略 15.0 ms；引导核 53.3 ms |
| 仅追加验证器诊断 | 0.000%（实际 0.000%） | 不适用 | MUSIQ 57.988（Δ -2.242）；局部 54.730；Laplacian Δ -7.79% | 25.685 ± 0.034 | 策略 10.7 ms；引导核 0.0 ms |

- 观察：全部新增方案和原freeze在本轮留出集上均未维持dense画质；不能称无损加速。请求均值按4prompt×2seed等权；±为各输入3次重复SD的均值，不是跨不同帧数视频的混合波动。所有额外匹配、修正、验证、引导和保存均计时。策略和打包为诊断计时，不能简单全算新增开销；实际差值以配对请求为准。引导核的CUDA event只测同mask注意力差分及相加，含在DiT中；特征/验证/打包另列。

## 二、设置、冻结参数与防泄漏

- spec-h3 `71b4e9dc`，单卡 RTX5090，1344×768，HHHH，90%稀疏 Sage2，LightVAE，原生tau .2/max .6/格点stride2/bucket1024/current sigma。四步video σ为1、.947368443、.857142866、.666666687、0；x0=x+σv。forward实际编号1–4，原实现索引0–3。原freeze在实际2/3后用当步−前步决定，提交当前草稿。
- train：T01_P1, I02_FACE, F01_CLAP, I04_BAKERY，各seed0/1。同prompt全部seed只属于一个split。
- calibration：T03_FACE, I01_P5, F02_RAMEN, F03_BAKERY，各seed0/1。同prompt全部seed只属于一个split。
- test：T04_TEXT, I03_ANIMAL, I05_SHIP, F04_SHIP，各seed0/1。同prompt全部seed只属于一个split。
- 测试参数冻结于 2026-12-02T11:14:05.472876+00:00。第一步固定 A2_local025；后续固定layers48/49、β=.75，保留原稀疏连接，q=1。训练/校准未显示稳定正净收益，仍测非零候选以得到其成本和负面结果。
- 三容限为 0.00467855, 0.00697464, 0.01098679，来自cal第3步Direct误差10/25/50分位，所有步共享。误差=96坐标均方差 /（当步草稿token范数中位数平方/96）；同组候选共享尺度。
- 候选及在线验证只读当前/过去draft、σ、任务给定参考；未来dense终值仅标签/评估，分支V/均值不用于在线。测试不选参数。A3/A4/A5都是96输入×96输出线性头9312参数，48000训练token；共同64维自身投影，A3额外32维为其冗余投影，A4额外32维为上下文。参数数相同，线性有效秩并不相同，具体见capacity_audit.csv；因此不能把细微差异纯归因于上下文，自身/上下文预测器结论限于本实现。
- 首尾参考前缀属于预先可见条件，正常编码后覆盖为保存的生成前前缀，用于消除参考编码漂移；编码和覆盖都在请求时间内。Dense闭环须与保存的同seed轨迹精确一致。
- 非零引导由原生Sage2输出＋同mask加权/未加权差分实现；QK沿用原量化，修正PV用BF16/FP32，与原FP8PV不同。β0原生旁路和配对位等检查单列。B4仅近位置匹配，未严格纹理配平。

## 三、第一步上下文确认

| 测试prompt | 候选 | 阈值前分桶前接受比例 | 实际接受精度 | 全部候选净新增达标 |
| --- | --- | --- | --- | --- |
| T04_TEXT | A1 | 0.000% | 无接受 | 0.000% |
| T04_TEXT | A2_same025 | 0.000% | 无接受 | 0.000% |
| T04_TEXT | A2_local025 | 0.000% | 无接受 | 0.000% |
| T04_TEXT | A2_adaptive | 0.000% | 无接受 | 0.000% |
| T04_TEXT | A3 | 0.000% | 无接受 | 0.000% |
| T04_TEXT | A4 | 0.000% | 无接受 | 0.000% |
| T04_TEXT | A5 | 0.000% | 无接受 | 0.000% |
| I03_ANIMAL | A1 | 0.000% | 无接受 | 0.000% |
| I03_ANIMAL | A2_same025 | 0.000% | 无接受 | -14.185% |
| I03_ANIMAL | A2_local025 | 0.148% | 98.82% | -14.595% |
| I03_ANIMAL | A2_adaptive | 0.000% | 无接受 | 0.246% |
| I03_ANIMAL | A3 | 0.000% | 无接受 | -15.952% |
| I03_ANIMAL | A4 | 0.000% | 无接受 | -16.700% |
| I03_ANIMAL | A5 | 0.000% | 无接受 | -16.590% |
| I05_SHIP | A1 | 0.000% | 无接受 | 0.000% |
| I05_SHIP | A2_same025 | 0.000% | 无接受 | 0.228% |
| I05_SHIP | A2_local025 | 0.417% | 93.53% | 0.200% |
| I05_SHIP | A2_adaptive | 0.000% | 无接受 | 0.272% |
| I05_SHIP | A3 | 0.000% | 无接受 | -1.229% |
| I05_SHIP | A4 | 0.000% | 无接受 | -1.231% |
| I05_SHIP | A5 | 0.000% | 无接受 | -1.231% |
| F04_SHIP | A1 | 0.000% | 无接受 | 0.000% |
| F04_SHIP | A2_same025 | 0.000% | 无接受 | 0.515% |
| F04_SHIP | A2_local025 | 1.795% | 83.87% | 0.480% |
| F04_SHIP | A2_adaptive | 0.000% | 无接受 | 0.601% |
| F04_SHIP | A3 | 0.000% | 无接受 | -1.613% |
| F04_SHIP | A4 | 0.000% | 无接受 | -1.605% |
| F04_SHIP | A5 | 0.000% | 无接受 | -1.610% |

- 观察：接受比例、候选净改善和真实分桶后的独立行数不可互换。A1是局部匹配距离的Direct接受；更强的原生全参考最近距离＋原生平滑见a1_native_test.csv。后者校准时三容限都无95%精度有效阈值。A2比较同位置、±2token位移和不同融合强度；错位A5保持相同训练权重。
- 三容限覆盖曲线见test_coverage_curves.csv；参考像素高纹理背景见texture_coverage.csv；排除已知关键帧时刻、静态/位移/遮挡代理及局部区域见test_coverage.csv。固定背景为左右边缘ROI，无语义分割；遮挡代理不是遮挡真值。

## 四、后续引导配对与来源对照

| 开发prompt | 对照 | 草稿误差降低 | 净新增占全片 | 新增达标 | 反而失准 |
| --- | --- | --- | --- | --- | --- |
| I02_FACE | B1 | 1.058% | 0.003% | 3 | 1 |
| I02_FACE | B2 | 1.030% | 0.003% | 5 | 3 |
| I02_FACE | B3 | 1.112% | 0.003% | 4 | 2 |
| I02_FACE | B4 | -0.269% | -0.005% | 2 | 5 |
| F01_CLAP | B1 | 0.491% | 0.000% | 0 | 0 |
| F01_CLAP | B2 | 0.533% | 0.000% | 0 | 0 |
| F01_CLAP | B3 | 0.518% | 0.000% | 0 | 0 |
| F01_CLAP | B4 | -0.717% | -0.005% | 0 | 2 |
| T03_FACE | B1 | 0.008% | 0.021% | 548 | 518 |
| T03_FACE | B2 | 0.011% | -0.021% | 556 | 586 |
| T03_FACE | B3 | 0.015% | -0.018% | 541 | 567 |
| T03_FACE | B4 | -0.044% | -0.019% | 591 | 618 |
| I01_P5 | B1 | 0.445% | -0.006% | 23 | 30 |
| I01_P5 | B2 | 0.453% | 0.003% | 39 | 36 |
| I01_P5 | B3 | 0.473% | -0.001% | 30 | 31 |
| I01_P5 | B4 | -0.206% | -0.005% | 33 | 39 |
| F02_RAMEN | B1 | 0.287% | -0.005% | 3 | 7 |
| F02_RAMEN | B2 | 0.316% | -0.001% | 4 | 5 |
| F02_RAMEN | B3 | 0.288% | -0.009% | 1 | 8 |
| F02_RAMEN | B4 | -0.308% | 0.000% | 7 | 7 |
| F03_BAKERY | B1 | 0.055% | 0.007% | 20 | 15 |
| F03_BAKERY | B2 | 0.082% | -0.008% | 18 | 24 |
| F03_BAKERY | B3 | 0.091% | 0.000% | 18 | 18 |
| F03_BAKERY | B4 | -0.066% | -0.004% | 13 | 16 |

- 观察：所有配对固定第2步状态、S/U、提交值、噪声、保留预算。B1置信度，B2同总增强量统一，B3同总增强量错位，B4未确认位置诊断。原有真实确认集合、第一步实际集合、精度oracle集合和完美值oracle集合分列pilot_metrics.csv。原精度oracle集合在I02/F01为空；oracle_perfect使用未来终值作强诊断，不能当在线结果。
- 校准后第3步额外验证阈值三个工作点均无95%精度有效接受，不能把小幅草稿变化写成已实现新增安全提交。closed_draft_effect.csv分列引导相对verify-only以及joint相对first的真实gain/harm；row_budget_attribution.csv列新增/退回token×步数，包含省1/2/3步。

## 五、上下文残差与自身预测

| prompt | 步 | 区域 | Direct | 自身A3 | 上下文A4 | 错位A5 | 自身相对Direct降低 | 上下文相对自身降低 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| T04_TEXT | 1 | all | 0.151282 | 0.157701 | 0.156653 | 0.156653 | -4.243% | 0.665% |
| T04_TEXT | 1 | background | 0.140802 | 0.146858 | 0.145641 | 0.145641 | -4.301% | 0.828% |
| T04_TEXT | 2 | all | 0.047631 | 0.046907 | 0.046846 | 0.046846 | 1.520% | 0.130% |
| T04_TEXT | 2 | background | 0.044125 | 0.044182 | 0.044228 | 0.044228 | -0.131% | -0.104% |
| T04_TEXT | 3 | all | 0.014531 | 0.014359 | 0.014342 | 0.014342 | 1.185% | 0.117% |
| T04_TEXT | 3 | background | 0.013398 | 0.013212 | 0.013189 | 0.013189 | 1.387% | 0.173% |
| I03_ANIMAL | 1 | all | 0.060167 | 0.062258 | 0.063003 | 0.063071 | -3.475% | -1.196% |
| I03_ANIMAL | 1 | background | 0.030808 | 0.033230 | 0.034404 | 0.034508 | -7.860% | -3.533% |
| I03_ANIMAL | 2 | all | 0.019065 | 0.019334 | 0.019459 | 0.019542 | -1.409% | -0.646% |
| I03_ANIMAL | 2 | background | 0.009047 | 0.009722 | 0.009911 | 0.009933 | -7.453% | -1.951% |
| I03_ANIMAL | 3 | all | 0.006478 | 0.006510 | 0.006539 | 0.006543 | -0.491% | -0.455% |
| I03_ANIMAL | 3 | background | 0.003347 | 0.003432 | 0.003467 | 0.003464 | -2.549% | -1.019% |
| I05_SHIP | 1 | all | 0.142804 | 0.144492 | 0.142950 | 0.143449 | -1.182% | 1.067% |
| I05_SHIP | 1 | background | 0.157177 | 0.159345 | 0.156894 | 0.157310 | -1.380% | 1.539% |
| I05_SHIP | 2 | all | 0.046567 | 0.045668 | 0.045920 | 0.045976 | 1.930% | -0.552% |
| I05_SHIP | 2 | background | 0.051404 | 0.050085 | 0.050398 | 0.050426 | 2.567% | -0.627% |
| I05_SHIP | 3 | all | 0.016969 | 0.016864 | 0.016866 | 0.016871 | 0.619% | -0.011% |
| I05_SHIP | 3 | background | 0.018674 | 0.018569 | 0.018589 | 0.018591 | 0.562% | -0.109% |
| F04_SHIP | 1 | all | 0.097592 | 0.100090 | 0.098673 | 0.099087 | -2.560% | 1.416% |
| F04_SHIP | 1 | background | 0.097553 | 0.100591 | 0.098697 | 0.099052 | -3.114% | 1.883% |
| F04_SHIP | 2 | all | 0.038998 | 0.038109 | 0.038305 | 0.038358 | 2.280% | -0.515% |
| F04_SHIP | 2 | background | 0.039429 | 0.038275 | 0.038510 | 0.038552 | 2.927% | -0.613% |
| F04_SHIP | 3 | all | 0.015023 | 0.014940 | 0.014975 | 0.014982 | 0.557% | -0.234% |
| F04_SHIP | 3 | background | 0.015106 | 0.015022 | 0.015064 | 0.015071 | 0.558% | -0.282% |

- 观察：此表是正常dense轨迹全片候选误差，不等于当前freeze剩余U误差；同一U上的C0/C1/C2/C3见heldout_mechanism_comparison.csv，机制训练探针另见mechanism_comparison.csv。机制probe用训练prompt，不能与留出结果合并声称泛化。未来分支仅审计与补充历史分析，没有作为在线输入。

## 六、相同预算质量与真实速度

- 固定5%全片背景掩码的第一步Direct/同位置参考/局部参考/自身/上下文/错位比较见jobs和quality_all.csv，掩码由当前可见参考距离选取，其余位置保持dense final，是oracle replay。该对照只隔离提交内容，不提供真实速度。完整原声视频及局部全时长视频保留。
- 真实闭环逐prompt请求均值、重复SD、DiT分步、峰值显存、额外策略/打包、实际active/context行数见per_prompt_results.csv与active_curves.csv。严格/宽松点是一次实测的质量敏感性，不以其单次耗时声称加速。三步HHH有同口径新实测。
- MUSIQ全局293×512/局部最长边512，16等距帧；像素L1/L2、灰度Laplacian全时长；DINO主体、CLIP背景、RAFT-small运动、FFT高频、美学和LUFS沿用既有CPU评测。seed间Δσ使用当前每prompt两seed，估计很不稳定，不能等价于原48评测×3seed的非劣验证。
- 嘴/手只在I02/F01机制对照；正式test无说话人，Sync不适用。机制Sync结果在sync_results.csv；不得把这些训练场景的局部变化写成跨prompt同步改善。

## 七、图与完整视频

![first_step_verified_coverage/figure.png](figures/first_step_verified_coverage/figure.png)

![coverage_error_curves.png](figures/coverage_error_curves.png)

![paired_guidance_net_gain.png](figures/paired_guidance_net_gain.png)

![full_request_latency/figure.png](figures/full_request_latency/figure.png)

![active_fraction.png](figures/active_fraction.png)

![speed_quality_pareto.png](figures/speed_quality_pareto.png)

![T04_TEXT_local_crops.png](figures/T04_TEXT_local_crops.png)

![I02_FACE_local_crops.png](figures/I02_FACE_local_crops.png)

![F01_CLAP_local_crops.png](figures/F01_CLAP_local_crops.png)

| 场景 | 比较类型 | 完整局部视频 |
| --- | --- | --- |
| I02_FACE | oracle replay | [查看完整原声对照](videos/I02_FACE_seed0_first_fixed_mouth.mp4) |
| I02_FACE | paired draft3 analysis | [查看完整原声对照](videos/I02_FACE_seed0_draft3_mouth.mp4) |
| I02_FACE | real inference | [查看完整原声对照](videos/I02_FACE_seed0_closed_mouth.mp4) |
| F01_CLAP | oracle replay | [查看完整原声对照](videos/F01_CLAP_seed0_first_fixed_hands.mp4) |
| F01_CLAP | paired draft3 analysis | [查看完整原声对照](videos/F01_CLAP_seed0_draft3_hands.mp4) |
| F01_CLAP | real inference | [查看完整原声对照](videos/F01_CLAP_seed0_closed_hands.mp4) |
| T04_TEXT | real inference | [查看完整原声对照](videos/T04_TEXT_seed0_closed_sign.mp4) |
| T04_TEXT | real inference | [查看完整原声对照](videos/T04_TEXT_seed0_speed_sign.mp4) |
| T04_TEXT | oracle replay | [查看完整原声对照](videos/T04_TEXT_seed0_first_fixed_sign.mp4) |
| I03_ANIMAL | real inference | [查看完整原声对照](videos/I03_ANIMAL_seed0_closed_subject.mp4) |
| I03_ANIMAL | real inference | [查看完整原声对照](videos/I03_ANIMAL_seed0_speed_subject.mp4) |
| I03_ANIMAL | oracle replay | [查看完整原声对照](videos/I03_ANIMAL_seed0_first_fixed_subject.mp4) |
| I05_SHIP | real inference | [查看完整原声对照](videos/I05_SHIP_seed0_closed_ship.mp4) |
| I05_SHIP | real inference | [查看完整原声对照](videos/I05_SHIP_seed0_speed_ship.mp4) |
| I05_SHIP | oracle replay | [查看完整原声对照](videos/I05_SHIP_seed0_first_fixed_ship.mp4) |
| F04_SHIP | real inference | [查看完整原声对照](videos/F04_SHIP_seed0_closed_ship.mp4) |
| F04_SHIP | real inference | [查看完整原声对照](videos/F04_SHIP_seed0_speed_ship.mp4) |
| F04_SHIP | oracle replay | [查看完整原声对照](videos/F04_SHIP_seed0_first_fixed_ship.mp4) |

- 观察：对照视频均保留完整时长，组合视频使用第一列音轨，各方法单独原声完整视频在closed目录。PNG仅用于同帧视觉核对。

## 八、局限、失败和判定

- 当前最小实现仅检验±2token低频参考匹配、线性候选、两层稀疏注意力增强，不能排除更强模型；不为弱结果继续叠加复杂模块。
- β0配对基线捕获曾错误继承非零β，断言拦截后修复并重跑全部cal；保留失败日志。没有带着错误数据进入test。
- B4未严格配平纹理，B3置信度接近时其对照强度较弱。正常S若未达精度、理想S若为空，其含义分别是确认器与精度要求，不能宣称引导已得到强验证。
- 验证状态：{"original_files_unchanged": 75, "original_branches_complete": 72, "repository_original_dirty_diff_unchanged": true, "normal_dense_trajectories": 24, "causal_feature_checks": [{"k": 1, "future_draft_perturbation_invariant": true}, {"k": 2, "future_draft_perturbation_invariant": true}, {"k": 3, "future_draft_perturbation_invariant": true}], "measured_main_requests": 168, "main_repeats": 3, "warmed_all_methods": true, "dense_endpoints_exact": true, "frozen_parameters_unchanged": true, "implementation_hashes_unchanged": true, "unique_media_full_decode_passed": 382, "media_paths": 480, "test_prompts": ["T04_TEXT", "I03_ANIMAL", "I05_SHIP", "F04_SHIP"], "limitations": ["Test has no talking face/clapping: mouth/hand are mechanism observations, not held-out generalization", "B4 source matching positional only, not strictly texture matched", "nonzero guidance correction PV differs from native FP8 PV; same sparse mask/QK; beta0 exact", "main repeat SD and seed variation reported separately; two seeds cannot establish population noninferiority"]}
- 最终推荐：现有freeze保持默认。若继续研究，必要的新实验仅是独立星舰以外参考族的第一步质量修正复核；在未获得普通背景安全覆盖或跨prompt引导净收益前，不继续堆叠复杂模块或训练大型head。

## 九、逐问题回答与下一步

- **第一步有纹理静态背景是否安全提交**：本轮未成立。排除关键帧时刻的固定背景ROI达标提交占全片 0.000000%；全部实际提交 0.3383%；测试精度迁移失效，且整轨迹平均目标token×步数增算 376。不作为第一步安全背景确认主方法。
- **已确认token能否带动其他token提前一步**：微小、混合、未兑现额外跳步。guide相对verify-only第3步净新增达标平均占全片 0.001770%；实际新增跳过token×步数 0。保留当前两层bias引导负面结果。
- **正确参考相对自身与错位是否稳定改善**：未跨prompt稳定。留出自身/上下文线性误差详见heldout_mechanism_comparison.csv；第2/3步上下文在3个参考prompt的全片误差未稳定优于自身。不升级为上下文residual主方法。
- **最佳方法**：保留现有freeze；星舰参考融合仅作质量特例。第一步在I05/F04改善freeze质量，但两prompt共享星舰参考、普通背景安全覆盖0、无净速度收益。不组合成两个主方法。
- **实际加速**：freeze 1.149x dense；first/guide/joint 1.149/1.146/1.144x。相对freeze请求增加 10.3/74.9/117.1ms。新增方法没有实测加速；同质量优越性未成立。
- 跨prompt一致的是新增机制没有额外目标token×步数收益；质量改善只集中在共享参考的星舰族。I03引导草稿误差下降，I05/F04反而微增，差异发生在残差/前向响应与覆盖，工程开销又进一步抵消速度。
- 本轮没有证明同等质量下新增方法更快。quality_frontier.csv仅列预定点的实际质量敏感性，n=2σ不稳、补充点单次时间不能用于显著速度声明。
