### 四、真实提交风险：低方差是否足以直接冻结

- 结论：分支风险 R 比 V 更能识别“终态集中但当前草稿偏离”的 token；这种离线信息尚未转化为稳定的局部画质收益。
- 定义：μ 为分支终态均值；V=mean||Y−μ||²；B=||μ−d||²；R=mean||Y−d||²；真实 dense 损伤 L=||Ydense−d||²。这里 V 使用 N 分母，所有平方指标除以 dense 最终 token 范数中位数平方，保存原值与 log1p。R=V+B 的最大原始误差为 2.84×10⁻¹⁴。
- 判据：评价标签为各场景、各步骤 L 超过全片 75 分位；1000 次 token 成对 bootstrap。可在线相邻差用 d(k)−d(k−1)。旧定义 S(k)=||d(k+1)−d(k)||²读取未来，且 S(3)=L(3)，其满分属于恒等关系。

| 场景 / k=3 | 自身相邻差 AUROC | V AUROC | R AUROC | R 的 AP |
| --- | --- | --- | --- | --- |
| 文字 | .703 | .762 | .819 | .649 |
| 人脸 | .730 | .811 | .852 | .668 |
| 拍手 | .748 | .786 | .832 | .642 |

- 观察：R 比因果相邻差高 .084–.122 AUROC。R 的 95% token-bootstrap 区间分别为 [.815,.822]、[.848,.855]、[.828,.837]；这反映视频内 token 波动。

| 第 2 步极端集合 | token 数 | 高损伤比例 | V AUROC | R AUROC |
| --- | --- | --- | --- | --- |
| 文字大 S 低 V | 2629 | 64.1% | .459 | .690 |
| 人脸大 S 低 V | 434 | 34.6% | .569 | .658 |
| 拍手大 S 低 V | 354 | 37.0% | .535 | .607 |

- 观察：文字大差低 V 中仍有较高直接提交损伤，低 V 本身不足以支持直接提交。此表沿用步骤对应的未来 S，仅用于诊断。

![risk_quadrants](figures/risk_quadrants.png)

- 观察：文字第 2 步的低 V token 可同时具有较大冻结损伤，需要把方差与草稿偏差分开。

![risk_replay_local](figures/risk_replay_local.png)

- 观察：30% / 50% 固定预算的 R-only 与 S-only 局部 MUSIQ 最大差仅 0.36σ，局部 Laplacian 最大差 0.52σ；文字 50% 全图 MUSIQ 有 +1.08σ，招牌仅 +0.23σ。

### 五、Repair Commit：oracle 上限、简单预测器与轻量头

- 结论：oracle 修正上限存在，但简单邻居、参考拷贝和小 residual head 没有稳定复现；对应上下文打乱后，性能也没有稳定恶化。
- 第 2 步文字招牌的大 S 低 V 集合为 1802 个 token，占招牌 12.64%；oracle μ 使到 dense 终态的平均损伤降低 55.5%，92.23% token 得到改善。

| 场景 / 第 2 步区域 | Direct | Oracle μ | 空间加权 | 自身 MLP | 上下文 MLP | 打乱上下文 MLP |
| --- | --- | --- | --- | --- | --- | --- |
| 文字招牌 | .06596 | .02936 | .2291 | .06477 | .06590 | .06590 |
| 人脸嘴部 | .04218 | .01661 | .1857 | .04191 | .04230 | .04195 |
| 拍手手部 | .03969 | .02018 | .1534 | .03987 | .03947 | .03957 |

- 观察：指标为相同选集到 dense 的归一化平方损伤。嘴部和手部交集仅 10 / 63 个 token；文字集合更大。oracle 收益并未自动变成邻居重建能力。

- 简单预测器：同帧八邻居均值、距离加权、最近邻与局部线性回归；参考同位置、局部最近邻与融合；前后帧及均值；上下文变化残差。随机邻居、参考错位、时间错位作为对照。
- 轻量头：当前 hidden 固定投影 64 维，视觉自身头 4.61 万参数、上下文头 10.44 万参数；LayerNorm→128 维 MLP→96 维残差。三个整视频轮换训练/验证/测试，六个头均在第 1 epoch 取得最佳验证结果；每次训练循环 0.27–1.01 秒，特征构造另计。
- 同预算 replay：上下文头相对 R-direct 的局部 MUSIQ（30% / 50%）为文字 −0.02 / +0.01σ、人脸 +0.07 / −0.07σ、拍手 −0.07 / −0.30σ。该轮停止于离线与 replay，后续在线验证另见下文。

![head_training](figures/head_training.png)

- 观察：小头未形成持续的留出视频改善；增加上下文与打乱对照之间没有稳定差距。

![head_replay_quality](figures/head_replay_quality.png)

- 观察：oracle 与轻量头的局部质量结果方向混合；分支期望平方风险、dense 保真误差和 MUSIQ 分别判断。

#### 预先固定规则下的主线筛选

- 统一改用固定 latent d23 的前 25% 与 V 的后 25% 交集，分母为全部目标视频 token；这一口径与之前像素 d23 的 33.39% 招牌比例不同。

| 判断 | 文字 | 人脸 | 拍手 | 结论 |
| --- | --- | --- | --- | --- |
| 大差低 V 最大全片占比 | 5.96% | 4.14% | 2.67% | 至少两场景 >5% 未满足 |
| LOSO 最佳 oracle 收益恢复 | 18.5% | −0.41% | −3.91% | 50% 标准未满足 |
| 大差低 V oracle 风险最大降低 | 71.1% | 79.9% | 79.7% | 存在理论修正空间 |

- 观察：留一场景 ridge 没有在三个测试场景恢复足够 oracle 收益，当前不支持 Contextual Repair 作为通用主方法。
- 需保留的局部正结果：F01 解析修正在实际 28.61% 提交时，可匹配 R-direct 在 17.63% 提交时的四项全局/局部指标，多提交 10.98 个百分点；该现象未跨场景复现。

![decision_oracle_recovery](figures/decision_oracle_recovery.png)

- 观察：最好的非 oracle 恢复主要来自文字第 2 步的自身 ridge，上下文组合未稳定超过它。

![decision_budget_quality](figures/decision_budget_quality.png)

- 观察：20%–50% replay 比较提交内容与预算，实际行长度受 1024 分桶影响。

#### 风险判据 50% 重放：完整原声对照

| 场景 | 完整时长视频 |
| --- | --- |
| T04_TEXT | ![context_confirmation_20261201_T04_TEXT_风险判据_50%_重放](videos/context_confirmation_20261201_T04_TEXT_风险判据_50%_重放.mp4) |
| I02_FACE | ![context_confirmation_20261201_I02_FACE_风险判据_50%_重放](videos/context_confirmation_20261201_I02_FACE_风险判据_50%_重放.mp4) |
| F01_CLAP | ![context_confirmation_20261201_F01_CLAP_风险判据_50%_重放](videos/context_confirmation_20261201_F01_CLAP_风险判据_50%_重放.mp4) |

- 观察：固定预算后，风险判据与均值修正的局部收益没有跨三个区域一致。

#### 轻量头修正对照：完整原声对照

| 场景 | 完整时长视频 |
| --- | --- |
| T04_TEXT | ![contextual_repair_20261201_T04_TEXT_轻量头修正对照](videos/contextual_repair_20261201_T04_TEXT_轻量头修正对照.mp4) |
| I02_FACE | ![contextual_repair_20261201_I02_FACE_轻量头修正对照](videos/contextual_repair_20261201_I02_FACE_轻量头修正对照.mp4) |
| F01_CLAP | ![contextual_repair_20261201_F01_CLAP_轻量头修正对照](videos/contextual_repair_20261201_F01_CLAP_轻量头修正对照.mp4) |

- 观察：完整时长局部对照包含 Direct、oracle 与真实预测器，可观察笔画、嘴形和手指纹理。

#### 固定规则第 2 步修正：完整原声对照

| 场景 | 完整时长视频 |
| --- | --- |
| T04_TEXT | ![context_repair_decision_20261201_T04_TEXT_固定规则第_2_步修正](videos/context_repair_decision_20261201_T04_TEXT_固定规则第_2_步修正.mp4) |
| I02_FACE | ![context_repair_decision_20261201_I02_FACE_固定规则第_2_步修正](videos/context_repair_decision_20261201_I02_FACE_固定规则第_2_步修正.mp4) |
| F01_CLAP | ![context_repair_decision_20261201_F01_CLAP_固定规则第_2_步修正](videos/context_repair_decision_20261201_F01_CLAP_固定规则第_2_步修正.mp4) |

- 观察：oracle 改善与非 oracle 可恢复收益存在差距，部分局部外观改善未转化为全局一致结果。
