### 九、方法选择与下一步

- **论文主线建议：停止 Repair，保留现有 token freeze。** token 计算需求有明显异质性，相邻步差能带来实际速度收益；上下文干预影响方差，但当前修正、第一步确认和后续引导尚未形成通用在线增量。
- 最佳动作：当前默认沿用已有因果相邻步差判断，提交当步草稿；未通过在线阈值的位置继续 Active。新 Repair 的严格校准点没有额外安全覆盖。
- 上下文来源：机制证据以空间邻居和参考最稳定；可部署预测上，自身历史与加入上下文均未跨 prompt 稳定改善。时间对齐预测不稳定，音频有分布混杂，暂不纳入主方法排序。
- 质量定位：星舰参考族可保留为局部质量修正发现；新增方法目前没有跨 prompt 同质量更快的证据。三步 HHH 需始终作为真实速度竞争基线。
- 仍需补充的决定性验证：只有出现独立 prompt 上稳定的上下文对自身增益，再扩大训练；若继续第一步方法，先验证新参考族和普通有纹理背景的安全覆盖；若继续后续引导，先取得超出错位/统一增强的实际新增跳步。

### 十、局限与待验证

- 分支均值对应每个未来节点重新加噪的随机分布，与同 seed 的确定性 Euler 终态不同；本汇总分别报告分支风险、dense 保真误差与视频画质。
- 早期三场景只各一个视频，token bootstrap 反映视频内部波动；最新测试每 prompt 仅两个 seed，Δσ 与非劣判断仍不稳定。
- 当前线性模型虽匹配参数和训练预算，有效秩仍不同；轻量 MLP 使用 hidden 投影。负结果约束这些实现，尚未排除更强预测器。
- 正式留出集缺少独立说话人和拍手 prompt；同步及嘴/手图仅是机制样例。邻近未确认来源对照未严格匹配纹理，注意力来源占比实验暂缓采用。

### 十一、复现与产物

- 本次汇总材料：`/mnt/afs_1/charles/codes/5090/LightX2V-main/experiments/feishu_sync_20261205/`。包含各主题 Markdown、来源映射、上传回执与读回记录。
- 原始基线与相邻轨迹：`/mnt/afs_1/charles/experiments/minimax_h3/token_saturation_20261126/`、`/mnt/afs_1/charles/experiments/minimax_h3/same_trajectory_20261126/`。
- 分支与上下文干预：`/mnt/afs_1/charles/experiments/context_saturation_20261130/`，72 个续采分支、草稿、终态、干预结果和完整视频。
- 风险与提交上限：`/mnt/afs_1/charles/experiments/context_confirmation_20261201/`，含风险 AUROC/AP、1000 次 bootstrap、区域统计、提交误差和 30%/50% replay。
- 简单预测器与六个小头：`/mnt/afs_1/charles/experiments/contextual_repair_20261201/`，含预测误差、检查点、划分、训练曲线、重放和负对照。
- 预定义主线选择：`/mnt/afs_1/charles/experiments/context_repair_decision_20261201/`，含 decision_report、decision_table、20%–50% 重放与等质量预算。
- 自身历史对照：`/mnt/afs_1/charles/experiments/context_vs_history_20261202/final/`，采用最终对齐版本，含逐 token/区域误差、校准、真实计时与固定掩码视频。
- 最新 12 prompt：`/mnt/afs_1/charles/experiments/context_confirm_guide_20261202/`，报告《第一步上下文确认与后续引导-1202-2254.md》；重点表为 main_table、per_prompt_results、closed_draft_effect、row_budget_attribution、texture_coverage、quality_frontier、sync_results。
- 已读代码版本：spec-h3 `71b4e9dc03ac842ab6fa0743abb0410f7506a439`；最新实验所读论文计划 v2 revision 34、H3 论文计划 revision 578。当前汇总所读目标实验文档 revision 59。
- 关联计划：[H3 论文计划](https://oi1te0vzc7x.feishu.cn/wiki/ECGpwWNXLiXMP9kLZj2ctCg6n5d)、[论文计划 v2](https://oi1te0vzc7x.feishu.cn/wiki/EJ1DwkfA2isZ2gkqV9Wczjoenqc)。本页集中记录实测，计划文档保留原内容。
