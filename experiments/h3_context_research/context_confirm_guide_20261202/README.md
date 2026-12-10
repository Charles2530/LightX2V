# 第一步上下文确认与已确认上下文引导

- 新实验目录 `/mnt/afs_1/charles/experiments/context_confirm_guide_20261202/`。
- 原始数据、LightX2V 工作区保持原状；只使用外部继承 scheduler 和 attention hook。
- 协议见 PROTOCOL.md，读取的飞书正文/outline 在 documents，版本34/578。
- 原始72分支和3dense的清单、SHA256、shape和dtype见 audit/original_files.json。本轮不重新生成分支。
- 12prompt×2seed正常dense轨迹见 trajectories，按prompt的train/cal/test各4，划分见split.json。
- 候选A0/A1/A2/A3/A4/A5定义和训练/阈值见 candidates.py、fit_candidates.py；三容限、冻结参数见config_snapshot。
- 配对第3次前向B0–B4见pilot，保留原Sage2 sparse mask。oracle/oracle_perfect目录只作诊断上限。
- first_fixed等解码为oracle replay，不代表实际速度；closed为真实闭环请求。
- 统一误差为 token96坐标均方误差 / 当步草稿token范数中位数平方×96，候选间共享尺度。无未来在线输入。
- 运行命令见after_pilot.sh、final_evaluate.sh。每个阶段独立日志留在本目录，run.log将在汇总时串联。正式测试主工作点每方法预热并交错3次；补充严格/宽松点只有1次，不能解释为可靠速度差。
- 原声完整视频见closed/.../video.mp4，局部完整时长对照见videos。后续PNG是辅助检查，不替代完整视频。
- 最终报告使用北京时间命名；主表main_table.csv，逐prompt结果per_prompt_results.csv，实际行数active_curves.csv，配对新增/失准closed_draft_effect.csv，原始候选覆盖test_coverage.csv。
- 背景使用固定左右边缘ROI，遮挡为对应失败代理。嘴/手仅机制样例，正式留出测试不支持跨prompt嘴/手泛化结论。
- 预先失败记录见ISSUES.md。所有结果区分normal dense、离线候选、oracle replay、paired intervention、real inference。
- 参数已冻结后不要重新执行筛选/冻结段。`analyze_pilot.py --screen/--freeze`会拒绝覆盖；只读汇总可直接运行不带参数的analyze_pilot.py。续跑闭环使用continue_closed.sh，已完成正式记录按文件跳过，每次新进程仍重新预热。

- 最终报告 [第一步上下文确认与后续引导-1202-2254.md](第一步上下文确认与后续引导-1202-2254.md)。结论为保留现有freeze为默认，不将本轮两项机制组合为通用主方法；星舰参考族仅保留特定质量修正结果。
- 验证通过75原始文件、72分支、24dense轨迹、168主点正式请求；382独立媒体全时长解码，480媒体路径。详细证据见verification.json。
