# 上下文饱和直接证据

- 计算已完成：实验1共72分支，实验2共112分支，实验3每场景4096 query ×4层，单GPU推理。
- 数值验收：三个dense hook视频/音频完全一致；实验2正常组与实验1一致；最终实验3保持原编译图，step2草稿逐元素一致；向量归因与直接展开相符。
- 38条完整视频均整段解码无错；LightX2V受跟踪文件校验无变化，两张GPU空闲。
- 最终汇总见SUMMARY_zh.md，最终实验3见experiment3_native.md与source_contributions_native图，旧关编译初稿作废。
- 飞书实验1、2已插入并读回，原文全部保留；实验3初稿已标记“重采核验中，以下数值暂缓采用”。
- 待用户确认后执行更正：source3_correction_dryrun.json，版本33，索引54–63共10块，只限本轮新增实验3。更正替换须遵守feishu-docs SKILL明确用户确认规则。

确认后命令（运行前先outline核对版本；版本变化则重跑dry-run核对范围）：
```bash
source ~/initial/proxy.sh >/dev/null 2>&1
unset ALL_PROXY all_proxy
bash /mnt/afs_1/charles/initial/tools/feishu.sh replace /mnt/afs_1/charles/experiments/context_saturation_20261130/experiment3_native.md --document 'https://oi1te0vzc7x.feishu.cn/wiki/EJ1DwkfA2isZ2gkqV9Wczjoenqc' --section '实验 3：第 2 次前向的信息来源范数分解（重采核验中，以下数值暂缓采用）' --expect-revision 33 --state-dir /mnt/afs_1/charles/experiments/context_saturation_20261130/feishu_state
```

执行后保存返回JSON和backup路径，read --blocks检查原240块内容不变、实验1/2和最终实验3都在。更新本STATUS和SUMMARY的飞书状态。
