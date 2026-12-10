# 决策门2：证据与待人工结论

预先规则见stage4/preregister.md。n=既有全集16prompt×3seed，单卡RTX5090生成、原前后边界检查通过；新控制7prompt×seed0单卡串行。CPU评测不替代人工。CLAP/DeSync/身份仍缺失，GSB0份，训练未启动。

## 1. HH是否接近HHHH

| 指标 | 平均差/σ | 95%CI/σ | ±0.5σ双侧等价 |
|---|---:|---|---|
| subject_consistency | -0.346 | [-0.800,0.085] | False |
| background_consistency | 0.287 | [-0.057,0.645] | False |
| musiq | -1.495 | [-1.873,-1.121] | False |
| aesthetic | -0.641 | [-1.026,-0.263] | False |

HH四项全部≥−1σ的宽松条件=False。MUSIQ约−1.50σ，不能以旧7条子集代替48条。

## 2. 少动或模糊警示

- laplacian_log_mean：平均差-1.315σ，95%CI[-1.641,-1.024]σ。
- fft_high_energy_ratio：平均差0.226σ，95%CI[-0.242,0.819]σ。
- raft_mean_flow_pixels：平均差-0.327σ，95%CI[-0.599,-0.102]σ。

HH背景一致性均值较高且Laplacian清晰度CI上界低于−0.5σ，触发预先规则“一致性可能来自模糊”；不是已经证明模糊导致一致性上升。FFT/flow未触发相同阈值，必须结合原声GSB。

## 3. 低网格信号与时间表

CTRL_SUFFIX对BUMP_MATCH主体/背景均非劣=False；扫描单调条件={'subject_consistency': True, 'background_consistency': True, 'musiq': False, 'lpips_deviation_from_same_seed_hhhh': True}。子集预先门=False，全集无正贡献确认=False。

噪声/audio起点不同，CTRL_SUFFIX差异不能唯一归于video x0。保留低步音频、仅video clean置零的SIGNAL_ZERO作额外控制；低通2/4测布局/运动低频信息。0.97/0.99是明确向上重噪，不是蒸馏原时间网格，曲线改善也不能排除新后缀影响。所有子集结果是探索性，不直接宣布无正贡献。

## 4. 判定与下一步

自动关闭条件不满足，当前不能按门2关闭路线，也不能把HH当已确认等质快速档。已有数据为混合证据，提交用户决定。

优先审 stage4/review/priority_01/index.html（HH对HHHH48对）。priority_02为BUMP010对HH的备用48对；两套完全匿名且密钥单独，单选是B相对A，可导出CSV。先收第一套，不要求一口气填96对。网页行为已自动检查，真实浏览器视觉未验收。

D1/D2未选择、未训练。若HH人工Bad>30%或低网格正贡献有更明确证据，先写训练理由，再完成2×5090可导冻结基座/FSDP前向反向与推理对齐；不因自动指标短板直接跑训练。B/C的系统优化独立评估，不能拿非等价输出当默认优化。

详细表：stage4/paired_results_v2.csv、sharpness_motion.csv、existing_analysis.md、controls.md、control_comparisons.json、bump_sweep.png。资源未知、失败/重试和源文件均保留，理论与实测分开。
