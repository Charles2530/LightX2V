### 阶段3之后：HH与低网格信号复核

- 先执行A：补既有全集配对CI、逐帧清晰度、4fps RAFT真实运动量、后缀与低信号分离对照；新规则预先写在preregister.md。B/C GPU与A正式计时错峰，不启动训练。
- 既有6配置各16prompt×3seed，单卡RTX5090生成，原前后边界检查通过，新增指标CPU计算。
- HH对HHHH全集四项平均差约−0.35/+0.29/−1.50/−0.64σ（主体/背景/MUSIQ/美学），不是四项都≥−1σ。HH Laplacian清晰度CI约[−1.64σ,−1.02σ]、背景一致性均值较高，按预定规则标“可能来自模糊”；FFT/flow代理不能据此证明因果。
- 低网格对照明确区分纯单位噪声后缀、sigma缩放噪声、保留原低步音频但video clean置零；0.97/0.99是明确向上重新加噪，不默默裁到0.946。未完成扫描不宣称低网格有害或无价值。
- 优先GSB已做两套各48对匿名HTML，可顺序浏览、单独原声A/B、单选G/S/B、导出/恢复CSV；密钥在审查目录外。先审HH对HHHH，第二套BUMP对HH视分离结果决定优先级。当前没有人工评分。
- stage4/paired_results_v2.csv和sharpness_motion.csv已生成，noise_floor追加新指标，STATUS持续更新。CLAP/DeSync/身份仍未验证。
