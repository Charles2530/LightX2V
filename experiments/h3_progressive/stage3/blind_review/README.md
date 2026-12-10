# GSB盲测说明

每个pair文件夹有独立带音频A.mp4、B.mp4，以及无声side_by_side_silent.mp4（左A右B）。

请分别填写B相对A的画质、音频、同步G/S/B：G表示B更好，S接近，B表示B更差。不要将画质判断代替音频或同步判断。GSB空表在每套gsb_form.csv。

顺序已随机，真实候选和基线可能在A或B。解盲时按候选所在侧换算候选Bad率，不能直接把表中B项数量当候选Bad率。密钥在stage3/blind_keys，审查时不查看。

CLAP/DeSync/身份模型缺失，自动指标不能代替人工。每套48对，16prompt×3seed；种子相关性和筛选样本重用仍有解释限制。
