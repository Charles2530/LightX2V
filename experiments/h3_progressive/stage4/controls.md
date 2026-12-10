# 低网格信号分离对照

单卡RTX5090，n=7prompt×seed0；各配置完整预热后测量，前后边界查询，不是连续独占。控制的初始化/audio混杂、0.97/0.99向上重噪以及预先判据见preregister.md。

| 配置 | n | 请求均值 / 秒 | DiT均值 / 秒 | 边界通过 |
|---|---:|---:|---:|---|
| HH | 7 | 18.306 | 12.222 | 7/7 |
| BUMP_MATCH | 7 | 21.279 | 15.222 | 7/7 |
| CTRL_SUFFIX | 7 | 18.322 | 12.213 | 7/7 |
| CTRL_ZERO | 7 | 18.307 | 12.212 | 7/7 |
| SIGNAL_ZERO | 7 | 21.272 | 15.220 | 7/7 |
| SIGMA900 | 7 | 21.291 | 15.185 | 7/7 |
| SIGMA930 | 7 | 21.212 | 15.164 | 7/7 |
| SIGMA946 | 7 | 21.238 | 15.179 | 7/7 |
| SIGMA970 | 7 | 21.178 | 15.142 | 7/7 |
| SIGMA990 | 7 | 21.163 | 15.142 | 7/7 |
| MOTION_ONLY2 | 7 | 21.132 | 15.153 | 7/7 |
| MOTION_ONLY4 | 7 | 21.157 | 15.178 | 7/7 |

| 候选 | 对手 | 指标 | n | 平均差 | 95%CI | 非劣 |
|---|---|---|---:|---:|---|---|
| CTRL_SUFFIX | BUMP_MATCH | subject_consistency | 7 | -0.180664 | [-0.320319,-0.029914] | False |
| CTRL_SUFFIX | BUMP_MATCH | background_consistency | 7 | -0.139466 | [-0.217952,-0.066201] | False |
| CTRL_SUFFIX | BUMP_MATCH | musiq | 7 | 2.786551 | [-2.623386,8.069149] | False |
| CTRL_SUFFIX | BUMP_MATCH | aesthetic | 7 | -0.155527 | [-0.221108,-0.090033] | False |
| CTRL_SUFFIX | BUMP_MATCH | raft_warp_rgb_mae | 7 | 0.036777 | [0.026125,0.049249] | False |
| CTRL_SUFFIX | BUMP_MATCH | highpass_temporal_mad | 7 | 0.008583 | [0.007170,0.009851] | False |
| CTRL_SUFFIX | BUMP_MATCH | first_psnr_db | 4 | -0.422409 | [-0.964649,0.028845] | False |
| CTRL_SUFFIX | BUMP_MATCH | last_psnr_db | 2 | -15.111527 | [-18.043726,-12.179328] | False |
| CTRL_SUFFIX | BUMP_MATCH | first_lpips_256x448 | 4 | 0.021669 | [0.014123,0.029716] | False |
| CTRL_SUFFIX | BUMP_MATCH | last_lpips_256x448 | 2 | 0.330993 | [0.189980,0.472007] | False |
| CTRL_ZERO | BUMP_MATCH | subject_consistency | 7 | -0.187781 | [-0.331085,-0.029539] | False |
| CTRL_ZERO | BUMP_MATCH | background_consistency | 7 | -0.136870 | [-0.204767,-0.071954] | False |
| CTRL_ZERO | BUMP_MATCH | musiq | 7 | 4.942206 | [-0.210669,10.311305] | True |
| CTRL_ZERO | BUMP_MATCH | aesthetic | 7 | -0.153089 | [-0.211027,-0.097895] | False |
| CTRL_ZERO | BUMP_MATCH | raft_warp_rgb_mae | 7 | 0.033172 | [0.024628,0.044407] | False |
| CTRL_ZERO | BUMP_MATCH | highpass_temporal_mad | 7 | 0.008956 | [0.007422,0.010358] | False |
| CTRL_ZERO | BUMP_MATCH | first_psnr_db | 4 | -1.188509 | [-3.642349,0.166801] | False |
| CTRL_ZERO | BUMP_MATCH | last_psnr_db | 2 | -15.904637 | [-18.820180,-12.989094] | False |
| CTRL_ZERO | BUMP_MATCH | first_lpips_256x448 | 4 | 0.015704 | [0.008546,0.026873] | False |
| CTRL_ZERO | BUMP_MATCH | last_lpips_256x448 | 2 | 0.334736 | [0.186906,0.482565] | False |
| SIGNAL_ZERO | BUMP_MATCH | subject_consistency | 7 | -0.189408 | [-0.333289,-0.033223] | False |
| SIGNAL_ZERO | BUMP_MATCH | background_consistency | 7 | -0.138959 | [-0.211271,-0.069950] | False |
| SIGNAL_ZERO | BUMP_MATCH | musiq | 7 | 4.156799 | [-1.501557,9.508734] | True |
| SIGNAL_ZERO | BUMP_MATCH | aesthetic | 7 | -0.139674 | [-0.193428,-0.083823] | False |
| SIGNAL_ZERO | BUMP_MATCH | raft_warp_rgb_mae | 7 | 0.035313 | [0.024618,0.049467] | False |
| SIGNAL_ZERO | BUMP_MATCH | highpass_temporal_mad | 7 | 0.009010 | [0.007394,0.010485] | False |
| SIGNAL_ZERO | BUMP_MATCH | first_psnr_db | 4 | -0.946541 | [-2.884324,0.199783] | False |
| SIGNAL_ZERO | BUMP_MATCH | last_psnr_db | 2 | -14.094001 | [-15.810866,-12.377137] | False |
| SIGNAL_ZERO | BUMP_MATCH | first_lpips_256x448 | 4 | 0.015186 | [0.008000,0.027146] | False |
| SIGNAL_ZERO | BUMP_MATCH | last_lpips_256x448 | 2 | 0.293601 | [0.190914,0.396287] | False |
| CTRL_SUFFIX | HH | subject_consistency | 7 | -0.211925 | [-0.356235,-0.055462] | False |
| CTRL_SUFFIX | HH | background_consistency | 7 | -0.150074 | [-0.227485,-0.071388] | False |
| CTRL_SUFFIX | HH | musiq | 7 | 7.645920 | [-0.394696,15.350180] | True |
| CTRL_SUFFIX | HH | aesthetic | 7 | -0.135673 | [-0.208609,-0.072937] | False |
| CTRL_SUFFIX | HH | raft_warp_rgb_mae | 7 | 0.044707 | [0.033034,0.055959] | False |
| CTRL_SUFFIX | HH | highpass_temporal_mad | 7 | 0.011201 | [0.010694,0.011735] | False |
| CTRL_SUFFIX | HH | first_psnr_db | 4 | -0.563169 | [-1.000258,0.032221] | False |
| CTRL_SUFFIX | HH | last_psnr_db | 2 | -15.078146 | [-18.097256,-12.059036] | False |
| CTRL_SUFFIX | HH | first_lpips_256x448 | 4 | 0.022315 | [0.016199,0.029512] | False |
| CTRL_SUFFIX | HH | last_lpips_256x448 | 2 | 0.335432 | [0.197168,0.473697] | False |
| MOTION_ONLY2 | BUMP_MATCH | subject_consistency | 7 | -0.171627 | [-0.270559,-0.062831] | False |
| MOTION_ONLY2 | BUMP_MATCH | background_consistency | 7 | -0.097213 | [-0.144662,-0.048376] | False |
| MOTION_ONLY2 | BUMP_MATCH | musiq | 7 | -16.663626 | [-21.750202,-10.497827] | False |
| MOTION_ONLY2 | BUMP_MATCH | aesthetic | 7 | -0.111910 | [-0.175545,-0.051229] | False |
| MOTION_ONLY2 | BUMP_MATCH | raft_warp_rgb_mae | 7 | 0.014101 | [0.010815,0.017415] | False |
| MOTION_ONLY2 | BUMP_MATCH | highpass_temporal_mad | 7 | 0.000711 | [0.000286,0.001135] | False |
| MOTION_ONLY2 | BUMP_MATCH | first_psnr_db | 4 | -1.021680 | [-2.008001,-0.507031] | False |
| MOTION_ONLY2 | BUMP_MATCH | last_psnr_db | 2 | -4.325289 | [-7.460992,-1.189586] | False |
| MOTION_ONLY2 | BUMP_MATCH | first_lpips_256x448 | 4 | 0.003751 | [0.001361,0.006226] | False |
| MOTION_ONLY2 | BUMP_MATCH | last_lpips_256x448 | 2 | 0.082801 | [0.011106,0.154496] | False |
| MOTION_ONLY4 | BUMP_MATCH | subject_consistency | 7 | -0.196977 | [-0.315512,-0.069418] | False |
| MOTION_ONLY4 | BUMP_MATCH | background_consistency | 7 | -0.110234 | [-0.177777,-0.044900] | False |
| MOTION_ONLY4 | BUMP_MATCH | musiq | 7 | -15.938920 | [-22.948554,-8.430562] | False |
| MOTION_ONLY4 | BUMP_MATCH | aesthetic | 7 | -0.125384 | [-0.200393,-0.050514] | False |
| MOTION_ONLY4 | BUMP_MATCH | raft_warp_rgb_mae | 7 | 0.015474 | [0.009157,0.022279] | False |
| MOTION_ONLY4 | BUMP_MATCH | highpass_temporal_mad | 7 | 0.000816 | [0.000353,0.001173] | False |
| MOTION_ONLY4 | BUMP_MATCH | first_psnr_db | 4 | -1.217140 | [-2.420798,-0.504488] | False |
| MOTION_ONLY4 | BUMP_MATCH | last_psnr_db | 2 | -12.774807 | [-15.324701,-10.224913] | False |
| MOTION_ONLY4 | BUMP_MATCH | first_lpips_256x448 | 4 | 0.006067 | [0.003360,0.009268] | False |
| MOTION_ONLY4 | BUMP_MATCH | last_lpips_256x448 | 2 | 0.234162 | [0.116448,0.351875] | False |

预先固定的子集门为：CTRL_SUFFIX主体/背景非劣且扫描四项方向单调；当前门=False。全集确认=False。条件不满足不事后改变容差或从部分指标挑出“低网格无价值”。
