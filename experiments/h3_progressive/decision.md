# 决策门初稿

结论待用户回收GSB后定稿。以下仅自动指标与速度证据，不能代替盲测、CLAP/DeSync或身份验收。单卡RTX5090，冻结16 prompt×3 seed，n=48。所有采样资源状态见各variant表；边界检查不等于连续独占。筛选的7条样本被重用到全集，CI存在选择影响；按(prompt,seed)重采样并不保证同prompt各seed独立。

| 渐进方案 | 步数对手 | 平均请求加速 | 自动非劣指标通过/可判断 | GSB | 状态 |
|---|---|---:|---|---|---|
| LLHH050 | HHH | 1.143× | 1/12 | 待回收 | 多项明确劣化，自动证据倾向不通过 |
| LLHH050_BUMP010 | HHH | 1.145× | 2/12 | 待回收 | 多项明确劣化，自动证据倾向不通过 |
| LLLH050 | HH | 1.096× | 0/12 | 待回收 | 多项明确劣化，自动证据倾向不通过 |

## 指标成对CI

每行n以实际共同样本数为准，bootstrap10,000次；表内保留原单位候选−对手差值；自动判断另按指标方向转换为负差更差，方向调整CI在JSON中。±0.5σ来自阶段1within-prompt seed噪声底，不来自本轮候选方差。

| 方案 | 对手 | 指标 | n | 成对差值 | 95% CI | 非劣 |
|---|---|---|---:|---:|---|---|
| LLHH050 | HHHH | subject_consistency | 48 | -0.071479 | [-0.085585,-0.056569] | False |
| LLHH050 | HHHH | background_consistency | 48 | -0.037910 | [-0.046292,-0.029015] | False |
| LLHH050 | HHHH | musiq | 48 | -5.265676 | [-7.112608,-3.490266] | False |
| LLHH050 | HHHH | aesthetic | 48 | -0.030731 | [-0.043011,-0.018006] | False |
| LLHH050 | HHHH | raft_warp_rgb_mae | 48 | 0.016507 | [0.013910,0.019272] | False |
| LLHH050 | HHHH | highpass_temporal_mad | 48 | 0.002308 | [0.001749,0.002903] | False |
| LLHH050 | HHHH | first_psnr_db | 30 | -1.183571 | [-1.357237,-1.012998] | False |
| LLHH050 | HHHH | last_psnr_db | 15 | -1.554613 | [-1.948506,-1.199303] | False |
| LLHH050 | HHHH | first_lpips_256x448 | 30 | 0.008076 | [0.004015,0.013796] | False |
| LLHH050 | HHHH | last_lpips_256x448 | 15 | 0.016389 | [0.012389,0.020939] | False |
| LLHH050 | HHHH | wall_s | 48 | -9.011981 | [-9.691339,-8.326256] | 未定义等价阈值 |
| LLHH050 | HHHH | dit_s | 48 | -9.018286 | [-9.695168,-8.336011] | 未定义等价阈值 |
| LLHH050 | HHHH | lufs_abs_delta | 48 | 4.029483 | [2.936798,5.275015] | False |
| LLHH050 | HHHH | true_peak_abs_delta | 48 | 1.929984 | [1.180859,2.897329] | False |
| LLHH050 | HHHH | lpips_deviation_from_same_seed_hhhh | 48 | 0.363468 | [0.342092,0.384956] | 未定义等价阈值 |
| LLHH050 | HHH | subject_consistency | 48 | -0.072166 | [-0.085856,-0.057989] | False |
| LLHH050 | HHH | background_consistency | 48 | -0.040698 | [-0.049332,-0.031797] | False |
| LLHH050 | HHH | musiq | 48 | -3.711310 | [-5.534115,-1.884593] | False |
| LLHH050 | HHH | aesthetic | 48 | -0.029571 | [-0.042763,-0.016147] | False |
| LLHH050 | HHH | raft_warp_rgb_mae | 48 | 0.018088 | [0.015541,0.020856] | False |
| LLHH050 | HHH | highpass_temporal_mad | 48 | 0.002730 | [0.002149,0.003338] | False |
| LLHH050 | HHH | first_psnr_db | 30 | -1.126356 | [-1.315551,-0.944165] | False |
| LLHH050 | HHH | last_psnr_db | 15 | -1.699649 | [-2.180258,-1.285276] | False |
| LLHH050 | HHH | first_lpips_256x448 | 30 | 0.007991 | [0.003900,0.013737] | False |
| LLHH050 | HHH | last_lpips_256x448 | 15 | 0.017425 | [0.013783,0.021657] | False |
| LLHH050 | HHH | wall_s | 48 | -2.972891 | [-3.239354,-2.703679] | 未定义等价阈值 |
| LLHH050 | HHH | dit_s | 48 | -3.030408 | [-3.300597,-2.761966] | 未定义等价阈值 |
| LLHH050 | HHH | lufs_abs_delta | 48 | 2.103763 | [0.829326,3.401111] | False |
| LLHH050 | HHH | true_peak_abs_delta | 48 | 0.666542 | [0.002365,1.492118] | True |
| LLHH050 | HHH | lpips_deviation_from_same_seed_hhhh | 48 | 0.240334 | [0.228710,0.252966] | 未定义等价阈值 |
| LLHH050_BUMP010 | HHHH | subject_consistency | 48 | -0.035529 | [-0.047203,-0.023742] | False |
| LLHH050_BUMP010 | HHHH | background_consistency | 48 | -0.013180 | [-0.021037,-0.005387] | False |
| LLHH050_BUMP010 | HHHH | musiq | 48 | -1.167569 | [-2.728297,0.425000] | False |
| LLHH050_BUMP010 | HHHH | aesthetic | 48 | 0.006342 | [-0.006578,0.018937] | True |
| LLHH050_BUMP010 | HHHH | raft_warp_rgb_mae | 48 | 0.007478 | [0.005276,0.009919] | False |
| LLHH050_BUMP010 | HHHH | highpass_temporal_mad | 48 | 0.001892 | [0.001377,0.002428] | False |
| LLHH050_BUMP010 | HHHH | first_psnr_db | 30 | -0.671220 | [-0.916790,-0.456013] | False |
| LLHH050_BUMP010 | HHHH | last_psnr_db | 15 | -0.372179 | [-0.584943,-0.158842] | False |
| LLHH050_BUMP010 | HHHH | first_lpips_256x448 | 30 | 0.002633 | [0.001536,0.003807] | False |
| LLHH050_BUMP010 | HHHH | last_lpips_256x448 | 15 | 0.004265 | [0.002839,0.005669] | False |
| LLHH050_BUMP010 | HHHH | wall_s | 48 | -9.065218 | [-9.740880,-8.384102] | 未定义等价阈值 |
| LLHH050_BUMP010 | HHHH | dit_s | 48 | -9.022350 | [-9.696074,-8.342997] | 未定义等价阈值 |
| LLHH050_BUMP010 | HHHH | lufs_abs_delta | 48 | 3.992358 | [2.949892,5.149657] | False |
| LLHH050_BUMP010 | HHHH | true_peak_abs_delta | 48 | 2.344348 | [1.464448,3.423747] | False |
| LLHH050_BUMP010 | HHHH | lpips_deviation_from_same_seed_hhhh | 48 | 0.338526 | [0.309899,0.366164] | 未定义等价阈值 |
| LLHH050_BUMP010 | HHH | subject_consistency | 48 | -0.036216 | [-0.047550,-0.024870] | False |
| LLHH050_BUMP010 | HHH | background_consistency | 48 | -0.015968 | [-0.023064,-0.008903] | False |
| LLHH050_BUMP010 | HHH | musiq | 48 | 0.386797 | [-1.047129,1.860518] | True |
| LLHH050_BUMP010 | HHH | aesthetic | 48 | 0.007502 | [-0.005326,0.020117] | True |
| LLHH050_BUMP010 | HHH | raft_warp_rgb_mae | 48 | 0.009059 | [0.006795,0.011502] | False |
| LLHH050_BUMP010 | HHH | highpass_temporal_mad | 48 | 0.002314 | [0.001786,0.002872] | False |
| LLHH050_BUMP010 | HHH | first_psnr_db | 30 | -0.614005 | [-0.851217,-0.408796] | False |
| LLHH050_BUMP010 | HHH | last_psnr_db | 15 | -0.517215 | [-0.705453,-0.317195] | False |
| LLHH050_BUMP010 | HHH | first_lpips_256x448 | 30 | 0.002548 | [0.001464,0.003771] | False |
| LLHH050_BUMP010 | HHH | last_lpips_256x448 | 15 | 0.005301 | [0.004061,0.006571] | False |
| LLHH050_BUMP010 | HHH | wall_s | 48 | -3.026128 | [-3.289447,-2.761732] | 未定义等价阈值 |
| LLHH050_BUMP010 | HHH | dit_s | 48 | -3.034471 | [-3.302216,-2.766252] | 未定义等价阈值 |
| LLHH050_BUMP010 | HHH | lufs_abs_delta | 48 | 2.066638 | [0.868883,3.254065] | False |
| LLHH050_BUMP010 | HHH | true_peak_abs_delta | 48 | 1.080905 | [0.258137,2.009549] | False |
| LLHH050_BUMP010 | HHH | lpips_deviation_from_same_seed_hhhh | 48 | 0.215392 | [0.200533,0.230123] | 未定义等价阈值 |
| LLLH050 | HHHH | subject_consistency | 48 | -0.092102 | [-0.109224,-0.074187] | False |
| LLLH050 | HHHH | background_consistency | 48 | -0.042430 | [-0.054311,-0.030440] | False |
| LLLH050 | HHHH | musiq | 48 | -13.965247 | [-16.233170,-11.677657] | False |
| LLLH050 | HHHH | aesthetic | 48 | -0.128827 | [-0.143991,-0.114022] | False |
| LLLH050 | HHHH | raft_warp_rgb_mae | 48 | 0.016642 | [0.014223,0.019062] | False |
| LLLH050 | HHHH | highpass_temporal_mad | 48 | 0.001396 | [0.000861,0.001958] | False |
| LLLH050 | HHHH | first_psnr_db | 30 | -1.488328 | [-1.724679,-1.257699] | False |
| LLLH050 | HHHH | last_psnr_db | 15 | -4.879144 | [-6.492894,-3.401536] | False |
| LLLH050 | HHHH | first_lpips_256x448 | 30 | 0.007560 | [0.005985,0.009284] | False |
| LLLH050 | HHHH | last_lpips_256x448 | 15 | 0.079196 | [0.051172,0.110085] | False |
| LLLH050 | HHHH | wall_s | 48 | -13.560008 | [-14.568596,-12.538074] | 未定义等价阈值 |
| LLLH050 | HHHH | dit_s | 48 | -13.532908 | [-14.542862,-12.515581] | 未定义等价阈值 |
| LLLH050 | HHHH | lufs_abs_delta | 48 | 5.504399 | [4.135173,7.047210] | False |
| LLLH050 | HHHH | true_peak_abs_delta | 48 | 2.847769 | [1.532690,4.706968] | False |
| LLLH050 | HHHH | lpips_deviation_from_same_seed_hhhh | 48 | 0.373858 | [0.346524,0.401099] | 未定义等价阈值 |
| LLLH050 | HH | subject_consistency | 48 | -0.088701 | [-0.105293,-0.071453] | False |
| LLLH050 | HH | background_consistency | 48 | -0.046686 | [-0.058500,-0.035017] | False |
| LLLH050 | HH | musiq | 48 | -9.292135 | [-11.628706,-6.938086] | False |
| LLLH050 | HH | aesthetic | 48 | -0.116866 | [-0.134508,-0.099503] | False |
| LLLH050 | HH | raft_warp_rgb_mae | 48 | 0.019398 | [0.016670,0.022030] | False |
| LLLH050 | HH | highpass_temporal_mad | 48 | 0.002342 | [0.001781,0.002904] | False |
| LLLH050 | HH | first_psnr_db | 30 | -1.235312 | [-1.488154,-0.970561] | False |
| LLLH050 | HH | last_psnr_db | 15 | -5.076817 | [-6.743032,-3.498193] | False |
| LLLH050 | HH | first_lpips_256x448 | 30 | 0.007307 | [0.005553,0.009299] | False |
| LLLH050 | HH | last_lpips_256x448 | 15 | 0.079861 | [0.051806,0.110782] | False |
| LLLH050 | HH | wall_s | 48 | -1.559870 | [-1.741794,-1.375261] | 未定义等价阈值 |
| LLLH050 | HH | dit_s | 48 | -1.588551 | [-1.777613,-1.397359] | 未定义等价阈值 |
| LLLH050 | HH | lufs_abs_delta | 48 | 2.769859 | [1.490149,4.153708] | False |
| LLLH050 | HH | true_peak_abs_delta | 48 | 1.262494 | [0.061147,2.954834] | False |
| LLLH050 | HH | lpips_deviation_from_same_seed_hhhh | 48 | 0.228641 | [0.215326,0.242342] | 未定义等价阈值 |

## 最差类别与修复目标

- LLHH050 对 HHH 的最差类别／指标：face_speech/last_lpips_256x448 -16.63σ; texture/last_lpips_256x448 -13.10σ; motion/first_lpips_256x448 -12.27σ; multiple_people/last_lpips_256x448 -12.20σ; fl2av/last_lpips_256x448 -11.54σ。
- LLHH050_BUMP010 对 HHH 的最差类别／指标：text/first_psnr_db -7.63σ; text/subject_consistency -7.25σ; environment/highpass_temporal_mad -6.23σ; environment/raft_warp_rgb_mae -5.99σ; i2av/subject_consistency -5.97σ。
- LLLH050 对 HH 的最差类别／指标：face_speech/last_lpips_256x448 -80.59σ; multiple_people/last_lpips_256x448 -68.39σ; music/last_lpips_256x448 -65.47σ; fl2av/last_lpips_256x448 -52.87σ; motion/last_lpips_256x448 -39.41σ。

训练未启动。自动速度占优但有问题也只能列“部分通过候选”，不在GSB或缺失项未回收时声称最终通过。若同速下普遍更差，免训练路线记不通过；训练是否继续交由用户决定。人工表将B相对A评G/S/B，解盲后再换算候选Bad率。
