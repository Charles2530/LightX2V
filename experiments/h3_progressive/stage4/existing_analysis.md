# 全集补分析与防少动/模糊检查

单卡RTX5090既有6组各16prompt×3seed，原生成前后边界检查通过，CPU指标。bootstrap10k配对；同prompt多seed相关及筛选重用仍有限制。

| 候选 | 参考 | 指标 | n | 平均差/σ | 95%CI/σ | 双侧等价 | 非劣 |
|---|---|---|---:|---:|---|---|---|
| HH | HHHH | subject_consistency | 48 | -0.346 | [-0.800,0.085] | False | False |
| HH | HHHH | background_consistency | 48 | 0.287 | [-0.057,0.645] | False | True |
| HH | HHHH | musiq | 48 | -1.495 | [-1.873,-1.121] | False | False |
| HH | HHHH | aesthetic | 48 | -0.641 | [-1.026,-0.263] | False | False |
| HH | HHHH | raft_warp_rgb_mae | 48 | -1.008 | [-1.406,-0.663] | False | True |
| HH | HHHH | highpass_temporal_mad | 48 | -1.406 | [-1.751,-1.077] | False | True |
| HH | HHHH | first_psnr_db | 30 | -1.337 | [-1.781,-0.904] | False | False |
| HH | HHHH | last_psnr_db | 15 | 0.581 | [0.030,1.197] | False | True |
| HH | HHHH | first_lpips_256x448 | 30 | 0.239 | [-0.343,0.745] | False | False |
| HH | HHHH | last_lpips_256x448 | 15 | -0.440 | [-0.965,0.045] | False | True |
| HH | HHHH | lufs_abs_delta | 48 | 0.584 | [0.388,0.845] | False | False |
| HH | HHHH | true_peak_abs_delta | 48 | 0.436 | [0.284,0.618] | False | False |
| HH | HHHH | integrated_lufs | 48 | -0.056 | [-0.360,0.200] | True | 未验证 |
| HH | HHHH | true_peak_4x_dbtp | 48 | -0.083 | [-0.301,0.124] | True | 未验证 |
| HH | HHHH | lpips_deviation_from_same_seed_hhhh | 48 | 未定义σ | 见JSON原单位 | 未验证 | 未验证 |
| HH | HHHH | laplacian_log_mean | 48 | -1.315 | [-1.641,-1.024] | False | False |
| HH | HHHH | fft_high_energy_ratio | 48 | 0.226 | [-0.242,0.819] | False | True |
| HH | HHHH | raft_mean_flow_pixels | 48 | -0.327 | [-0.599,-0.102] | False | False |
| LLHH050_BUMP010 | HH | subject_consistency | 48 | -3.271 | [-4.462,-2.118] | False | False |
| LLHH050_BUMP010 | HH | background_consistency | 48 | -1.174 | [-1.678,-0.661] | False | False |
| LLHH050_BUMP010 | HH | musiq | 48 | 1.121 | [0.567,1.708] | False | True |
| LLHH050_BUMP010 | HH | aesthetic | 48 | 0.981 | [0.231,1.741] | False | True |
| LLHH050_BUMP010 | HH | raft_warp_rgb_mae | 48 | 3.744 | [2.862,4.703] | False | False |
| LLHH050_BUMP010 | HH | highpass_temporal_mad | 48 | 4.217 | [3.370,5.094] | False | False |
| LLHH050_BUMP010 | HH | first_psnr_db | 30 | -2.210 | [-3.380,-1.165] | False | False |
| LLHH050_BUMP010 | HH | last_psnr_db | 15 | -1.674 | [-2.271,-1.061] | False | False |
| LLHH050_BUMP010 | HH | first_lpips_256x448 | 30 | 2.248 | [1.149,3.500] | False | False |
| LLHH050_BUMP010 | HH | last_lpips_256x448 | 15 | 3.264 | [2.447,4.185] | False | False |
| LLHH050_BUMP010 | HH | lufs_abs_delta | 48 | 0.269 | [-0.003,0.545] | False | False |
| LLHH050_BUMP010 | HH | true_peak_abs_delta | 48 | 0.209 | [-0.053,0.503] | False | False |
| LLHH050_BUMP010 | HH | integrated_lufs | 48 | 0.102 | [-0.259,0.486] | True | 未验证 |
| LLHH050_BUMP010 | HH | true_peak_4x_dbtp | 48 | 0.014 | [-0.366,0.460] | True | 未验证 |
| LLHH050_BUMP010 | HH | lpips_deviation_from_same_seed_hhhh | 48 | 未定义σ | 见JSON原单位 | 未验证 | 未验证 |
| LLHH050_BUMP010 | HH | laplacian_log_mean | 48 | 4.452 | [3.205,5.813] | False | True |
| LLHH050_BUMP010 | HH | fft_high_energy_ratio | 48 | 1.161 | [0.083,2.496] | False | True |
| LLHH050_BUMP010 | HH | raft_mean_flow_pixels | 48 | 1.628 | [1.017,2.320] | False | True |
| LLHH050 | HH | subject_consistency | 48 | -6.930 | [-8.248,-5.575] | False | False |
| LLHH050 | HH | background_consistency | 48 | -2.839 | [-3.362,-2.312] | False | False |
| LLHH050 | HH | musiq | 48 | -0.190 | [-0.891,0.518] | False | False |
| LLHH050 | HH | aesthetic | 48 | -1.006 | [-1.824,-0.186] | False | False |
| LLHH050 | HH | raft_warp_rgb_mae | 48 | 7.047 | [6.055,8.099] | False | False |
| LLHH050 | HH | highpass_temporal_mad | 48 | 4.836 | [3.914,5.781] | False | False |
| LLHH050 | HH | first_psnr_db | 30 | -4.917 | [-5.850,-3.969] | False | False |
| LLHH050 | HH | last_psnr_db | 15 | -5.148 | [-6.715,-3.776] | False | False |
| LLHH050 | HH | first_lpips_256x448 | 30 | 7.390 | [3.345,13.082] | False | False |
| LLHH050 | HH | last_lpips_256x448 | 15 | 11.290 | [8.719,14.279] | False | False |
| LLHH050 | HH | lufs_abs_delta | 48 | 0.277 | [-0.057,0.600] | False | False |
| LLHH050 | HH | true_peak_abs_delta | 48 | 0.095 | [-0.111,0.329] | True | True |
| LLHH050 | HH | integrated_lufs | 48 | 0.208 | [-0.188,0.640] | False | 未验证 |
| LLHH050 | HH | true_peak_4x_dbtp | 48 | 0.128 | [-0.190,0.532] | False | 未验证 |
| LLHH050 | HH | lpips_deviation_from_same_seed_hhhh | 48 | 未定义σ | 见JSON原单位 | 未验证 | 未验证 |
| LLHH050 | HH | laplacian_log_mean | 48 | 5.041 | [3.609,6.599] | False | True |
| LLHH050 | HH | fft_high_energy_ratio | 48 | 2.471 | [1.179,4.114] | False | True |
| LLHH050 | HH | raft_mean_flow_pixels | 48 | 2.288 | [1.341,3.369] | False | True |
| HHH | HHHH | laplacian_log_mean | 48 | -0.577 | [-0.750,-0.424] | False | False |
| HHH | HHHH | fft_high_energy_ratio | 48 | 0.145 | [-0.178,0.544] | False | True |
| HHH | HHHH | raft_mean_flow_pixels | 48 | -0.159 | [-0.389,0.031] | True | True |
| HH | HHHH | laplacian_log_mean | 48 | -1.315 | [-1.641,-1.024] | False | False |
| HH | HHHH | fft_high_energy_ratio | 48 | 0.226 | [-0.242,0.819] | False | True |
| HH | HHHH | raft_mean_flow_pixels | 48 | -0.327 | [-0.599,-0.102] | False | False |
| LLHH050 | HHHH | laplacian_log_mean | 48 | 3.726 | [2.391,5.223] | False | True |
| LLHH050 | HHHH | fft_high_energy_ratio | 48 | 2.698 | [1.374,4.294] | False | True |
| LLHH050 | HHHH | raft_mean_flow_pixels | 48 | 1.961 | [0.996,3.043] | False | True |
| LLHH050_BUMP010 | HHHH | laplacian_log_mean | 48 | 3.137 | [1.981,4.448] | False | True |
| LLHH050_BUMP010 | HHHH | fft_high_energy_ratio | 48 | 1.387 | [0.399,2.608] | False | True |
| LLHH050_BUMP010 | HHHH | raft_mean_flow_pixels | 48 | 1.301 | [0.742,1.933] | False | True |
| LLLH050 | HHHH | laplacian_log_mean | 48 | 1.632 | [0.657,2.716] | False | True |
| LLLH050 | HHHH | fft_high_energy_ratio | 48 | 1.877 | [0.852,2.993] | False | True |
| LLLH050 | HHHH | raft_mean_flow_pixels | 48 | 3.146 | [1.947,4.521] | False | True |

## 防少动/模糊标记

[
  {
    "variant": "HHH",
    "consistency_mean_higher": true,
    "significantly_lower_sharpness_motion": [],
    "consistency_may_come_from_static_or_blur": false,
    "anti_metrics_complete": true
  },
  {
    "variant": "HH",
    "consistency_mean_higher": true,
    "significantly_lower_sharpness_motion": [
      "laplacian_log_mean"
    ],
    "consistency_may_come_from_static_or_blur": true,
    "anti_metrics_complete": true
  },
  {
    "variant": "LLHH050",
    "consistency_mean_higher": false,
    "significantly_lower_sharpness_motion": [],
    "consistency_may_come_from_static_or_blur": false,
    "anti_metrics_complete": true
  },
  {
    "variant": "LLHH050_BUMP010",
    "consistency_mean_higher": false,
    "significantly_lower_sharpness_motion": [],
    "consistency_may_come_from_static_or_blur": false,
    "anti_metrics_complete": true
  },
  {
    "variant": "LLLH050",
    "consistency_mean_higher": false,
    "significantly_lower_sharpness_motion": [],
    "consistency_may_come_from_static_or_blur": false,
    "anti_metrics_complete": true
  }
]

标记仅为代理警示，不证明作弊或质量因果；没有GSB不能宣布HH胜出。完整类别表见CSV。
