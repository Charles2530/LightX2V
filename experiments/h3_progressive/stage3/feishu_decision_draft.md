#### 阶段3全集自动决策初稿

- n=16 prompt×3 seed，每配置48条；单卡RTX5090、另一卡空闲，同形状完整预热，原Turbo-SLA合并FP8权重、90% Sage2、LightVAE、Euler。所有正式请求资源状态见表，只有前后边界观察，不声称连续独占。
- 全集全部重新生成，不混用筛选视频。筛选prompt/seed仍在全集内，存在选择影响；bootstrap以(prompt,seed)为单位，不保证同prompt各seed独立。
- 此处是自动证据初稿，等用户回收GSB再定稿；CLAP/DeSync/身份指标缺失均未验证。没有启动LoRA训练。

| 配置 | n | 请求均值 / s | 请求中位 / s | DiT均值 / s | 边界通过 |
|---|---|---:|---:|---:|---|
| HH | 16×3 | 17.867 | 18.193 | 11.935 | 48/48 |
| HHH | 16×3 | 23.828 | 24.234 | 17.892 | 48/48 |
| LLHH050 | 16×3 | 20.855 | 21.273 | 14.861 | 48/48 |
| LLHH050_BUMP010 | 16×3 | 20.802 | 21.160 | 14.857 | 48/48 |
| LLLH050 | 16×3 | 16.307 | 16.578 | 10.347 | 48/48 |

- BUMP010是请求+0.10，单调性上限使实际切换video σ裁剪到约0.946368（实际抬升约0.089226）；后缀同比缩放。报告用每条实测sigma，不称未裁剪+0.10。

下表为关键同速对手比较；各行n=48或有端点时的实际配对数，硬件/资源同上。CI为候选−对手原单位差值，质量方向另按指标解释。

| 候选 | 对手 | 指标 | n | 差值 | 95% CI（10k） | 方向调整非劣条件 |
|---|---|---|---:|---:|---|---|
| LLHH050 | HHH | subject_consistency | 48 | -0.072166 | [-0.085856,-0.057989] | False |
| LLHH050 | HHH | background_consistency | 48 | -0.040698 | [-0.049332,-0.031797] | False |
| LLHH050 | HHH | musiq | 48 | -3.711310 | [-5.534115,-1.884593] | False |
| LLHH050 | HHH | aesthetic | 48 | -0.029571 | [-0.042763,-0.016147] | False |
| LLHH050 | HHH | first_lpips_256x448 | 30 | 0.007991 | [0.003900,0.013737] | False |
| LLHH050 | HHH | last_lpips_256x448 | 15 | 0.017425 | [0.013783,0.021657] | False |
| LLHH050 | HHH | lufs_abs_delta | 48 | 2.103763 | [0.829326,3.401111] | False |
| LLHH050_BUMP010 | HHH | subject_consistency | 48 | -0.036216 | [-0.047550,-0.024870] | False |
| LLHH050_BUMP010 | HHH | background_consistency | 48 | -0.015968 | [-0.023064,-0.008903] | False |
| LLHH050_BUMP010 | HHH | musiq | 48 | 0.386797 | [-1.047129,1.860518] | True |
| LLHH050_BUMP010 | HHH | aesthetic | 48 | 0.007502 | [-0.005326,0.020117] | True |
| LLHH050_BUMP010 | HHH | first_lpips_256x448 | 30 | 0.002548 | [0.001464,0.003771] | False |
| LLHH050_BUMP010 | HHH | last_lpips_256x448 | 15 | 0.005301 | [0.004061,0.006571] | False |
| LLHH050_BUMP010 | HHH | lufs_abs_delta | 48 | 2.066638 | [0.868883,3.254065] | False |
| LLLH050 | HH | subject_consistency | 48 | -0.088701 | [-0.105293,-0.071453] | False |
| LLLH050 | HH | background_consistency | 48 | -0.046686 | [-0.058500,-0.035017] | False |
| LLLH050 | HH | musiq | 48 | -9.292135 | [-11.628706,-6.938086] | False |
| LLLH050 | HH | aesthetic | 48 | -0.116866 | [-0.134508,-0.099503] | False |
| LLLH050 | HH | first_lpips_256x448 | 30 | 0.007307 | [0.005553,0.009299] | False |
| LLLH050 | HH | last_lpips_256x448 | 15 | 0.079861 | [0.051806,0.110782] | False |
| LLLH050 | HH | lufs_abs_delta | 48 | 2.769859 | [1.490149,4.153708] | False |

- 主体/背景/MUSIQ/美学越高越好，LPIPS和相对HHHH的LUFS绝对偏离越低越好。非劣按方向调整CI下界≥−0.5σ；对HHHH的双侧等价判定另存在结果JSON。
- 速度加速与DiT加速分开，任何配置都不能只据比四步更快就宣称优于同速直接减步。

- 类别中最弱的自动维度如下（每条完整n和CI见category_results.csv）：
  - LLHH050：face_speech/last_lpips_256x448 -16.63σ；texture/last_lpips_256x448 -13.10σ；motion/first_lpips_256x448 -12.27σ。
  - LLHH050_BUMP010：text/first_psnr_db -7.63σ；text/subject_consistency -7.25σ；environment/highpass_temporal_mad -6.23σ。
  - LLLH050：face_speech/last_lpips_256x448 -80.59σ；multiple_people/last_lpips_256x448 -68.39σ；music/last_lpips_256x448 -65.47σ。

- 回放A切换音频逐元素恢复，但仍3/7样本最终LUFS超过0.5σ，按事先规则停止B/C/D；低步音频更新不能解释全部响度偏离，高步对视频轨迹的响应也需关注。回放不是可部署加速，缺失语义音质/同步指标不由latent余弦替代。

- 盲测材料为6套×48对，三种渐进分别对HHHH和同速HHH/HH。每对独立原声A/B、无声并排；密钥单独保存。GSB让用户填写B相对A，解盲时再换算候选Bad率。目前全部空表，不能填“通过”。
- 本地交付：`decision.md`、`audio_coupling.md`、`stage3/paired_results.csv`、`stage3/category_results.csv`、`stage3/category_speed.md`、`stage3/blind_review/`、`stage3/contact_sheets_full/`、`STATUS.md`。
- 原声视频已按配置独立全集表上传，避免在本结论再次复制240条。源码feature提交cf6706b3，T2AV条件no-op修正f49c85ec，测试不上传。失败/重试与编译记录在abnormal_runs.md、compile_fallbacks.json；没有把缺失数据或非零退出当通过。
