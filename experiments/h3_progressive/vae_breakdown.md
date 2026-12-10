# HH VAE解码回放

真实stage3 HH seed0 latent，单卡RTX5090。每输入完整warmup、3次decode replay；下面不是完整请求测速，不能直接称HH/HHHH端到端收益。每样本资源边界记录，非连续独占。原LightVAE替换后decoder Linear为FP16，敏感层FP32；encoder仍原FP8。

| 路径 | 输入 | n replay | decode中位 / s | uint8+D2H / s | x264保存 / s | PSNR / dB | LPIPS | uint8相等 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| baseline | F01_CLAP | 3 | 2.587 | 0.085 | 0.510 | 参考 | 0.000000 | True |
| baseline | F05_STATIC_FACE | 3 | 2.591 | 0.089 | 0.484 | 参考 | 0.000000 | True |
| baseline | I01_P5 | 3 | 4.069 | 0.127 | 0.659 | 参考 | 0.000000 | True |
| baseline | I02_FACE | 3 | 4.068 | 0.134 | 0.694 | 参考 | 0.000000 | True |
| baseline | T01_P1 | 3 | 5.131 | 0.181 | 0.949 | 参考 | 0.000000 | True |
| baseline | T03_FACE | 3 | 5.138 | 0.173 | 0.797 | 参考 | 0.000000 | True |
| baseline | T04_TEXT | 3 | 5.167 | 0.167 | 0.771 | 参考 | 0.000000 | True |
| channels_last_3d | F01_CLAP | 3 | 2.578 | 0.085 | 0.457 | 65.248 | 0.000028 | False |
| channels_last_3d | F05_STATIC_FACE | 3 | 2.578 | 0.087 | 0.476 | 66.321 | 0.000032 | False |
| channels_last_3d | I01_P5 | 3 | 4.064 | 0.134 | 0.696 | 64.864 | 0.000019 | False |
| channels_last_3d | I02_FACE | 3 | 4.058 | 0.127 | 0.716 | 66.056 | 0.000024 | False |
| channels_last_3d | T01_P1 | 3 | 5.188 | 0.202 | 0.783 | 64.842 | 0.000024 | False |
| channels_last_3d | T03_FACE | 3 | 5.180 | 0.175 | 0.795 | 67.790 | 0.000032 | False |
| channels_last_3d | T04_TEXT | 3 | 5.178 | 0.172 | 0.785 | 65.140 | 0.000037 | False |
| fp8_block_linears | F01_CLAP | 3 | 1.186 | 0.084 | 0.467 | 52.552 | 0.000967 | False |
| fp8_block_linears | F05_STATIC_FACE | 3 | 1.187 | 0.087 | 0.469 | 54.561 | 0.000913 | False |
| fp8_block_linears | I01_P5 | 3 | 1.871 | 0.131 | 0.875 | 53.058 | 0.000341 | False |
| fp8_block_linears | I02_FACE | 3 | 1.872 | 0.126 | 0.681 | 54.267 | 0.000765 | False |
| fp8_block_linears | T01_P1 | 3 | 2.356 | 0.171 | 0.999 | 52.929 | 0.000452 | False |
| fp8_block_linears | T03_FACE | 3 | 2.365 | 0.167 | 0.896 | 55.890 | 0.000615 | False |
| fp8_block_linears | T04_TEXT | 3 | 2.378 | 0.166 | 0.834 | 52.599 | 0.000726 | False |

## 配置与比较边界

运行时dtype/tile/overlap/compile见runtime_inventory.json。channels_last_3d只是显式改变Conv3D权重/输入布局，模型已compile；不能把本来开启compile说成新收益。fp8_decoder从官方LightVAE实际权重在线量化，使用现有FP8-F16算子；不把原36层VAE checkpoint当作12层LightVAE权重。存在差异时与噪声底比较只是诊断，仍需人工质量许可，不改默认。

## 解码真实时间线

| kernel类别 | GPU覆盖 / ms | 次数 |
|---|---:|---:|
| gemm | 4201.270 | 15540 |
| attention | 357.478 | 2520 |
| norm/pointwise/layout | 450.666 | 43067 |
| gpu_memset | 1.614 | 2520 |
| convolution | 0.447 | 210 |

profiler与正式decode replay分开；compiled融合可能把tiling/norm并入同一kernel，不能把未识别分类当独立算子精确时间。CPU uint8/D2H、x264单独用真实wall记录，不与GPU覆盖简单相加。

## 尚未验证

本轮双卡因只剩32GiB/卡且要核causal overlap，不自行重写切片；已有原生tile-parallel保留。新流式decode/编码重叠、NVENC、HHHH/HH单卡与SP2完整请求复测未完成，不报其加速。若replay没有稳定且可接受数值收益，保持任务内试验，不增加默认配置。

## 实际整请求对照

P1 seed0，n=1prompt×1seed，每配置完整warmup+3次请求，单卡或SP2各自独立批次。wall取各rank最大值的中位；不把单卡与双卡数据混成纯扩展倍率。前后资源观察均保留，不声明连续独占。

| 硬件 | 配置 | 请求中位 / s | 视频VAE中位 / s | 峰值显存各rank / GiB | 边界通过 |
|---|---|---:|---:|---|---|
| 1xRTX5090 | HHHH_baseline | 37.069 | 5.207 | 16.720 | 3/3 |
| 1xRTX5090 | HH_baseline | 21.989 | 5.205 | 16.720 | 3/3 |
| 1xRTX5090 | HHHH_fp8blocks | 34.324 | 2.462 | 16.720 | 3/3 |
| 1xRTX5090 | HH_fp8blocks | 19.189 | 2.455 | 16.720 | 3/3 |
| 2xRTX5090 | HHHH_baseline | 21.675 | 2.660 | 15.734, 13.515 | 3/3 |
| 2xRTX5090 | HH_baseline | 12.979 | 2.662 | 15.734, 13.515 | 3/3 |
| 2xRTX5090 | HHHH_fp8blocks | 20.382 | 1.293 | 15.734, 13.515 | 3/3 |
| 2xRTX5090 | HH_fp8blocks | 11.669 | 1.290 | 15.734, 13.515 | 3/3 |

核心decoder FP8在本P1请求中有收益，但decoded RGB不是逐元素相等，LPIPS/PSNR见上方七prompt replay表。所有候选的DiT最终video/audio latent与其baseline逐元素相等、最大差0；单卡HHHH baseline另与stage1相等。只证明采样路径未改，不能证明解码语义质量相同。默认关闭，不把这个数据写成HH等质或HHHH零损替代。

## 其他候选边界

- 原生SP2的tile-parallel decoder已存在，并按统一时空tile列表分配、回收后原序stitch/blend，保留token_overlap2、frame_overlap5、token_drop3等causal边界，没有自行切无重叠片段。此处SP2对照已经包含这条现有路径，不能当本次新加速。
- 实际运行设decode tile为304×320、空间重叠64×64；runtime_inventory加载时默认256×256不能冒充生产使用tile。两者明确分开。
- 本FP8请求批次没有使用流式decode/编码重叠；原runner先完整VAE和uint8/D2H再进入CPU libx264编码。新增任务内流式候选的等值、资源与整请求独立记录见stage4/vae/stream_followup/results.md，不把它混入此批收益。
- NVENC列表可见但实际初始化缺libnvidia-encode.so.1，probe失败，不算可用后端。原stdout/stderr在nvenc_probe.log。
- channels_last_3d没有稳定收益，uint8 PSNR约65dB以上仍非完全相等，不改默认。全decoder FP8在proj_in形状报CUTLASS不能实现，原失败保留；只核心block FP8是有实际可执行的独立候选。

## 流式解码后续确认

新增任务内候选保留原生时空tile、causal重叠和尾帧裁切，以独立CPU线程编码已完成chunk。七prompt全部float/uint8 RGB逐元素一致，21组MP4的H.264/AAC载荷相等；解码到保存回放加速1.087–1.182×。

单卡P1 seed0，各配置预热+3次完整请求，正式工作区间确认：HHHH 37.121→36.699秒，HH 21.929→21.456秒。最终AV latent相等，三次输出编码AV载荷均相等。资源工作区间765样本通过，guard退出0，两卡空闲；解释器收尾有监测超时，全进程check不通过，区间与清理分别保留。前两批因全进程采样缺口不采纳耗时。详细结果、范围、原始失败与复现见stage4/vae/stream_followup/results.md、COMMANDS.md及JSON。

仅P1验证端到端收益，SP2、FP8叠加尚未测；保留任务内候选，未更改生产默认。
