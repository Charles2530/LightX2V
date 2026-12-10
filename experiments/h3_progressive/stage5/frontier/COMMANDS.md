# 训练网格前沿复现

候选直接从原四步FP32 video/audio数组取同索引，两步HH_a已与旧HH实测逐元素一致。实际sigma审计见../../sigma_audit.md，规则见../preregister.md和../../decision_v3.md。实验使用已有.venv_h3_runtime，评测使用既有vbench环境，不安装新依赖。

P1计时批次原始命令存task_timing.json，每配置完整warmup+3次。HHHH回归和全部采样latent、逐步σ/CUDA event在timing/；持续watch_timing、workload_timing记录、检查和退出清理分别保存。

七条screen与full使用任务内封装复用gpu_watch/guard。运行之前输出目录应未含待跑样本，恢复会跳过已有完整metric；失效性能批次另建新目录保留原记录。

```bash
.venv_h3_runtime/bin/python experiments/h3_progressive/stage5/run_batch.py --folder experiments/h3_progressive/stage5/frontier --label screen --visible 0 --port 29802 -- .venv_h3_runtime/bin/python experiments/h3_progressive/stage5/frontier/run.py --output experiments/h3_progressive/stage5/frontier/screen --variants HH_a HH_b HH_c HHH_t HHH_u LHH_t050 LHH_t0375 LH_b050 --ids T01_P1 T03_FACE T04_TEXT I01_P5 I02_FACE F01_CLAP F05_STATIC_FACE --seeds 0 --launch-record '{TASK}' --workload-record '{WORK}' --capture-block experiments/h3_progressive/stage5/train_prepare/real_block_124.pt
.venv_h3_runtime/bin/python experiments/h3_progressive/stage5/frontier/evaluate.py --phase screen --variants HH_a HH_b HH_c HHH_t HHH_u LHH_t050 LHH_t0375 LH_b050
.venv_h3_runtime/bin/python experiments/h3_progressive/stage5/frontier/analyze.py --phase screen
```

full从selection.json取selected_for_full，不手动改筛选规则。每个入选配置用同一run.py、独立label，去掉--ids、--seeds设0 1 2、输出full/。每批≤3500秒，F/G GPU错峰。评测phase full，最后build_review.py生成48对匿名E对HHH页面，密钥在review目录外。CPU质量沿用metrics.py、flow_warp.py、stage4逐帧清晰度/真实RAFT幅值，统计沿用成对10k bootstrap；不把audio LUFS原值作越高越好。

G的学生在三个两步子集中按预注册screen_distance选择（同分再比MUSIQ+Laplacian、P1速度），记录在selection.json。E全集候选和G两步学生可以不同，避免把低网格组合当作HH-LoRA学生。

## 本轮全集确认

selection.json 已固定 HHH_t，八配置均未过筛选，此批为预定反例确认；原四步回归逐元素一致。原始命令与退出结果分别以 task_full_HHH_t.json、driver_full_HHH_t.log 及资源/cleanup 文件为准。

```bash
.venv_h3_runtime/bin/python experiments/h3_progressive/stage5/run_batch.py --folder experiments/h3_progressive/stage5/frontier --label full_HHH_t --visible 0 --port 29803 -- .venv_h3_runtime/bin/python experiments/h3_progressive/stage5/frontier/run.py --output experiments/h3_progressive/stage5/frontier/full --variants HHH_t --seeds 0 1 2 --launch-record '{TASK}' --workload-record '{WORK}'
.venv_h3_runtime/bin/python experiments/h3_progressive/stage5/frontier/evaluate.py --phase full --variants HHH_t
.venv_h3_runtime/bin/python experiments/h3_progressive/stage5/frontier/analyze.py --phase full
.venv_h3_runtime/bin/python experiments/h3_progressive/stage5/frontier/build_review.py
```

质量评测、分析和盲测生成需在全集批次完整退出且资源通过后运行；重 CPU 评测与正式完整请求计时错峰。盲测顺序只生成一次，已有 index.html 时拒绝覆盖。

全集 CPU 本轮先串行完成 12 条质量后，为缩短等待中止串行 driver，保留完整 JSON，改为四个互不重叠 prompt 子树调用同一 metrics.py / flow_warp.py；所有指标完成 48 条，随后 anti 四 worker。每条数值与原算法相同，分片 n_prompts 描述各自可见输入数量，最终统计以冻结48条为准。原中断见 full_evaluate.log；完整命令列表见 full_cpu_record.json。

```bash
.venv_h3_runtime/bin/python experiments/h3_progressive/stage5/frontier/full_cpu_batch.py
```
