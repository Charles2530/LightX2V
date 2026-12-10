# G训练准备执行入口

已完成 50 层/300 投影检查、50 条124帧与1条243帧轨迹审计、完整容量矩阵、11步干跑以及动态/合并部署验证。结果以 train_feasibility.md、capacity_matrix.json、dryrun11_summary.json 和 adapter_validation/report.json 为准。以下命令均为复现入口，重跑必须使用新 label/output；FP8 重量化合并未等值。

已有label不能覆盖重跑watch目录；每次新运行用独立label/output。普通run_batch默认监测两卡；只在主agent明确隔离GPU1驱动故障时，单卡诊断额外传`--devices GPU-a744b96f-a2a0-8a25-ca2d-4ee6774bc117`。这不放宽GPU0 idle、祖先竞争检查或cleanup。

```bash
.venv_h3_runtime/bin/python -m pytest experiments/h3_progressive/stage5/train_prepare/test_fp8_linear.py -q
.venv_h3_runtime/bin/ruff check --ignore E402 experiments/h3_progressive/stage5/train_prepare experiments/h3_progressive/stage5/run_batch.py tools/h3_5090/run_progressive_guarded.py
.venv_h3_runtime/bin/ruff format --check experiments/h3_progressive/stage5/train_prepare experiments/h3_progressive/stage5/run_batch.py tools/h3_5090/run_progressive_guarded.py
```

两卡最低 offload 批复现（已实测通过，复跑须换 label/output）：

```bash
.venv_h3_runtime/bin/python experiments/h3_progressive/stage5/run_batch.py --folder experiments/h3_progressive/stage5/train_prepare --label fsdp64attn124_offload --visible 0,1 --port 29841 -- .venv_h3_runtime/bin/python -m torch.distributed.run --standalone --nproc_per_node=2 experiments/h3_progressive/stage5/train_prepare/gpu_probe.py --mode fsdp --input experiments/h3_progressive/stage5/train_prepare/real_block_124.pt --output experiments/h3_progressive/stage5/train_prepare/fsdp64attn124_offload.json --rank 64 --attention-only --frames 124 --activation-cpu-offload --objective-data experiments/h3_progressive/stage5/train_prepare/data_HH_c/sample_000.pt --launch-record '{TASK}' --workload-record '{WORK}'
```

必须检查两个`_rank0/1.json`的`status`、optimizer步数、loss/grad、lr0不变、保存tensor dtype/bytes，不只看launcher0。当前真实教师目标只覆盖学生首状态与首HHHH保持项，不是完整多状态D1；不带objective-data则是显式零目标容量smoke。后续在可行offload档位比较rank64/128×全312/attention208；原标准checkpoint最低档OOM后，不盲重复四档同类失败。

容量通过后同命令可用`--steps 11 --save-adapter experiments/h3_progressive/stage5/train_prepare/dryrun_lora.safetensors`做lr0一步与lr1e-6十步，保存原生键/alpha，正式训练计数仍0。若单步时长显示11步超现有3500s上限，先处理执行分段或明确超时，不能把截断步数算完成。

243帧独立真实样本已生成（data243_gpu0），下式为复现入口，需换新label/output，不resize124、不覆盖已有目录：

```bash
.venv_h3_runtime/bin/python experiments/h3_progressive/stage5/run_batch.py --folder experiments/h3_progressive/stage5/train_prepare --label data243 --visible 0 --port 29841 -- .venv_h3_runtime/bin/python experiments/h3_progressive/stage5/train_prepare/generate_data.py --student HH_c --frames 243 --limit 1 --output experiments/h3_progressive/stage5/train_prepare/data_HH_c_243 --launch-record '{TASK}' --workload-record '{WORK}'
```

`generate_data`只有.pt+.json齐全、frames/student相同才跳过；50条已生成，恢复前先核对provenance。`data_HH_c/validation_full.json`含50内容验收、38资源通过来源、12中断批内容来源；时耗外推只用资源通过的恢复批稳态36条。

非零干跑adapter生成后验证消费者、separate及内存FP8合并：

```bash
.venv_h3_runtime/bin/python experiments/h3_progressive/stage5/run_batch.py --folder experiments/h3_progressive/stage5/train_prepare --label adapter_validation --visible 0 --port 29841 -- .venv_h3_runtime/bin/python experiments/h3_progressive/stage5/train_prepare/validate_adapter.py --adapter experiments/h3_progressive/stage5/train_prepare/dryrun_lora.safetensors --student HH_c --output experiments/h3_progressive/stage5/train_prepare/adapter_validation --launch-record '{TASK}' --workload-record '{WORK}'
```

真实F01 seed0/124帧比较最终AV latent的equal/max/L2/cosine。合并反量化BF16+LoRA后qmax14重定量，不预设与dynamic相等；移除LoRA后恢复exact subset AdaLN表。只做任务内内存合并，不导出第二份32GiB checkpoint；不能冒充独立merged checkpoint载入验收。

全50层对齐复现用`gpu_probe.py --mode all-blocks --input .../real_block_124.pt --output <新输出>`配独立run_batch标签。起点是真实block0 hidden，后续由native dense推进；完整block forward-only，300小投影另测backward，不等同50层全模型backward。150真实Sage部署激活QKV结果另保留。

实际11步与部署验证命令见task_dryrun11_r64attn124.json和task_adapter_validation.json；前者lr0一步+lr1e-6十步、导出416张量，后者consumer/separate AV等值而FP8重新量化合并漂移。复现11步需为run_batch换新label/output，并带`--steps 11 --save-adapter <新路径> --activation-cpu-offload --objective-data data_HH_c/sample_000.pt`。资源与数值结论须分别核验，launcher0不代表容量或合并通过。
