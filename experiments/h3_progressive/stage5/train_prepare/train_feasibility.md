# 两步质量 LoRA（D1）训练可行性

124 帧在冻结 FP8 基座、两卡 FSDP2、逐层 checkpoint 和激活 CPU offload 下，rank-64 attention、rank-64 全投影及 rank-128 attention 均完成真实 D1 首状态的完整前后向。rank-128 全投影以及 243 帧最低档反向 OOM。rank-64 attention 完成了学习率 0 的 1 步和 1e−6 的 10 步干跑，并成功导出、动态加载适配器；FP8 重量化合并未通过等值验收。正式训练步数为 0。

## 输入、模型与目标

沿本地 Diffusers f112184d8b888456b66e2f68e2b79c698cb5de39 的 H3 架构，载入与部署相同的 Turbo-SLA 合并 FP8 checkpoint。33.1B BF16 基座原约 61.70 GiB，实际合并 checkpoint 为 31.692 GiB；使用生产 BF16 缓存 AdaLN 后，移除未执行的冻结 AdaLN 大矩阵，模型冻结参数 storage 为 19.508 GiB。没有整基座 BF16 复制。全投影目标 312 项包含 12 项 BF16 refiner，attention 208 项包含 8 项 refiner。

学生 HH_c 使用 video [1,0.947368443,0]、audio [1,0.899999976,0]；教师为 HHHH。真实 124 帧训练输入 video/audio/text 行数为 37296/414/22，packed 37732；243 帧为 72576/810/22，packed 73408。

干跑只用学生首状态预测 x0 对齐教师最终视频/音频 latent，并以 0.1 权重保持教师首状态的 velocity，视频和音频各自取 mean MSE。当前 AdaLN 只对应这一时间对；完整多状态 D1 需要逐状态切换全部缓存表。

## 可导 FP8 与数值对齐

`fp8_linear.py` 前向调用生产 FP8-F16（主干 activation qmax=7）及 SGL 实现，反向使用逐投影反量化 BF16 权重求 dX=dY@W，冻结基座不求梯度。这是输入梯度代理，不是量化 rounding 的真实导数。

专用真实 F01 部署请求捕获 50 层 Q/K/V 各首 16 行，150 项前向与生产函数逐元素相等、BF16 代理 dX 相对 L2 最大 0。另从真实 block0 hidden [41918,5376] 起，以 native dense 输出推进输入，50 层训练实现对 native dense 的逐层余弦全部 >0.999，最低 0.999173537（block49）；各层六个主 FP8 投影共 300 项在 dense 输入首 16 行上前向相等、代理 dX 零差。该检查不等于 Sage 部署 FFN 激活的完整反向。

native dense 对 Sage2/SLA90 的层内余弦为 0.960733593–0.999977647，属于部署注意力差距。首 block 完整前后向 12.975 秒、峰值 14.574 GiB，梯度有限。50 层前向与小投影反向的 scope 单列，完整模型反向以容量批次为证。

## 容量实测

2×RTX 5090，各配置独立批次，均使用真实 D1 目标。下表成功档均为学习率 0 的一次完整前向、反向及 FP32 Adam 优化器干跑，LoRA 本地分片逐位不变；时间不含模型加载。所有批次资源检查通过、退出清理正常。

| 帧数 | LoRA | 激活 CPU offload | 状态 | 计算与优化器 / s | allocated 峰值 / GiB | reserved 峰值 / GiB |
|---:|---|---|---|---:|---:|---:|
| 124 | r64 attention | 否 | 前向 OOM | — | 25.146 | 30.227 |
| 124 | r64 attention | 是 | 通过 | 80.545 | 23.656 | 29.477 |
| 124 | r64 全投影 | 是 | 通过 | 80.832 | 26.967 | 30.551 |
| 124 | r128 attention | 是 | 通过 | 84.125 | 24.156 | 29.404 |
| 124 | r128 全投影 | 是 | 反向 OOM | — | 24.958 | 30.238 |
| 243 | r64 attention | 是 | 反向 OOM | — | 26.280 | 30.277 |

r64 attention124 每卡加载后 10.235 GiB，实际将 51 个 BF16 保存张量、共 19.270 GiB 移至 CPU；FSDP 没有将激活除以 2。成功档 host max RSS 约 22.1–22.3 GiB/rank。r128 全投影124申请 2.02 GiB 时余量 1.85 GiB，243 最低档申请 3.92 GiB 时余量 2.85 GiB，保留分配器碎片影响。更大的 243 配置未运行，不算实测失败。逐 rank 原值、错误栈与资源证据见 `capacity_matrix.json` 及对应 batch JSON。

## 十步非零学习率与部署验证

`dryrun11_r64attn124` 使用 r64 attention124/offload，完成 lr0 一步加 lr1e−6 十步，739.669 秒，峰值 allocated/reserved 为 24.279/29.488 GiB。首步参数逐位不变，11 个 loss 及梯度均有限；loss 从 1.10394 波动至 1.15785，未证明收敛或画质改善。资源 1176 samples 通过、cleanup0。适配器 `dryrun_lora.safetensors` 含 416 个原生 LoRA 张量，334025040 字节，alpha=64。

`adapter_validation` 在真实 F01 seed0 124 帧上加载适配器，208 个投影的 B 均非零；consumer 对 separate 的最终 AV latent 逐元素相等。反量化 BF16 合并后 qmax14 重量化到 FP8，视频/音频相对 L2 为 0.245837/0.231180，余弦 0.969731/0.975153，未等值。因此动态加载通过，FP8 合并路线未通过等值验收；此次仅任务内内存合并，未导出独立 merged checkpoint。资源 280 samples 通过、cleanup0。

## 轨迹数据与外推

50 条独立训练 prompt 与冻结评测集经 NFKC、casefold、空白规范化后无重复，未作语义重复审查。每条保存教师四步输入/velocity、最终 AV latent、学生两步输入、prompt embedding 和布局，关闭 RGB 解码。50/50 文件校验、有限性、精确 sigma 和初始教师/学生 AV 相等检查通过，总计 7970462554 字节（7.4231 GiB）。sample000 与 sample013–049 共 38 条来自资源验收通过的批次，sample001–012 来自监测父进程中断批，只认内容。逐条来源与完成时间见 `data_HH_c/validation_full.json`。

时间仅取资源通过恢复批排首编译后的 n=36，均值 26.59594 秒、中位 24.85951 秒；当时 GPU0 与 E 的 CPU 评测并行，排模型加载。按实测均值与全50平均大小线性外推，N500 约 3.6939 小时/74.2307 GiB，N2000 约 14.7755 小时/296.9229 GiB，不作多卡缩放。生成器 `report.json` 保留全样本均值，正式外推以 validation 为准。

独立 243 帧轨迹 1 条为 309991221 字节，103.349 秒含新形状首次编译，n=1 不作稳态外推；内容审计、资源361 samples 和退出清理通过。

## 复现与限制

入口见 `COMMANDS.md`，数值证据为 `projection_124.json`、`all_blocks124_gpu0_retry1.json`、`capacity_matrix.json`、`dryrun11_summary.json` 和 `adapter_validation/report.json`。CPU 合同测试使用实际脚本末尾命令，模型 dryrun 与正式训练分开计数；这些结果只覆盖当前真实首状态，完整多状态训练及人工质量验收仍待后续决策。

原始异常全部保留：首数据捕获访问已清理 inputs/layout、首 all-blocks 错遍历未执行 AdaLN、guard JSON 写入竞争、数据父会话143中断与 GPU1 上下文残余忙碌。修复及来源记录分别在原日志、`data50_gpu0_interrupted.json`、逐条 provenance 与 `stage5/hardware_recovery/`；不将异常批的速度和资源结果改写为通过。
