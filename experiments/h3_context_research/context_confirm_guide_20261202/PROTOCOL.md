# 第一歩上下文确认与已确认上下文引导

- 飞书只读，计划v2 revision34，旧计划revision578；正文、outline、读入哈希保存documents/audit。历史结果与新实测分列。
- spec-h3 commit71b4e9dc，原有5个dirty文件不动。原始75文件SHA256审计；不生成新续采分支。实验代码在本目录。
- split在看本轮结果前固定：train T01_P1/I02_FACE/F01_CLAP/I04_BAKERY，cal T03_FACE/I01_P5/F02_RAMEN/F03_BAKERY，test T04_TEXT/I03_ANIMAL/I05_SHIP/F04_SHIP，每prompt seed0/1。train/cal面包店共享参考，明确存在参考风格相似；测试参考蛇/星舰不在train/cal。
- T04仅做旧数据核对、beta0/布局验证，不按T04质量筛选或标阈值。I02/F01既有seed0 normal dense可复用；其余缺草稿则新采正常dense。目标共24条，4步草稿、xt视频/音频、可见参考和sigma都保存。测试在参数冻结后统一采集评价。
- 模型四步Euler，shift6/3，90%Sage2，patchLinear，LightVAE，单卡RTX5090；native freeze tau.2/max.6/stride2/bucket1024/current sigma。无LoRA、音频保护或动态Support。
- target token96坐标=24通道×2×2；排除条件前缀。距离mean96 squaredL2，以当步draft norm中位数平方/96归一，同一组候选固定同一scale。dense最终值仅作标签/评估。
- 第一歩匹配：3×3低频布局，±2grid局部搜索；报告best/second margin、环邻域结构误差、反向cycle、位移和支持范围；同位置单列。固定融合.1/.25/.5/1及可靠性自适应.5*r。位置错位379格作负对照。
- A3/A4/A5同96维线性输入、96维输出，共9312参数，训练4prompt×2seed×6000token=48000，ridge alpha.1。共同64维自身信息，A3额外32维是共同64维冗余投影；A4/A5额外32维上下文。自身只当前/过去draft和sigma/k，第一步无未来历史。训练标签改为同seed dense final−draft，不用branchmean。
- verifier训练集拟合log1p真实提交误差，cal集定阈值，精度目标95%，至少256token；三容限统一取cal第3步原草稿误差10/25/50分位，所有决策步使用同三个容限，分别报告覆盖曲线。推理不读dense final、未来mask、分支V。cal阈值迁移到test后的实际精度另报。
- B引导只在第3前向，候选beta.25/.75，layers早0/1、中24/25、晚48/49（50层）。S在第2步结束固定，active U完全计算，context选择与噪声相同。B0普通，B1置信度，B2同总增强量均匀，B3置信度错位，B4相近序列/空间位置未确认来源诊断；纹理未严格配平，解释受限。S来自native、第一步在线策略、dense oracle集合（仅诊断）。
- 保留真实SLA mask，不引入新连接。外部Sage2+同mask修正kernel实现logit bias，softmax在原key集合内归一化。beta0直接原生Sage2位等。修正QK使用原int8量化还原；PV修正为BF16/FP32累积，区别于原FP8PV，数值检查保存。额外mask计算、kernel、特征/验证计入request。
- 选参数只用train+cal；冻结后test才评价，不能根据test选择beta/层组/容限。训练筛选未发现跨两个探针稳定的正净增益，仍选择训练平均误差最优的非零候选，先做校准配对，再固定用于实际闭环；是否推荐与是否测量分开。first拒绝所有token时照常运行并报告零覆盖。
- 正式闭环test4prompt×2seed，dense/HHH/freeze/first/guide/joint，另加verify-only诊断以分离新验证器和引导。每输入/方案进程内先预热再交错3次测完整请求；模型加载/诊断写盘不计入，正常编码、匹配、预测、pack、DiT、VAE、完整原声保存都计入。两种预算/质量口径分别报告；同掩码控制不得冒充可部署加速。
- GPU只使用空闲卡；正式测速时不并发其他自己的GPU/CPU评测作业，记录设备利用率和外来进程边界。所有视频ffmpeg整段解码。

- 校准引导候选在4cal prompt×2seed固定S配对测试，B0/B1/B2/B3/B4。该阶段重标定第3步extra verifier的阈值，freeze+verify-only与guide/joint共用同一阈值。弱结果也测非零引导，不用beta0冒充方法实测。
- 条件前缀从目标token总数中排除；另外给出排除目标首帧、FL2AV尾帧时刻的覆盖率，避免把已知关键帧时刻的重复重建计为新背景能力。此额外分组只作评价，不改变已冻结策略。
- 背景是固定左右边缘ROI，未做语义分割；static/displaced/occluded是可见对应可靠性代理，不是人工真值。纹理另以参考图像32x32灰度Laplacian方差分层。嘴/手ROI只在机制场景，正式4prompt测试未覆盖说话人/拍手，不能声称其跨prompt泛化。
- 冻结参数后增加I02/F01 seed0真实闭环诊断，dense/HHH/freeze/first/guide/joint各预热一次＋正式一次；用于嘴/手完整输出和Sync检查。训练场景、不选择新参数、单次速度不作统计结论，也不并入4prompt留出主表。
