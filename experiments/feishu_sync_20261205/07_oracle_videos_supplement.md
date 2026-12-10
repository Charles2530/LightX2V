#### Oracle 重放补充完整视频

- 条件：文字 / 人脸 / 拍手，seed 0，1344×768、24 fps，243 / 192 / 124 帧；以下为两轮重放的完整时长局部对照，保留原声。

- 对照：风险判据 50% 重放。

| 场景 | 完整原声视频 |
| --- | --- |
| T04_TEXT | ![风险判据 50% 重放 T04_TEXT](videos/context_confirmation_20261201_T04_TEXT_风险判据_50%_重放.mp4) |
| I02_FACE | ![风险判据 50% 重放 I02_FACE](videos/context_confirmation_20261201_I02_FACE_风险判据_50%_重放.mp4) |
| F01_CLAP | ![风险判据 50% 重放 F01_CLAP](videos/context_confirmation_20261201_F01_CLAP_风险判据_50%_重放.mp4) |

- 观察：oracle 均值可改变局部提交结果，简单预测与风险选集的收益未跨三个场景保持一致；对应数值见本节表格。

- 对照：固定规则第 2 步修正。

| 场景 | 完整原声视频 |
| --- | --- |
| T04_TEXT | ![固定规则第 2 步修正 T04_TEXT](videos/context_repair_decision_20261201_T04_TEXT_固定规则第_2_步修正.mp4) |
| I02_FACE | ![固定规则第 2 步修正 I02_FACE](videos/context_repair_decision_20261201_I02_FACE_固定规则第_2_步修正.mp4) |
| F01_CLAP | ![固定规则第 2 步修正 F01_CLAP](videos/context_repair_decision_20261201_F01_CLAP_固定规则第_2_步修正.mp4) |

- 观察：oracle 均值可改变局部提交结果，简单预测与风险选集的收益未跨三个场景保持一致；对应数值见本节表格。
