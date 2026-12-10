### 八、最新闭环的完整原声视频

- 画面条件：seed 0、1344×768、24 fps，沿用各场景完整生成长度；所有单格都是完整画面、完整时长视频。四步、freeze、第一步、引导、联合对应上一节实测配置。

#### 正式留出场景

| 场景 | 四步 | 现有 freeze | 第一步修正 | 后续引导 | 联合 |
| --- | --- | --- | --- | --- | --- |
| T04_TEXT | ![latest_T04_TEXT_dense](videos/latest_T04_TEXT_dense.mp4) | ![latest_T04_TEXT_freeze](videos/latest_T04_TEXT_freeze.mp4) | ![latest_T04_TEXT_first](videos/latest_T04_TEXT_first.mp4) | ![latest_T04_TEXT_guide](videos/latest_T04_TEXT_guide.mp4) | ![latest_T04_TEXT_joint](videos/latest_T04_TEXT_joint.mp4) |
| I03_ANIMAL | ![latest_I03_ANIMAL_dense](videos/latest_I03_ANIMAL_dense.mp4) | ![latest_I03_ANIMAL_freeze](videos/latest_I03_ANIMAL_freeze.mp4) | ![latest_I03_ANIMAL_first](videos/latest_I03_ANIMAL_first.mp4) | ![latest_I03_ANIMAL_guide](videos/latest_I03_ANIMAL_guide.mp4) | ![latest_I03_ANIMAL_joint](videos/latest_I03_ANIMAL_joint.mp4) |
| I05_SHIP | ![latest_I05_SHIP_dense](videos/latest_I05_SHIP_dense.mp4) | ![latest_I05_SHIP_freeze](videos/latest_I05_SHIP_freeze.mp4) | ![latest_I05_SHIP_first](videos/latest_I05_SHIP_first.mp4) | ![latest_I05_SHIP_guide](videos/latest_I05_SHIP_guide.mp4) | ![latest_I05_SHIP_joint](videos/latest_I05_SHIP_joint.mp4) |
| F04_SHIP | ![latest_F04_SHIP_dense](videos/latest_F04_SHIP_dense.mp4) | ![latest_F04_SHIP_freeze](videos/latest_F04_SHIP_freeze.mp4) | ![latest_F04_SHIP_first](videos/latest_F04_SHIP_first.mp4) | ![latest_F04_SHIP_guide](videos/latest_F04_SHIP_guide.mp4) | ![latest_F04_SHIP_joint](videos/latest_F04_SHIP_joint.mp4) |

- 观察：星舰参考族的第一步修正有局部评分改善，其他场景未呈现一致收益；结合正文中的误差、提交覆盖与耗时判断。

#### 嘴部与手部机制样例

| 场景 | 四步 | 现有 freeze | 第一步修正 | 后续引导 | 联合 |
| --- | --- | --- | --- | --- | --- |
| I02_FACE | ![latest_I02_FACE_dense](videos/latest_I02_FACE_dense.mp4) | ![latest_I02_FACE_freeze](videos/latest_I02_FACE_freeze.mp4) | ![latest_I02_FACE_first](videos/latest_I02_FACE_first.mp4) | ![latest_I02_FACE_guide](videos/latest_I02_FACE_guide.mp4) | ![latest_I02_FACE_joint](videos/latest_I02_FACE_joint.mp4) |
| F01_CLAP | ![latest_F01_CLAP_dense](videos/latest_F01_CLAP_dense.mp4) | ![latest_F01_CLAP_freeze](videos/latest_F01_CLAP_freeze.mp4) | ![latest_F01_CLAP_first](videos/latest_F01_CLAP_first.mp4) | ![latest_F01_CLAP_guide](videos/latest_F01_CLAP_guide.mp4) | ![latest_F01_CLAP_joint](videos/latest_F01_CLAP_joint.mp4) |

- 观察：嘴部和手部的变化局部且方向混合；这两条属于训练机制样例。

#### 三步 HHH：完整原声速度基线

| 场景 | 三步 HHH |
| --- | --- |
| T04_TEXT | ![latest_T04_TEXT_HHH](videos/latest_T04_TEXT_HHH.mp4) |
| I03_ANIMAL | ![latest_I03_ANIMAL_HHH](videos/latest_I03_ANIMAL_HHH.mp4) |
| I05_SHIP | ![latest_I05_SHIP_HHH](videos/latest_I05_SHIP_HHH.mp4) |
| F04_SHIP | ![latest_F04_SHIP_HHH](videos/latest_F04_SHIP_HHH.mp4) |

- 观察：三步使用自己的时间表，视频对应独立三步推理；正式留出平均请求 23.622 秒，局部质量取舍见主表。

| 场景 | 三步 HHH |
| --- | --- |
| I02_FACE | ![latest_I02_FACE_HHH](videos/latest_I02_FACE_HHH.mp4) |
| F01_CLAP | ![latest_F01_CLAP_HHH](videos/latest_F01_CLAP_HHH.mp4) |

- 观察：三步使用自己的时间表，视频对应独立三步推理；正式留出平均请求 23.622 秒，局部质量取舍见主表。

#### 同步播放的完整时长局部视频

| 文字招牌 | 人脸嘴部 | 拍手手部 |
| --- | --- | --- |
| ![latest_T04_TEXT_local_full](videos/latest_T04_TEXT_local_full.mp4) | ![latest_I02_FACE_local_full](videos/latest_I02_FACE_local_full.mp4) | ![latest_F01_CLAP_local_full](videos/latest_F01_CLAP_local_full.mp4) |

- 观察：局部视频额外展示细节，时长与完整视频一致；上方完整画面视频保留全局构图与原声。
