# 视觉检查记录

- 已查看 `figures/mechanism_roi_audit.png`，I02固定框覆盖嘴唇/牙齿，F01框覆盖双手主要接触区。背景是固定边缘ROI，未人工追踪或语义分割。
- 已查看 `T04_TEXT_quick_crop.png`、`I02_FACE_quick_crop.png`、`F01_CLAP_quick_crop.png`，均为同一中间帧dense/freeze/first/guide/joint并列。
- T04中间帧招牌新方法与freeze未见新增细节，与实际未触发新增提交一致。
- I02嘴部和F01手部相对dense有形态/纹理变化；first、guide、joint未显示一致的细节恢复方向。单帧不代表时间一致性，最终以全时长指标/视频和多帧接触表复核。
- 完整原声视频保存在closed，局部对照完整时长保存videos。截图只辅助视觉检查，不替代完整视频。
