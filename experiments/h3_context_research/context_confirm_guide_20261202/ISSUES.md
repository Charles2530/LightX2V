# 实验脚本问题记录

- 12-02 11:01 UTC：selected pilot 构造 scheduler 时继承非零 beta，普通配对 base 被引导，beta0位等断言失败。无 paired.pt、无测试结果写出；最小修复为采集 B0 前强制 guide_beta=0。保留失败日志 pilot_calibration_baseline_failure.log，重跑完整校准，依靠原断言复核。LightX2V 未改动。

- 12-02 11:26 UTC：前台工具会话以SIGTERM/143结束，同时父pipeline/监控退出，无Python异常；发生在正式dense预热，尚无计时记录。原因未确认。保留closed_point1.log，改用nohup脱离前台会话重启预热，正式记录仍从完整预热后开始。

- 12-02 11:31 UTC：HHH三步预热失败，模型只加载4步AdaLN缓存，缺少三步timestep (.076923,.142857)。已查到既有3步缓存，最小外部修复为请求计时前预加载并合并3/4步缓存；不关闭缓存、不改变权重/调度。此前仅dense预热完成，零正式计时；修复后全组重新预热。
