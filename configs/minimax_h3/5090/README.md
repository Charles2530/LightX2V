# MiniMax-H3 RTX 5090 formal configurations

These files are the declared, reproducible configurations for the local RTX
5090 experiments. They contain no calibration or smoke entry. Run a formal
request with:

```bash
CUDA_VISIBLE_DEVICES=0 tools/h3_5090/run_formal.sh \
  --config dpcache90_3of4_t2av.json \
  --task t2av \
  --prompt "..." \
  --output experiments/minimax_h3/formal_runs/dpcache90_3of4_t2av/video.mp4
```

`dpcache90_3of4_t2av.json` uses the checked-in DPCache cost table and the
production compile/VAE settings. DPCache calibration is intentionally absent
from this directory. `jev_proxy_*` is a local step-rule proxy, not a real JEV
checkpoint. `veda90_t2av.json` and `sla_triton95_t2av.json` are retained as
research comparisons because they generated complete videos but were slower
than the production Sage2/DPCache path in the measured tests.

### FL2AV DPCache 复测

`dpcache90_3of4_fl2av.json` 已在完整 1344×768 尺寸完成 compile warmup 后的正式请求。相同挥手 prompt、seed=42 的 `control90` 基线为 65.675 s wall / 52.651 s DiT steps；DPCache 结果为 56.285 s wall / 43.256 s DiT steps，端到端提速 14.3%，DiT steps 提速 17.8%。输出和指标在 `/mnt/afs_1/charles/experiments/minimax_h3/formal_runs/dpcache90_3of4_fl2av/`。抽帧显示人物、背景和挥手结构保持，但 Taylor 预测末步的运动手部有轻微纹理/重影差异，因此目前标为 `production_candidate`，需要听评后再作为等质部署方案。
