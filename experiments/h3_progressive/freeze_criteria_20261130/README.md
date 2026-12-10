# H3 冻结判据对比

本目录保存本轮完整实验。中文结果见 `SUMMARY_zh.md`，离线 AUROC/AP 和四象限分析见 `OFFLINE_zh.md`，机器可读总表见 `results.csv`、`results.json`。

- `inputs.json`、`inputs/` 固定三个场景的文本和参考图，seed 0、1344×768；`config.json` 固定基线配置，`metadata.json` 记录判据与口径。
- `raw_latents/` 复制上一轮的72个分支终态及dense每步x_t、x0；`offline/` 保存分支均值、V/R/L标签、逐token分数和1000次bootstrap区间。
- `criteria_scheduler.py` 继承原生token saturation scheduler，复用稠密/打包前向、平滑、格点上下文与分桶。冻结在第2、3次主轨迹前向后发生。每步用同一p选择活跃token，p按场景和分桶精确标定到共同累计数量，见`calibration.json`。
- `online/<场景>/<策略_预算_seed>/` 保存完整原声`video.mp4`、终态`final_latents.pt`、每步打分/掩码/提交值`scores_and_commits.pt`、`timing.json`、全图和局部`quality.json`及逐帧数组。人脸还有SyncNet的原始特征、距离曲线、脸框和评分。
- `assets/` 保存每场景每步四象限PNG/PDF/SVG、冻结比例曲线、MUSIQ曲线、16帧局部网格、完整时长局部对比视频；局部四行视频保留A的音轨，逐策略原声在各自完整视频中。
- `freeze_steps.jsonl` 汇总全部策略每次主轨迹前向的冻结比例。`verification.json`核对预算一致、冻结值保持、A/D首个选择相同、B/C配对扰动相同、风险分解恒等式及完整音视频解码。

下面从仓库根目录运行。只使用空闲GPU；两张卡可以分别运行独立场景，保持不同MASTER_PORT。CPU评测使用既有vbench环境。

```bash
/mnt/afs_1/charles/envs/vbench/bin/python experiments/h3_progressive/freeze_criteria_20261130/offline.py
/mnt/afs_1/charles/envs/vbench/bin/python experiments/h3_progressive/freeze_criteria_20261130/offline_figures.py
CUDA_VISIBLE_DEVICES=0 MASTER_PORT=29682 .venv_h3_runtime/bin/python experiments/h3_progressive/freeze_criteria_20261130/run_online.py --ids T04_TEXT I02_FACE F01_CLAP
/mnt/afs_1/charles/envs/vbench/bin/python experiments/h3_progressive/freeze_criteria_20261130/evaluate.py
/mnt/afs_1/charles/envs/vbench/bin/python experiments/h3_progressive/freeze_criteria_20261130/sync_eval.py
python3 experiments/h3_progressive/freeze_criteria_20261130/report.py
/mnt/afs_1/charles/envs/vbench/bin/python experiments/h3_progressive/freeze_criteria_20261130/online_figures.py
/mnt/afs_1/charles/envs/vbench/bin/python experiments/h3_progressive/freeze_criteria_20261130/verify.py
```

已有完整结果会复用；若从零复现实验，应在空产物目录运行同一脚本与配置，避免混入其他代码版本的结果。GPU脚本使用原四步σ和原编译路径。离线L是dense终态相对当前草稿的损伤；k1/k2的固定d23仅是事后分数，另列当步可用的因果相邻差。
