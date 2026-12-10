# H3 实验飞书同步 · 2026-12-05

目标：[H3 token饱和实验](https://oi1te0vzc7x.feishu.cn/wiki/NBcpwFc30iAAnXkLw0vcd9Tqnxc)。

- `00_latest_summary.md` 为文首新增结论；`01`–`06` 为文末按研究问题归并的新增记录。
- `build_sync.py` 记录数值来源和原媒体路径，`media_manifest.json` 保存完整来源映射。
- `video_validation.json` 保存 69 条完整视频的时长、尺寸和音轨检查；全部含音轨且小于 20 MB。57 条为原完整画面，12 条为额外完整时长的局部对照。
- 所有媒体均在当前目录独立存放；原始实验结果保持原状。
- `outline_before.json` 为写前目录；各 `*_receipt.json`、`upload.log` 与 `upload_state/` 保存上传结果与续传状态。
- `readback.txt`、`blocks_after.json`、`outline_after.json` 与 `verification.json` 保存最终读回结果。

复现文稿：

```bash
python3 experiments/feishu_sync_20261205/build_sync.py
```

上传入口：`upload_all.py`，逐份追加正文后将总览插入文首。工具按内容去重续传。上传前需准备网络代理，并确保媒体文件是当前目录中的普通文件。
