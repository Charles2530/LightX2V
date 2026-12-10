# H3 research archive

This branch records the H3 experiments through December 2026. Start with the
[method-selection summary](feishu_sync_20261205/00_latest_summary.md) and the
[latest held-out evaluation](h3_context_research/context_confirm_guide_20261202/第一步上下文确认与后续引导-1202-2254.md).

## Main findings

- Adjacent-draft token freeze reduces actual request latency. The latest held-out
  evaluation measured 29.527 s for dense four-step inference and 25.695 s for
  freeze (1.149×); earlier three-scene measurements were approximately 1.2×.
- Spatial neighbors and references affect continuation uncertainty. An oracle
  branch mean can reduce some submission errors, but tested context predictors
  did not consistently improve over token history on held-out videos.
- First-step reference correction, later confirmed-context guidance, and their
  combination measured 25.705 / 25.769 / 25.812 s. They did not improve average
  latency over existing freeze. Three-step inference measured 23.622 s.
- Keep existing token freeze as the default. Oracle replay, real inference,
  local quality changes, and historical measurements are reported separately.

## Contents

| Directory | Contents |
| --- | --- |
| [h3_context_research](h3_context_research/README.md) | Six rounds of context, risk, repair, self-history and held-out method experiments |
| [feishu_sync_20261205](feishu_sync_20261205/00_latest_summary.md) | Consolidated conclusions, tables, selected figures and publication helpers |
| [h3_progressive](h3_progressive/REPORT.md) | Progressive resolution, caching, quality, profiling and training studies |
| [H3 5090 tools](../tools/h3_5090/) | Formal runners and research patches |
| [H3 5090 configs](../configs/minimax_h3/5090/) | Fixed inference configurations |
| [Legacy scripts](../archive/h3_legacy_scripts/README.md) | Earlier experiment and report helpers |

## Full videos and raw results

- [H3 token saturation experiments — consolidated results and full audio videos](https://oi1te0vzc7x.feishu.cn/wiki/NBcpwFc30iAAnXkLw0vcd9Tqnxc)
- [H3 paper plan](https://oi1te0vzc7x.feishu.cn/wiki/ECGpwWNXLiXMP9kLZj2ctCg6n5d)
- [Paper plan v2](https://oi1te0vzc7x.feishu.cn/wiki/EJ1DwkfA2isZ2gkqV9Wczjoenqc)

The consolidated document contains 69 full-duration audio videos and 20 figures.
Local media references in historical reports resolve within the original AFS
experiment directories; use the Feishu document for playback.

Raw latents, checkpoints, generated videos, logs, CUDA caches and installed
dependencies remain on AFS under `/mnt/afs_1/charles/experiments/` and the
original project directories. They are not Git source files. No raw experiment
outputs were deleted while preparing this archive.

The archived code baseline is `spec-h3` commit
`71b4e9dc03ac842ab6fa0743abb0410f7506a439`, with the local H3 backend and decoder
changes preserved in this archival commit. Experiment scripts retain their
original server paths; model weights and external runtime dependencies must be
provided to rerun them.
