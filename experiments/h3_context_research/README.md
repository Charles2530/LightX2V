# Context, risk and commitment experiments

These are portable text snapshots of six existing experiment directories.
Scripts, configuration snapshots, CSV/JSON metrics and reports are included;
raw tensors, model checkpoints, generated videos and environment installations
remain in the original AFS directories.

| Experiment | Question | Result |
| --- | --- | --- |
| [context_saturation_20261130](context_saturation_20261130/SUMMARY_zh.md) | Does context affect continuation uncertainty? | Spatial and reference interventions affect variance; audio and temporal effects are mixed |
| [context_confirmation_20261201](context_confirmation_20261201/README.md) | Is branch risk a better commitment criterion? | Additional offline ranking information, without consistent local-quality gains in replay |
| [contextual_repair_20261201](contextual_repair_20261201/README.md) | Can simple predictors or small residual heads recover oracle repair? | Oracle gains exist locally; tested heads do not recover them consistently |
| [context_repair_decision_20261201](context_repair_decision_20261201/decision_report.md) | Does repair meet predefined method-selection rules? | Coverage and held-out oracle-recovery requirements fail |
| [context_vs_history_20261202](context_vs_history_20261202/decision_report.md) | Does context improve over matched own-history prediction? | No consistent cross-scene improvement; strict calibration adds zero safe commitments |
| [context_confirm_guide_20261202](context_confirm_guide_20261202/decision_report.md) | Do first-step confirmation and later guidance improve closed-loop inference? | No additional speedup on held-out prompts; limited reference-family quality gains |

`source_manifest.json` maps included files to their original server locations.
All 72 continuation branches were reused, rather than regenerated. Branch mean
and variance are offline targets or oracle references, not online inputs.

The final aligned own-history comparison is exported from its `final/` directory.
The latest report uses 12 prompts × 2 seeds with prompt-level train/calibration/test
separation. Use each directory's report for its exact split, normalization,
commands, quality metrics and stopping decisions.

Full videos are published in the
[consolidated Feishu document](https://oi1te0vzc7x.feishu.cn/wiki/NBcpwFc30iAAnXkLw0vcd9Tqnxc).
