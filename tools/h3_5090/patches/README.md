Runtime patches used by the declared 5090 configs:

- `h3_lightvae_patch.py`: official H3 LightVAE decoder replacement.
- `h3_vision_linear_patch.py`: equivalent Qwen vision Conv3d-to-Linear patch.
- `h3_profile_conditioner.py`: profiling hook used by the formal runner.
- `h3_frontier_routing.py`: retained for historical frontier configs; no formal
  config currently enables it.

These are runtime patches, not calibration or smoke tests.
