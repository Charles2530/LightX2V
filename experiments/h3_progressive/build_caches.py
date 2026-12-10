"""Rebuild caches using the current official builder, without touching old caches."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/h3_5090"))
from run_formal import configure_environment

configure_environment()
sys.path.insert(0, str(ROOT / "tools/cache_minimax_h3_adaln"))
from builder import build_persistent_adaln_cache

from lightx2v.utils.set_config import build_startup_config

config = json.loads((ROOT / "configs/minimax_h3/5090/sparse90_patch_lightvae.json").read_text())
config["request_defaults"] = {k: config.pop(k) for k in ("num_frames", "size")}
config["adaln_cache_dir"] = str(ROOT / "experiments/h3_progressive/adaln_cache")
for steps in (4, 3):
    config["infer_steps"] = steps
    resolved = build_startup_config(config, configure_runtime=False)
    result = build_persistent_adaln_cache(resolved)
    print("BUILT", result, flush=True)
