"""Create independent video/audio ablation configs after the screen shortlist."""

import json
from pathlib import Path

S = Path(__file__).parent
selection = json.loads((S / "selection.json").read_text())
definitions = json.loads((S / "variants.json").read_text())
best = selection["selected_for_full"][0]
base = definitions[best]
# Pick one consistent starter from the better-supported slow tier, not a
# faster candidate whose quality has already failed several screen metrics.
out = {best: base}
for tag, changes in {
    "REPLAY": {"cr_audio_mode": "replay"},
    "BUMP005": {"cr_sigma_bump": 0.05, "cr_extended_adaln_cache": True},
    "BUMP010": {"cr_sigma_bump": 0.10, "cr_extended_adaln_cache": True},
    "BLUR": {"cr_upsample_blur": True},
    "FULLCOND": {"cr_keep_full_condition": True},
    "AUDIO_RENOISE": {"cr_audio_mode": "renoise"},
    "AUDIO_FREEZE": {"cr_audio_mode": "freeze", "cr_extended_adaln_cache": True},
}.items():
    out[best + "_" + tag] = {**base, **changes}
(S / "ablations.json").write_text(json.dumps(out, indent=2) + "\n")
(S / "ablation_base.json").write_text(json.dumps({"variant": best, "not_quality_approved": True, "selection_source": "selection.json"}, indent=2) + "\n")
print("Ablation base", best)
