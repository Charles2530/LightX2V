"""Build exact AdaLN entries for stage-3 AV schedule ablations.

Uses the existing official offline builder and original checkpoint identities.
These are additional modulation tables, not interpolation of original entries.
"""

import hashlib
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / "experiments/h3_progressive"


def ensure(config, definition):
    sys.path.insert(0, str(ROOT / "tools/cache_minimax_h3_adaln"))
    from builder import _CheckpointTensors, build_cache_tables

    from lightx2v.models.networks.minimax_h3.adaln_cache import _timesteps_from_bits, checkpoint_files, resolve_adaln_cache
    from lightx2v.models.schedulers.minimax_h3.scheduler import _make_schedule

    _, spec = resolve_adaln_cache(config)
    v, _ = _make_schedule(4, float(config["video_flow_shift"]), "cpu")
    a, _ = _make_schedule(4, float(config["audio_flow_shift"]), "cpu")
    switch = int(definition.get("changing_resolution_steps", [2])[0])
    if definition.get("cr_suffix_only"):
        v[2:] = v.new_tensor([0.9463684558868408, 0.7360643744468689, 0])
    elif definition.get("cr_lift_sigma") is not None:
        original = v.clone()
        # Mirror the online Python-float / FP32-scalar ordering exactly.
        ratio = float(definition["cr_lift_sigma"]) / original[switch]
        v[switch:] = original[switch:] * ratio
        v[switch] = float(definition["cr_lift_sigma"])
    if definition.get("cr_audio_mode") == "freeze":
        tail, _ = _make_schedule(4 - switch, float(config["audio_flow_shift"]), "cpu")
        a[:switch] = 1
        a[switch:] = tail
    entries = []
    for task in ["t2av", "conditioned"]:
        for step in range(4):
            values = [float(1 - v[step]), float(1 - a[step])]
            if task == "conditioned":
                values.append(max(float(1 - v[step]), 0.999))
            times = torch.unique(torch.tensor(values, dtype=torch.float32), sorted=True)
            entries.append({"name": f"{task}_step_{step:03d}", "timestep_bits": times.view(torch.int32).tolist()})
    spec = {**spec, "entries": entries}
    key = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]
    folder = WORK / "stage4/adaln_extra" / key
    folder.mkdir(parents=True, exist_ok=True)
    tensor_file = folder / "tables.safetensors"
    if not tensor_file.exists():
        tensors = _CheckpointTensors(checkpoint_files(config["dit_original_ckpt"]), "native_h3")
        tables = build_cache_tables(spec, tensors)
        save_file(tables, tensor_file)
        (folder / "spec.json").write_text(json.dumps(spec, indent=2) + "\n")
    data = load_file(tensor_file, device="cpu")
    expected = {"norm_out." + entry["name"] for entry in entries} | {f"block_{i:03d}." + entry["name"] for i in range(spec["num_layers"]) for entry in entries}
    if set(data) != expected:
        raise ValueError("Extended AdaLN table keys do not match the exact requested schedule")
    cache = {}
    norm = {}
    for entry in entries:
        key = tuple(_timesteps_from_bits(entry["timestep_bits"]).tolist())
        cache[key] = [data[f"block_{i:03d}.{entry['name']}"].to("cuda") for i in range(spec["num_layers"])]
        norm[key] = data["norm_out." + entry["name"]].to("cuda")
    return cache, norm
