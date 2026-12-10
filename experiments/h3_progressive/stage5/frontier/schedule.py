"""Exact subsets of the released four-step AV grid; task-local schedulers."""

import hashlib
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from lightx2v.models.schedulers.minimax_h3.scheduler import MiniMaxH3Scheduler, _make_schedule
from lightx2v.models.schedulers.minimax_h3.staged_resolution import MiniMaxH3StagedResolutionScheduler

ROOT = Path(__file__).resolve().parents[4]


def apply_grid(scheduler, config):
    indices = config.get("cr_stage5_indices")
    if indices is None:
        return
    if len(indices) != config["infer_steps"] + 1 or indices[0] != 0 or indices[-1] != 4 or sorted(set(indices)) != indices:
        raise ValueError("Expected strictly increasing four-step subset indices including 0 and 4")
    for modality, shift in [("video", scheduler.video_shift), ("audio", scheduler.audio_shift)]:
        full, _ = _make_schedule(4, shift, "cpu")
        sigma = full[indices].to(getattr(scheduler, modality + "_sigmas").device)
        setattr(scheduler, modality + "_sigmas", sigma)
        setattr(scheduler, modality + "_timesteps", 1 - sigma[:-1])
        if hasattr(scheduler, "original_" + modality + "_sigmas"):
            setattr(scheduler, "original_" + modality + "_sigmas", sigma.clone())
            setattr(scheduler, "original_" + modality + "_timesteps", (1 - sigma[:-1]).clone())


class ExactScheduler(MiniMaxH3Scheduler):
    def __init__(self, config):
        super().__init__(config)
        apply_grid(self, config)


class ExactProgressiveScheduler(MiniMaxH3StagedResolutionScheduler):
    def __init__(self, config):
        super().__init__(config)
        apply_grid(self, config)


def exact_cache(config, scheduler):
    from lightx2v.models.networks.minimax_h3.adaln_cache import _timesteps_from_bits, checkpoint_files, resolve_adaln_cache

    sys.path.insert(0, str(ROOT / "tools/cache_minimax_h3_adaln"))
    from builder import _CheckpointTensors, build_cache_tables

    _, spec = resolve_adaln_cache(config)
    entries = []
    v = scheduler.video_sigmas.cpu()
    a = scheduler.audio_sigmas.cpu()
    for task in ["t2av", "conditioned"]:
        for step in range(scheduler.infer_steps):
            values = [float(1 - v[step]), float(1 - a[step])]
            if task == "conditioned":
                values.append(max(float(1 - v[step]), 0.999))
            times = torch.unique(torch.tensor(values, dtype=torch.float32), sorted=True)
            entries.append({"name": f"{task}_step_{step:03d}", "timestep_bits": times.view(torch.int32).tolist()})
    spec = {**spec, "entries": entries}
    fingerprint = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]
    folder = ROOT / "experiments/h3_progressive/stage5/frontier/adaln" / fingerprint
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "tables.safetensors"
    if not path.exists():
        tables = build_cache_tables(spec, _CheckpointTensors(checkpoint_files(config["dit_original_ckpt"]), "native_h3"))
        save_file(tables, path)
        (folder / "spec.json").write_text(json.dumps(spec, indent=2) + "\n")
    data = load_file(path, device="cpu")
    expected = {"norm_out." + e["name"] for e in entries} | {f"block_{i:03d}." + e["name"] for i in range(spec["num_layers"]) for e in entries}
    assert set(data) == expected
    cache, norm = {}, {}
    for entry in entries:
        key = tuple(_timesteps_from_bits(entry["timestep_bits"]).tolist())
        cache[key] = [data[f"block_{i:03d}.{entry['name']}"].to("cuda") for i in range(spec["num_layers"])]
        norm[key] = data["norm_out." + entry["name"]].to("cuda")
    return cache, norm
