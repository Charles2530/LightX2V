"""Paired third-forward controls from identical step2 packed state; no test prompt selection."""

import argparse
import json
import time
import types

from common import SPLITS, WORK, request, write
from guide import install
from scheduler import ContextScheduler

from runtime import LightX2VPipeline, device_model, torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ids", nargs="+", default=["I02_FACE", "F01_CLAP"])
    p.add_argument("--sources", nargs="+", default=["native", "first", "oracle"])
    p.add_argument("--selected", action="store_true")
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    a = p.parse_args()
    torch.set_num_threads(8)
    torch.set_grad_enabled(False)
    install()
    params = json.loads((WORK / "pilot_parameters.json").read_text())
    models = {k: device_model(torch.load(WORK / f"models_k{k}.pt", weights_only=False)) for k in [1, 2, 3]}
    verifiers = device_model(torch.load(WORK / "verifiers.pt", weights_only=False))
    config = json.loads((WORK / "config.json").read_text())
    config["token_saturation"] = True
    groups = {"early": [0, 1], "middle": [24, 25], "late": [48, 49]}
    if a.selected:
        params = json.loads((WORK / "screened_parameters.json").read_text())
        groups = {params["guide_group"]: params["guide_layers"]}
    with LightX2VPipeline(config) as pipe:
        runner = pipe.runner
        original = runner.model.infer
        for scene, seed in [(scene, seed) for scene in a.ids for seed in a.seeds]:
            assert scene not in SPLITS["test"]
            t = torch.load(WORK / "trajectories" / scene / f"seed_{seed}/trajectory.pt", weights_only=True, map_location="cpu")
            for source in a.sources:
                out = WORK / "pilot" / scene / (f"{source}_seed{seed}" if a.selected else source)
                out.mkdir(parents=True, exist_ok=True)
                if (out / "paired.pt").exists():
                    continue
                scheduler = ContextScheduler(pipe.config, "pilot", params, models, verifiers, source, t["drafts"][3] if source.startswith("oracle") else None)
                scheduler.guide_beta = 0.0  # Capture an unmodified B0 before paired interventions.
                prepare = scheduler.prepare
                prefix = t["condition"].to("cuda")

                def aligned(self, *args, prepare=prepare, prefix=prefix, **kwargs):
                    prepare(*args, **kwargs)
                    self.video_latents[: len(prefix)] = prefix
                    self.condition_rows = prefix.clone()

                scheduler.prepare = types.MethodType(aligned, scheduler)
                runner.scheduler = scheduler
                runner.model.set_scheduler(scheduler)
                output = {}
                controls = []

                def infer(self, inputs):
                    original(inputs)
                    if scheduler.step_index != 2:
                        return
                    nativev = scheduler.video_noise_pred.clone()
                    nativea = scheduler.audio_noise_pred.clone()
                    rows = slice(scheduler.active_start, scheduler.active_start + len(scheduler.active_ids))
                    sigma = scheduler.video_sigmas[2]
                    base = (scheduler.video_latents[rows].float() + sigma * nativev[rows].float()).clone()
                    output.update(
                        active_ids=scheduler.active_ids.cpu(),
                        context_ids=scheduler.context_ids.cpu(),
                        frozen=scheduler.frozen.cpu(),
                        base=base.cpu(),
                        target=t["drafts"][3][scheduler.active_ids.cpu()],
                        before=t["drafts"][1][scheduler.active_ids.cpu()],
                        confidence=scheduler.confidence.cpu(),
                        committed_rows=scheduler.target_rows.cpu(),
                        grid=scheduler.grid_shape,
                        seed=seed,
                        scene=scene,
                        source=source,
                    )
                    for group, layers in groups.items():
                        if len(scheduler.context_ids) == 0 and group != "middle":
                            continue
                        for beta in [0.0] if len(scheduler.context_ids) == 0 else ([0.0, params["guide_beta"]] if a.selected else [0.0, 0.25, 0.75]):
                            for mode in ["B1", "B2", "B3", "B4"] if beta else ["B0"]:
                                scheduler.setup_guidance(mode, beta, layers)
                                torch.cuda.synchronize()
                                s = time.perf_counter()
                                original(inputs)
                                torch.cuda.synchronize()
                                elapsed = time.perf_counter() - s
                                draft = scheduler.video_latents[rows].float() + sigma * scheduler.video_noise_pred[rows].float()
                                if beta == 0:
                                    assert torch.equal(draft, base), "beta0 full forward not equal"
                                name = f"{group}_beta{beta}_{mode}"
                                output[name] = draft.cpu()
                                controls.append(
                                    {
                                        "name": name,
                                        "group": group,
                                        "layers": layers,
                                        "beta": beta,
                                        "mode": mode,
                                        "seconds_with_compile": elapsed,
                                        "speed_result": False,
                                        "source_count": len(scheduler.context_ids),
                                    }
                                )
                                print("PILOT_FORWARD", scene, source, name, elapsed, flush=True)
                    scheduler.video_noise_pred = nativev
                    scheduler.audio_noise_pred = nativea
                    scheduler.guide_enabled = False
                    scheduler.guide_beta = 0

                runner.model.infer = types.MethodType(infer, runner.model)
                pipe.generate(**request(scene, seed), save_result_path=str(out / "baseline_path.mp4"))
                runner.model.infer = original
                torch.save(output, out / "paired.pt")
                write(out / "controls.json", controls)
                write(out / "curve.json", scheduler.curve)
                print("PILOT_DONE", scene, source, len(controls), flush=True)


if __name__ == "__main__":
    main()
