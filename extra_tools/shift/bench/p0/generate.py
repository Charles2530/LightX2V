"""One native runner per device, one fresh scheduler and history per request."""

import hashlib
import json
import os
import sys
from pathlib import Path

import torch
from cab import official
from solver import coefficients, step

from lightx2v.models.runners.config import build_startup_config
from lightx2v.models.runners.runner_factory import build_runner
from lightx2v.models.schedulers.minimax_h3 import MiniMaxH3Scheduler

ROOT = Path(os.environ["R"])
MODEL = os.environ["MODEL"]
OLD = Path(os.environ["PRE"])
extension = Path(os.environ["E"])


@torch.inference_mode()
def request(r, ref, folder, n, m, infer, log):
    seed, name = ref["seed"], ref["name"]
    key = f"{name}_{seed}_n{n}_{m}"
    cond = torch.load(folder / f"features/{name}.pt", map_location="cuda", weights_only=True)
    r.run_text_encoder = lambda *args, **kw: cond.copy()
    r.dynashift_scale = None
    cfg = dict(r.config, infer_steps=n)
    assert not cfg["use_adaln_cache"] and not cfg["enable_cfg"] and cfg["attn_type"] == "torch_sdpa"
    assert not cfg.get("distilled_sigma_values")
    s = MiniMaxH3Scheduler(cfg)
    assert (s.video_shift, s.audio_shift) == (12.0, 3.0) and s.scheduler_type == "reference_blend"
    r.scheduler = s
    r.model.set_scheduler(s)
    rec = dict(key=key, seed=seed, prompt=ref["prompt"], name=name, method=m, steps=n, nfe=0, sigma=[s.video_sigmas.tolist(), s.audio_sigmas.tolist()])
    history = {}
    parameters = {}
    for ch, b in (("video", 12.0), ("audio", 3.0)):
        nodes = getattr(s, ch + "_sigmas").tolist()
        parameters[ch] = (nodes, coefficients(nodes, b, m))
    cab = {ch: official(getattr(s, ch + "_sigmas").tolist(), "cuda") for ch in ("video", "audio")} if m == "CAB" else {}
    forks = {}
    outputs = []

    def count(*args, **kwargs):
        assert rec["nfe"] == s.step_index
        rec["nfe"] += 1
        return infer(*args, **kwargs)

    native = s.step_post

    def post():
        assert rec["nfe"] == s.step_index + 1
        if m == "A":
            native()
        elif m == "CAB":
            for ch, solver in cab.items():
                start = getattr(s.layout, "num_condition_" + ch + "_rows")
                x = getattr(s, ch + "_latents")[start:]
                v = getattr(s, ch + "_noise_pred")[start:].float()
                x.copy_(solver.step(-v, solver.timesteps[s.step_index], x, return_dict=False)[0])
        else:
            step(s, m, history, parameters, forks)

    def generate():
        r.init_run()
        rec["noise"] = hashlib.sha256(b"".join(x.cpu().contiguous().numpy().tobytes() for x in (s.video_latents, s.audio_latents))).hexdigest()
        assert rec["noise"] == ref["noise"]
        result = r.run_segment(0)
        assert rec["nfe"] == n and all(torch.isfinite(x).all() for x in result)
        truth = torch.load(folder / f"latent/{ref['key']}.pt", map_location="cpu", weights_only=True)
        pairs = {m: result}
        if m == "Last":
            pairs["PhysLast"] = [forks[ch] for ch in ("video", "audio")]
        for tag, pair in pairs.items():
            dest = f"{name}_{seed}_n{n}_{tag}"
            assert len(pair) == 2 and all(torch.isfinite(x).all() for x in pair)
            row = dict(rec, key=dest, method=tag, trajectory=key, branch_nfe=0)
            row["mse"] = [float((x.cpu().double() - y.double()).square().mean()) for x, y in zip(pair, truth)]
            target = ROOT / f"latent/{dest}.pt"
            torch.save(tuple(x.cpu() for x in pair), target.with_suffix(".tmp"))
            target.with_suffix(".tmp").rename(target)
            outputs.append(row)
        return dict(video=None, audio=None)

    r.model.infer = count
    s.step_post = post
    r._run_generation = generate
    info = r.prepare_request(dict(task="t2av", prompt=ref["prompt"], seed=seed, save_result_path=str(ROOT / f"budget/{key}.mp4"), size=[320, 576], num_frames=56))
    r.run_request(info)
    with log.open("a") as f:
        for row in outputs:
            print(json.dumps(row, allow_nan=False), file=f)
    print("DONE", key, rec["nfe"], [row["mse"] for row in outputs], flush=True)


def main(rank):
    cfg = build_startup_config(dict(model_cls="minimax_h3", task="t2av", model_variant="fl2av", model_path=MODEL, config_json=str(OLD / "online.json")))
    log = ROOT / f"run{rank}.jsonl"
    done = {json.loads(line)["trajectory"] for line in log.read_text().splitlines()} if log.exists() else set()
    cfg.update(use_adaln_cache=False, allow_online_adaln_offload=True, dynashift={"enabled": False})
    r = build_runner(cfg)
    try:
        r.model.to_cuda()
        with r.config.temporarily_unlocked():
            r.config["cpu_offload"] = False
        infer = r.model.infer
        refs = sorted([row for i in (0, 1) for row in json.loads((extension / f"budget/manifest{i}.json").read_text()) if row["nfe"] == 200], key=lambda x: x["seed"])
        assert [r["seed"] for r in refs] == list(range(722001, 722017))
        stage = int(os.getenv("PHASE", "1"))
        budgets = (8, 14) if stage == 1 else (4, 6, 10, 12)
        methods = ("W", "CAB") if stage == 1 else ("A", "A2", "Last", "W", "CAB")
        for ref in refs[rank::2]:
            for n in budgets:
                for m in methods:
                    if f"{ref['name']}_{ref['seed']}_n{n}_{m}" not in done:
                        request(r, ref, extension, n, m, infer, log)
                    if os.getenv("PILOT") and len(log.read_text().splitlines()) >= 2:
                        return
    finally:
        r.close()


if __name__ == "__main__":
    main(int(sys.argv[1][-1]))
