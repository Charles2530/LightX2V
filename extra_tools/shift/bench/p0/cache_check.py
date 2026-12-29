"""Compare two fixed-AdaLN runs with their already recorded online-AdaLN endpoints."""

import hashlib
import json
import os
import sys
from pathlib import Path

import torch

from lightx2v.models.runners.config import build_startup_config
from lightx2v.models.runners.runner_factory import build_runner
from lightx2v.models.schedulers.minimax_h3 import MiniMaxH3Scheduler

root = Path(os.environ["R"])
n = 8 if int(sys.argv[1][-1]) == 0 else 14
config = json.loads((Path(os.environ["PRE"]) / "online.json").read_text())
config.update(infer_steps=n, use_adaln_cache=True, dynashift={"enabled": False}, cpu_offload=False, adaln_cache_dir=str(root / "adaln"))
path = root / f"cache{n}.json"
path.write_text(json.dumps(config, indent=2))
cfg = build_startup_config(dict(model_cls="minimax_h3", task="t2av", model_variant="fl2av", model_path=os.environ["MODEL"], config_json=str(path)))
sys.path.insert(0, str(Path.cwd() / "tools/cache_minimax_h3_adaln"))
from builder import build_persistent_adaln_cache  # noqa: E402

build_persistent_adaln_cache(cfg)
runner = build_runner(cfg)
refs = [r for i in (0, 1) for r in json.loads((Path(os.environ["E"]) / f"budget/manifest{i}.json").read_text()) if r["nfe"] == 200 and r["seed"] in (722001, 722010)]
assert len(refs) == 2
records = []
try:
    runner.model.to_cuda()
    infer = runner.model.infer
    for ref in refs:
        cond = torch.load(Path(os.environ["E"]) / f"features/{ref['name']}.pt", weights_only=True, map_location="cuda")
        runner.run_text_encoder = lambda *a, **kw: cond.copy()
        s = MiniMaxH3Scheduler(cfg)
        runner.scheduler = s
        runner.model.set_scheduler(s)
        history = {}
        count = [0]

        def model(*a, **kw):
            count[0] += 1
            return infer(*a, **kw)

        def post():
            k = s.step_index
            for ch, b in (("video", 12.0), ("audio", 3.0)):
                start = getattr(s.layout, "num_condition_" + ch + "_rows")
                x = getattr(s, ch + "_latents")[start:]
                v = getattr(s, ch + "_noise_pred")[start:].float()
                sig = getattr(s, ch + "_sigmas")
                if k == 0:
                    out = x + (sig[k] - sig[k + 1]) * v
                else:
                    # Match the exact original coordinate expression and arithmetic used for
                    # the already recorded SI prefix and Pure terminal branch.
                    gauge = max(1.0, b / (n - 1)) if k == n - 1 else b

                    def inv(q):
                        return q / (gauge - (gauge - 1) * q)

                    def D(q):
                        return gauge / (gauge - (gauge - 1) * q)

                    w = (inv(sig[k]) - inv(sig[k + 1])) / (2 * (inv(sig[k - 1]) - inv(sig[k])))
                    xp, vp = history[ch]
                    out = x + (sig[k] - sig[k + 1]) * (v + w * D(sig[k]) * ((v / D(sig[k]) - (1 - 1 / gauge) * x) - (vp / D(sig[k - 1]) - (1 - 1 / gauge) * xp)))
                history[ch] = (x.clone(), v.clone())
                x.copy_(out)

        def generate():
            runner.init_run()
            noise = hashlib.sha256(b"".join(x.cpu().contiguous().numpy().tobytes() for x in (s.video_latents, s.audio_latents))).hexdigest()
            assert noise == ref["noise"]
            out = runner.run_segment(0)
            assert count[0] == n
            key = f"{ref['name']}_{ref['seed']}_n{n}_Last"
            target = torch.load(Path(os.environ["PURE"]) / f"latent/{key}.pt", map_location="cpu", weights_only=True)
            record = dict(
                key=key,
                nfe=count[0],
                noise=noise,
                equal=[torch.equal(x.cpu(), t) for x, t in zip(out, target)],
                max_abs=[float((x.cpu() - t).abs().max()) for x, t in zip(out, target)],
                mse=[float((x.cpu().double() - t.double()).square().mean()) for x, t in zip(out, target)],
            )
            records.append(record)
            torch.save(tuple(x.cpu() for x in out), root / f"latent/{key}_cache.pt")
            print("CACHE", json.dumps(record), flush=True)
            return dict(video=None, audio=None)

        runner.model.infer = model
        s.step_post = post
        runner._run_generation = generate
        runner.dynashift_scale = None
        info = runner.prepare_request(dict(task="t2av", prompt=ref["prompt"], seed=ref["seed"], save_result_path=None, size=[320, 576], num_frames=56))
        runner.run_request(info)
finally:
    runner.close()
(root / f"cache{n}-results.json").write_text(json.dumps(records, indent=2))
