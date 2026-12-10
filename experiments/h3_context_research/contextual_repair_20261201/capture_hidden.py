"""Observation-only hidden features on saved dense states; no new branches or altered output."""

import argparse
import json
import os
import sys
import types

from common import ROOT, SCENES, SOURCE, WORK, write

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
for key, leaf in [
    ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
    ("TRITON_CACHE_DIR", "triton"),
    ("CUDA_CACHE_PATH", "cuda"),
]:
    os.environ.setdefault(key, str(WORK / "cache" / leaf))
sys.path[:0] = [str(ROOT), str(ROOT / "tools/h3_5090")]
from run_formal import configure_environment

configure_environment()
import numpy as np
import torch

from lightx2v import LightX2VPipeline


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ids", nargs="+", default=SCENES)
    a = p.parse_args()
    assert json.loads((WORK / "oracle_gate.json").read_text())["enter_hidden_capture"]
    torch.set_grad_enabled(False)
    torch.set_num_threads(8)
    config = json.loads((WORK / "config.json").read_text())
    with LightX2VPipeline(config) as pipe:
        runner = pipe.runner
        s = runner.scheduler
        post = runner.model.post_infer
        native_segment = runner.run_segment
        native_infer = post.infer
        projection = None
        for scene in a.ids:
            folder = WORK / "features" / scene
            folder.mkdir(parents=True, exist_ok=True)
            if (folder / "verified.json").exists():
                continue
            dense = torch.load(
                SOURCE / scene / "dense_drafts.pt",
                map_location="cpu",
                weights_only=True,
            )
            snapshots = dense["snapshots"]
            request = dense["request"]
            records = []

            def infer(self, weights, hidden_states, pre, folder=folder):
                nonlocal projection
                if projection is None:
                    generator = torch.Generator(device="cuda").manual_seed(72021)
                    projection = (
                        torch.randint(
                            0,
                            2,
                            (hidden_states.shape[1], 64),
                            generator=generator,
                            device="cuda",
                            dtype=torch.int32,
                        )
                        .float()
                        .mul_(2)
                        .sub_(1)
                        .div_(8)
                    )
                    torch.save(projection.cpu(), WORK / "features/hidden_projection.pt")
                # Project in chunks; FP32 before LayerNorm head. Capture before output norm.
                target_ids = pre.video_indices[s.num_condition_video_rows :]
                compact = torch.cat([hidden_states.index_select(0, ids).float() @ projection for ids in target_ids.split(4096)])
                np.save(folder / f"k{s.step_index + 1}_hidden64.npy", compact.cpu().numpy())
                return native_infer(weights, hidden_states, pre)

            def segment(self, segment_idx=0, snapshots=snapshots, records=records, scene=scene):
                post.infer = types.MethodType(infer, post)
                for k in [1, 2, 3]:
                    snap = snapshots[k - 1]
                    s.video_latents = snap["xt_video"].to("cuda").clone()
                    s.audio_latents = snap["xt_audio"].to("cuda").clone()
                    s.step_pre(k - 1)
                    self.model.infer(self.inputs)
                    cv = s.num_condition_video_rows
                    observed = s.video_latents[cv:] + s.video_sigmas[k - 1] * s.video_noise_pred[cv:].float()
                    expected = snap["video"][cv:].to("cuda")
                    relative = float((observed - expected).norm() / expected.norm())
                    records.append(
                        {
                            "k": k,
                            "max_abs": float(abs(observed - expected).max()),
                            "relative_l2": relative,
                            "equal": torch.equal(observed, expected),
                        }
                    )
                    assert relative < 1e-5, records[-1]
                    print("HIDDEN_CAPTURED", scene, k, records[-1], flush=True)
                post.infer = native_infer
                s.video_latents = snapshots[-1]["video"].to("cuda")
                s.audio_latents = snapshots[-1]["audio"].to("cuda")
                s.step_index = 3
                return s.video_latents, s.audio_latents

            runner.run_segment = types.MethodType(segment, runner)
            result = pipe.generate(**request)
            del result
            runner.run_segment = native_segment
            write(
                folder / "verified.json",
                {
                    "scene": scene,
                    "records": records,
                    "representation": "last transformer hidden before final output norm;fixed64d Rademacher projection; same matrix for all videos",
                    "new_DiT_forwards": 3,
                    "branches_generated": 0,
                    "purpose": "decision-visible residual-head features only; all targets remain original saved branches",
                },
            )
    print("HIDDEN_CAPTURE_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
