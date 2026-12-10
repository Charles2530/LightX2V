"""External observational hooks and stochastic continuations; native source is read only."""

import argparse
import json
import os
import sys
import time
import types
from pathlib import Path

ROOT = Path("/mnt/afs_1/charles/codes/5090/LightX2V-main")
WORK = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
for key, leaf in [("TORCHINDUCTOR_CACHE_DIR", "inductor"), ("TRITON_CACHE_DIR", "triton"), ("CUDA_CACHE_PATH", "cuda")]:
    os.environ.setdefault(key, str(WORK / "cache" / leaf))
sys.path[:0] = [str(ROOT), str(ROOT / "tools/h3_5090")]
from run_formal import configure_environment

configure_environment()
import numpy as np
import torch

from lightx2v import LightX2VPipeline
from lightx2v.models.video_encoders.hf.ltx2.audio_vae.ops import Audio
from lightx2v.utils.ltx2_media_io import encode_video


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def save_video(path, video, audio, rate):
    frames = (video[0].permute(0, 2, 3, 1).float() * 255).round().to(torch.uint8).contiguous()
    encode_video(
        video=frames, fps=24, audio=Audio(waveform=audio[0].float(), sampling_rate=rate), output_path=str(path), video_chunks_number=1, video_codec_options={"preset": "ultrafast", "crf": "23"}
    )
    np.save(path.with_suffix(".middle.npy"), frames[len(frames) // 2].numpy())
    return frames


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ids", nargs="+", required=True)
    p.add_argument("--n", type=int, default=1)
    p.add_argument("--mode", choices=["full", "once"], default="full")
    a = p.parse_args()
    torch.set_grad_enabled(False)
    config = json.loads(Path("/mnt/afs_1/charles/experiments/minimax_h3/token_saturation_20261126/config.json").read_text())
    config.update(token_saturation=False, token_saturation_oracle_dir=None, changing_resolution=False)
    write(WORK / "config.json", config)
    items = {v["id"]: v for v in json.loads((ROOT / "experiments/h3_progressive/eval_set.json").read_text())["prompts"]}
    with LightX2VPipeline(config) as pipe:
        runner = pipe.runner
        s = runner.scheduler
        native_segment = runner.run_segment
        native_post = s.step_post
        for id_ in a.ids:
            folder = WORK / id_
            folder.mkdir(exist_ok=True)
            item = items[id_]
            req = dict(task=item["task"], prompt=item["prompt"], size=item["size"], num_frames=item["num_frames"], seed=0, return_result_tensor=True)
            req.update({k: str(ROOT / v["path"]) for k, v in item["inputs"].items()})
            print("CONTROL", id_, flush=True)
            control = pipe.generate(**req)
            control_frames = save_video(folder / "dense_control.mp4", control["video"], control["audio"], control["sampling_rate"])
            control_audio = control["audio"].clone()
            del control
            snapshots = []
            terminals = []

            def post(self):
                cv, ca = self.num_condition_video_rows, self.num_condition_audio_rows
                sv, sa = self.video_sigmas[self.step_index], self.audio_sigmas[self.step_index]
                v = self.video_latents.clone()
                aa = self.audio_latents.clone()
                v[cv:] = v[cv:].float() + sv.float() * self.video_noise_pred[cv:].float()
                aa[ca:] = aa[ca:].float() + sa.float() * self.audio_noise_pred[ca:].float()
                snapshots.append(
                    dict(
                        step=self.step_index + 1,
                        sigma_video=float(sv),
                        sigma_audio=float(sa),
                        xt_video=self.video_latents.cpu().clone(),
                        xt_audio=self.audio_latents.cpu().clone(),
                        video=v.cpu(),
                        audio=aa.cpu(),
                    )
                )
                native_post()

            def segment(self, segment_idx=0):
                s.step_post = types.MethodType(post, s)
                dense_v, dense_a = native_segment(segment_idx)
                s.step_post = native_post
                dense_v, dense_a = dense_v.clone(), dense_a.clone()
                geom = {
                    k: int(getattr(s, k))
                    for k in ["num_frames", "height", "width", "num_latent_frames", "latent_height", "latent_width", "num_audio_latents", "num_condition_video_rows", "num_condition_audio_rows"]
                }
                torch.save(dict(geometry=geom, snapshots=snapshots, request=req), folder / "dense_drafts.pt")
                write(folder / "geometry.json", geom)
                cv, ca = s.num_condition_video_rows, s.num_condition_audio_rows
                for k in [1, 2, 3]:
                    for b in range(a.n):
                        dest = folder / f"{a.mode}_k{k}_b{b}.pt"
                        if dest.exists():
                            terminals.append(dest)
                            continue
                        gen = torch.Generator(device="cuda").manual_seed(100000 + k * 1000 + b)
                        clean_v = snapshots[k - 1]["video"].to("cuda")
                        clean_a = snapshots[k - 1]["audio"].to("cuda")
                        started = time.perf_counter()
                        for j in range(k, 4):
                            if j == k or a.mode == "full":
                                s.video_latents = clean_v.clone()
                                s.audio_latents = clean_a.clone()
                                sv, sa = s.video_sigmas[j], s.audio_sigmas[j]
                                nv = torch.randn(clean_v[cv:].shape, generator=gen, device="cuda", dtype=torch.float32)
                                na = torch.randn(clean_a[ca:].shape, generator=gen, device="cuda", dtype=torch.float32)
                                s.video_latents[cv:] = (1 - sv) * clean_v[cv:] + sv * nv
                                s.audio_latents[ca:] = (1 - sa) * clean_a[ca:] + sa * na
                            s.step_pre(j)
                            self.model.infer(self.inputs)
                            clean_v = s.video_latents.clone()
                            clean_a = s.audio_latents.clone()
                            clean_v[cv:] += s.video_sigmas[j] * s.video_noise_pred[cv:].float()
                            clean_a[ca:] += s.audio_sigmas[j] * s.audio_noise_pred[ca:].float()
                            native_post()
                        torch.cuda.synchronize()
                        torch.save(
                            dict(video=s.video_latents.cpu(), audio=s.audio_latents.cpu(), k=k, branch=b, noise_seed=100000 + k * 1000 + b, mode=a.mode, seconds=time.perf_counter() - started), dest
                        )
                        terminals.append(dest)
                        print("BRANCH_DONE", id_, a.mode, k, b, flush=True)
                s.video_latents = dense_v
                s.audio_latents = dense_a
                s.step_index = 3
                return dense_v, dense_a

            runner.run_segment = types.MethodType(segment, runner)
            result = pipe.generate(**req)
            runner.run_segment = native_segment
            frames = save_video(folder / "dense_hook.mp4", result["video"], result["audio"], result["sampling_rate"])
            eq = torch.equal(frames, control_frames)
            aeq = torch.equal(result["audio"], control_audio)
            write(folder / "validation.json", dict(video_equal=eq, audio_equal=aeq, video_sigmas=s.video_sigmas.cpu().tolist(), audio_sigmas=s.audio_sigmas.cpu().tolist()))
            assert eq and aeq, "observation/continuations altered native output"
            del result, frames, control_frames, control_audio
            geom = json.loads((folder / "geometry.json").read_text())
            for key, value in geom.items():
                setattr(s, key, value)
            for path in terminals:
                if not path.stem.endswith("_b0"):
                    continue
                d = torch.load(path, map_location="cpu", weights_only=True)
                v, aa = runner.run_vae_decoder(d["video"].to("cuda"), d["audio"].to("cuda"))
                save_video(path.with_suffix(".mp4"), v.permute(0, 2, 1, 3, 4).contiguous().cpu(), aa.cpu(), runner.audio_vae.sampling_rate)
                del v, aa, d
            for k in [2, 3, 4]:
                snap = snapshots[k - 1]
                v, aa = runner.run_vae_decoder(snap["video"].to("cuda"), snap["audio"].to("cuda"))
                save_video(folder / f"step_{k}.mp4", v.permute(0, 2, 1, 3, 4).contiguous().cpu(), aa.cpu(), runner.audio_vae.sampling_rate)
                del v, aa
            print("SCENE_COMPLETE", id_, flush=True)


if __name__ == "__main__":
    main()
