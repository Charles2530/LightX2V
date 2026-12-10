"""Paired future noise for context ablations, entirely outside the model repository."""

import argparse
import types

from analyze_uncertainty import regions
from run_branches import ROOT, WORK, LightX2VPipeline, json, np, save_video, torch, write

from lightx2v.models.networks.minimax_h3.packing import build_packed_sequence
from lightx2v.models.schedulers.minimax_h3.scheduler import _layout_to_device


def probes_for(id_, shape):
    reg = regions(id_, shape)
    t, h, w = shape
    rng = np.random.default_rng(90210)
    groups = {"T04_TEXT": {"background": 8, "text": 8}, "I02_FACE": {"background": 4, "face": 6, "mouth": 6}, "F01_CLAP": {"background": 8, "hands": 8}}[id_]
    probes = []
    for name, count in groups.items():
        candidates = np.argwhere(reg == name)
        candidates = candidates[(candidates[:, 0] >= 2) & (candidates[:, 0] < t - 2) & (candidates[:, 1] >= 1) & (candidates[:, 1] < h - 1) & (candidates[:, 2] >= 1) & (candidates[:, 2] < w - 1)]
        rng.shuffle(candidates)
        for pt in candidates:
            if any(abs(int(pt[0]) - q["t"]) <= 2 and abs(int(pt[1]) - q["y"]) <= 2 and abs(int(pt[2]) - q["x"]) <= 2 for q in probes):
                continue
            tt, yy, xx = map(int, pt)
            probes.append(dict(t=tt, y=yy, x=xx, region=name, index=(tt * h + yy) * w + xx))
            count -= 1
            if count == 0:
                break
        assert count == 0
    return probes


def compose_cache(tinfer, key):
    if key in tinfer._adaln_cache:
        return
    lookup = {}
    for old in tinfer._adaln_cache:
        for n, time in enumerate(old):
            lookup.setdefault(time, (old, n))
    assert all(t in lookup for t in key), key
    tinfer._adaln_cache[key] = [torch.cat([tinfer._adaln_cache[lookup[t][0]][b][lookup[t][1] * 3 : lookup[t][1] * 3 + 3] for t in key]) for b in range(len(next(iter(tinfer._adaln_cache.values()))))]
    tinfer._norm_out_cache[key] = torch.cat([tinfer._norm_out_cache[lookup[t][0]][lookup[t][1] : lookup[t][1] + 1] for t in key])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ids", nargs="+", required=True)
    p.add_argument("--n", type=int, default=8)
    a = p.parse_args()
    torch.set_grad_enabled(False)
    config = json.loads((WORK / "config.json").read_text())
    items = {x["id"]: x for x in json.loads((ROOT / "experiments/h3_progressive/eval_set.json").read_text())["prompts"]}
    with LightX2VPipeline(config) as pipe:
        runner = pipe.runner
        s = runner.scheduler
        original = runner.run_segment
        for id_ in a.ids:
            folder = WORK / id_ / "interventions"
            folder.mkdir(exist_ok=True)
            pack = torch.load(WORK / id_ / "dense_drafts.pt", map_location="cpu", weights_only=True)
            g = pack["geometry"]
            snap = pack["snapshots"][1]
            final = pack["snapshots"][-1]
            shape = (g["num_latent_frames"], g["latent_height"] // 2, g["latent_width"] // 2)
            probes = probes_for(id_, shape)
            write(folder / "probes.json", probes)
            item = items[id_]
            req = dict(task=item["task"], prompt=item["prompt"], size=item["size"], num_frames=item["num_frames"], seed=0, return_result_tensor=True)
            req.update({k: str(ROOT / v["path"]) for k, v in item["inputs"].items()})

            def segment(self, segment_idx=0):
                layout, layout_cpu = s.layout, s.layout_cpu
                original_inputs = self.inputs
                cv, ca = s.num_condition_video_rows, s.num_condition_audio_rows
                assert cv == g["num_condition_video_rows"] and ca == 0
                blank = None
                blank_layout = None
                if cv:
                    blank = self.run_text_encoder(self.input_info, keyframes=[])
                    blank_layout = build_packed_sequence(blank["text_token_tags"].cpu(), g["num_latent_frames"], g["latent_height"], g["latent_width"], g["num_audio_latents"])
                variants = ["normal", "audio", "spatial", "temporal"] + (["reference"] if cv else [])
                for variant in variants:
                    dropped = variant == "reference"
                    vc = 0 if dropped else cv
                    if dropped:
                        s.layout_cpu = blank_layout
                        s.layout = _layout_to_device(blank_layout, "cuda")
                        self.inputs = {"text_encoder_output": blank}
                    else:
                        s.layout, s.layout_cpu = layout, layout_cpu
                        self.inputs = original_inputs
                    s.num_condition_video_rows = vc
                    rows = set()
                    for q in probes:
                        if variant == "spatial":
                            rows.update(((q["t"] * shape[1] + q["y"] + dy) * shape[2] + q["x"] + dx) for dy in [-1, 0, 1] for dx in [-1, 0, 1] if dy or dx)
                        if variant == "temporal":
                            rows.update((((q["t"] + dt) * shape[1] + q["y"]) * shape[2] + q["x"]) for dt in [-1, 1])
                    rows -= set(q["index"] for q in probes)
                    ids = torch.tensor(sorted(rows), device="cuda", dtype=torch.long) + vc
                    write(
                        folder / f"{variant}_metadata.json",
                        dict(
                            variant=variant,
                            step=2,
                            N=a.n,
                            reference_removed_from=["Qwen visual conditioning", "keyframe latent rows"] if dropped else [],
                            num_condition_video_rows=vc,
                            context_noise_seed=73000,
                            probe_mode="16 jointly intervened disjoint rings; all probe centres excluded",
                            intervened_target_rows=len(rows),
                            audio_sigma=1.0 if variant == "audio" else None,
                            paired_future_seed="102000 + branch",
                            noise_mode="context intervention noise fixed across branches; future video/audio noise paired with normal",
                        ),
                    )
                    for b in range(a.n):
                        dest = folder / f"{variant}_b{b}.pt"
                        if dest.exists():
                            continue
                        gen = torch.Generator(device="cuda").manual_seed(102000 + b)
                        s.video_latents = snap["xt_video"][cv if dropped else 0 :].to("cuda").clone()
                        s.audio_latents = snap["xt_audio"].to("cuda").clone()
                        for j in range(1, 4):
                            if j > 1:
                                s.video_latents = clean_v.clone()
                                s.audio_latents = clean_a.clone()
                                sv, sa = s.video_sigmas[j], s.audio_sigmas[j]
                                nv = torch.randn(clean_v[vc:].shape, generator=gen, device="cuda")
                                na = torch.randn(clean_a[ca:].shape, generator=gen, device="cuda")
                                s.video_latents[vc:] = (1 - sv) * clean_v[vc:] + sv * nv
                                s.audio_latents[ca:] = (1 - sa) * clean_a[ca:] + sa * na
                            cg = torch.Generator(device="cuda").manual_seed(73000 + j)
                            if variant == "audio":
                                # Jointly generated audio; there is no external clean driving track.
                                s.audio_latents = torch.randn(s.audio_latents.shape, generator=cg, device="cuda")
                            elif ids.numel():
                                s.video_latents[ids] = s.video_sigmas[j] * torch.randn((len(ids), s.video_latents.shape[1]), generator=cg, device="cuda")
                            s.step_pre(j)
                            if variant == "audio":
                                times = s.unique_timesteps[s.timestep_indices].clone()
                                times[s.layout.audio_indices] = 0.0
                                unique, inverse = torch.unique(times, sorted=True, return_inverse=True)
                                s.unique_timesteps = unique
                                s.unique_timesteps_cpu = unique.cpu()
                                s.timestep_indices = inverse
                                compose_cache(self.model.transformer_infer, tuple(unique.cpu().tolist()))
                            self.model.infer(self.inputs)
                            clean_v = s.video_latents.clone()
                            clean_a = s.audio_latents.clone()
                            clean_v[vc:] += s.video_sigmas[j] * s.video_noise_pred[vc:].float()
                            clean_a[ca:] += (1.0 if variant == "audio" else s.audio_sigmas[j]) * s.audio_noise_pred[ca:].float()
                            s.step_post()
                            if variant == "audio" and j == 3:
                                s.audio_latents = clean_a
                        torch.save(dict(video=s.video_latents.cpu(), audio=s.audio_latents.cpu(), variant=variant, branch=b, num_condition_video_rows=vc), dest)
                        if variant == "normal":
                            control = torch.load(WORK / id_ / f"full_k2_b{b}.pt", map_location="cpu", weights_only=True)
                            assert torch.equal(control["video"], s.video_latents.cpu()), "paired control differs from experiment 1"
                        print("INTERVENTION_DONE", id_, variant, b, flush=True)
                self.inputs = original_inputs
                s.layout, s.layout_cpu = layout, layout_cpu
                s.num_condition_video_rows = cv
                s.video_latents = final["video"].to("cuda")
                s.audio_latents = final["audio"].to("cuda")
                s.step_index = 3
                return s.video_latents, s.audio_latents

            runner.run_segment = types.MethodType(segment, runner)
            result = pipe.generate(**req)
            del result
            runner.run_segment = original
            # Decode representative full-length outputs for intervention sanity checks.
            for key, value in g.items():
                setattr(s, key, value)
            for path in sorted(folder.glob("*_b0.pt")):
                d = torch.load(path, map_location="cpu", weights_only=True)
                s.num_condition_video_rows = d["num_condition_video_rows"]
                v, aa = runner.run_vae_decoder(d["video"].to("cuda"), d["audio"].to("cuda"))
                save_video(path.with_suffix(".mp4"), v.permute(0, 2, 1, 3, 4).contiguous().cpu(), aa.cpu(), runner.audio_vae.sampling_rate)
                del d, v, aa
            s.num_condition_video_rows = g["num_condition_video_rows"]
            print("INTERVENTION_SCENE_COMPLETE", id_, flush=True)


if __name__ == "__main__":
    main()
