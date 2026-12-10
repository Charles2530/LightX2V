"""Standalone replay of real HH latents through the loaded official LightVAE."""

import argparse
import copy
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
WORK = ROOT / "experiments/h3_progressive"
S = WORK / "stage4/vae"
sys.path.insert(0, str(ROOT / "tools/h3_5090"))
from run_formal import configure_environment, install_research_patches

configure_environment()
from request_measurement import boundary_verdict, query_gpu_boundary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variants", nargs="+", default=["baseline", "channels_last_3d", "fp8_decoder"])
    p.add_argument("--ids", nargs="*", default=["T01_P1", "T03_FACE", "T04_TEXT", "I01_P5", "I02_FACE", "F01_CLAP", "F05_STATIC_FACE"])
    p.add_argument("--profile", action="store_true")
    args = p.parse_args()
    import os

    import torch

    from lightx2v.models.networks.minimax_h3.packing import unpack_audio_tokens, unpatchify_video_tokens, video_latent_num_frames
    from lightx2v.models.runners.minimax_h3.minimax_h3_runner import MiniMaxH3Runner
    from lightx2v.models.video_encoders.hf.ltx2.audio_vae.ops import Audio
    from lightx2v.utils.ltx2_media_io import encode_video
    from lightx2v.utils.set_config import build_startup_config

    c = json.loads((WORK / "stage1/baseline/config.json").read_text())
    for k in ["device_mesh", "tensor_parallel", "cfg_parallel", "pipefusion_parallel"]:
        c.pop(k, None)
    c.update(vae_decode_parallel=False, vae_encode_parallel=False)
    config = build_startup_config(c, configure_runtime=False)
    install_research_patches(config, S)
    owner = MiniMaxH3Runner.__new__(MiniMaxH3Runner)
    owner.config = config
    vae, audio_vae = owner.load_vae()
    base_decoder = copy.deepcopy(vae.decoder)
    base_post = copy.deepcopy(vae.post_quant_conv)
    inventory = {
        key: getattr(vae, key, None)
        for key in [
            "infer_dtype",
            "sensitive_layer_dtype",
            "tile_sample_min_height",
            "tile_sample_min_width",
            "tile_sample_min_overlap_height",
            "tile_sample_min_overlap_width",
            "tokens_chunk_size",
            "token_overlap",
            "frame_overlap",
            "token_drop",
            "clip_length",
        ]
    }
    (S / "runtime_inventory.json").write_text(
        json.dumps(
            {
                "properties": inventory,
                "linear_dtypes": sorted({str(m.weight.dtype) for m in vae.decoder.modules() if isinstance(m, torch.nn.Linear)}),
                "use_compile": c["vae_use_compile"],
                "lightvae": c["research_lightvae_decoder"],
                "note": "Original checkpoint FP8 decoder is replaced by official 12-layer LightVAE; decoder linear tensors are FP16, original encoder remains quantized.",
            },
            indent=2,
            default=str,
        )
        + "\n"
    )
    manifest = json.loads((WORK / "eval_set.json").read_text())
    items = [x for x in manifest["prompts"] if x["id"] in args.ids]
    results = []
    for variant in args.variants:
        vae.decoder = copy.deepcopy(base_decoder)
        vae.post_quant_conv = copy.deepcopy(base_post)
        if variant == "channels_last_3d":
            vae.decoder.to(memory_format=torch.channels_last_3d)
            vae.post_quant_conv.to(memory_format=torch.channels_last_3d)
        elif variant in ("fp8_decoder", "fp8_block_linears"):

            def quantize(parent):
                for name, child in list(parent.named_children()):
                    if isinstance(child, torch.nn.Linear):
                        layer = vae._make_fp8_linear(child)
                        weight = child.weight.detach().float()
                        scale = weight.abs().amax(1, keepdim=True).clamp_min(1e-8) / 14
                        layer.weight = (weight / scale).to(torch.float8_e4m3fn)
                        layer.weight_scale = scale
                        layer.bias = child.bias.detach().clone() if child.bias is not None else None
                        layer.enable_fp8_f16_accum(14.0)
                        setattr(parent, name, layer)
                    else:
                        quantize(child)

            if variant == "fp8_block_linears":
                # The first all-linear trial failed at the small proj_in
                # shape. Preserve sensitive boundary projections and test
                # only the core block projections of the existing backend.
                for block in vae.decoder.transformer_blocks:
                    quantize(block)
            else:
                quantize(vae.decoder)
        elif variant != "baseline":
            raise ValueError(variant)
        for item in items:
            group = S / variant / item["id"]
            group.mkdir(parents=True, exist_ok=True)
            if (group / "metrics.json").exists():
                continue
            data = torch.load(WORK / "stage3/full/HH" / item["id"] / "seed_0/latents.pt", weights_only=True, map_location="cpu")
            count = len(item["inputs"])
            ncond = count * 1008
            latent = unpatchify_video_tokens(data["video"][ncond:], video_latent_num_frames(item["num_frames"]), 48, 84).to("cuda")
            audio = audio_vae.decode(unpack_audio_tokens(data["audio"], round(item["num_frames"] / 24 * 40)).to("cuda"))
            vae.set_decode_tile_shape(304, 320)
            if variant == "channels_last_3d":
                latent = latent.contiguous(memory_format=torch.channels_last_3d)
            for _ in range(1):
                warm = vae.decode(latent)
                torch.cuda.synchronize()
                del warm
            vals = []
            for repeat in range(3):
                before = query_gpu_boundary()
                torch.cuda.reset_peak_memory_stats()
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                wall = time.perf_counter()
                output = vae.decode(latent)
                end.record()
                end.synchronize()
                elapsed = time.perf_counter() - wall
                after = query_gpu_boundary()
                vals.append(
                    {"decode_s": elapsed, "cuda_ms": start.elapsed_time(end), "peak_gib": torch.cuda.max_memory_allocated() / 2**30, "resource": boundary_verdict(before, after, {os.getpid()})}
                )
            if args.profile and variant == "baseline" and item["id"] == "T01_P1":
                from tools.profile.capture import Capture

                # Explicit CUPTI startup probe before the real measured scope.
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]):
                    torch.ones(1024, device="cuda").mul_(2)
                    torch.cuda.synchronize()
                with Capture(
                    S / "profile",
                    enabled=True,
                    warmup=0,
                    count=1,
                    metadata={"model": "H3 LightVAE", "input_source": "stage3/full/HH/T01_P1/seed0", "dtype": "FP16 decoder, FP32 sensitive", "tile": [304, 320]},
                ) as capture:
                    output = capture.call(vae.decode, latent)
                torch.cuda.synchronize()
            post_start = time.perf_counter()
            frames = MiniMaxH3Runner._video_to_uint8_frames(output)
            torch.cuda.synchronize()
            post = time.perf_counter() - post_start
            # Uniform 16 frames preserve actual decoded RGB, before MP4 loss.
            indexes = torch.linspace(0, len(frames) - 1, 16).long()
            sample = frames[indexes].clone()
            torch.save(sample, group / "sample_rgb.pt")
            ref_path = S / "baseline" / item["id"] / "reference_uint8.pt"
            if variant == "baseline":
                torch.save(frames, ref_path)
                psnr = None
                equal = True
                maximum = 0
            else:
                ref = torch.load(ref_path, weights_only=True, map_location="cpu")
                diff = frames.float() - ref.float()
                mse = float(diff.square().mean())
                psnr = 10 * __import__("math").log10(255**2 / max(mse, 1e-20))
                equal = torch.equal(frames, ref)
                maximum = float(diff.abs().max())
                del ref, diff
            encode_start = time.perf_counter()
            encode_video(
                frames,
                fps=24,
                audio=Audio(waveform=audio[0].float().cpu(), sampling_rate=32000),
                output_path=str(group / "video.mp4"),
                video_chunks_number=1,
                video_codec_options={"preset": "ultrafast", "crf": "23"},
                show_progress=False,
            )
            save_s = time.perf_counter() - encode_start
            row = {
                "variant": variant,
                "id": item["id"],
                "n_prompt_seed_pairs": 1,
                "seed": 0,
                "real_latent_source": "stage3/full/HH",
                "decode_requests": vals,
                "postprocess_uint8_d2h_s": post,
                "cpu_x264_save_s": save_s,
                "psnr_uint8_vs_baseline": psnr,
                "equal_uint8_vs_baseline": equal,
                "max_uint8_abs_diff": maximum,
                "evaluation_note": "Decode-only replay, not a complete request speedup; no causal chunk overlap modified.",
            }
            (group / "metrics.json").write_text(json.dumps(row, indent=2) + "\n")
            results.append(row)
            print("VAE_REPLAY", variant, item["id"], [v["decode_s"] for v in vals], psnr, equal, flush=True)
            del frames, output, latent, audio
            torch.cuda.empty_cache()
    (S / "results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
