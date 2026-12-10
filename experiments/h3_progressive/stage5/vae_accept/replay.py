"""Same-latent LightVAE FP16/core-FP8 pairs over the frozen 2x48 set."""

import argparse
import copy
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
WORK = ROOT / "experiments/h3_progressive"
OUT = Path(__file__).resolve().parent


def laplacian(frames):
    import cv2
    import numpy as np

    return float(np.mean([np.log1p(cv2.Laplacian(cv2.cvtColor(frame.numpy(), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255, cv2.CV_32F, ksize=1).var()) for frame in frames]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", nargs="+", choices=["HHHH", "HH"], default=["HHHH", "HH"])
    parser.add_argument("--ids", nargs="*")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--launch-record", type=Path)
    parser.add_argument("--workload-record", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT / "tools/h3_5090"))
    from run_formal import configure_environment, install_research_patches

    configure_environment()
    import cv2
    import torch
    from request_measurement import boundary_verdict, query_gpu_boundary

    from lightx2v.models.networks.minimax_h3.packing import unpack_audio_tokens, unpatchify_video_tokens, video_latent_num_frames
    from lightx2v.models.runners.minimax_h3.minimax_h3_runner import MiniMaxH3Runner
    from lightx2v.models.video_encoders.hf.ltx2.audio_vae.ops import Audio
    from lightx2v.models.video_encoders.hf.minimax_h3.decode_optimizations import quantize_decoder_blocks
    from lightx2v.utils.ltx2_media_io import encode_video
    from lightx2v.utils.set_config import build_startup_config

    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    config = json.loads((WORK / "stage1/baseline/config.json").read_text())
    for key in ["device_mesh", "tensor_parallel", "cfg_parallel", "pipefusion_parallel"]:
        config.pop(key, None)
    config.update(vae_decode_parallel=False, vae_encode_parallel=False)
    config = build_startup_config(config, configure_runtime=False)
    install_research_patches(config, OUT)
    owner = MiniMaxH3Runner.__new__(MiniMaxH3Runner)
    owner.config = config
    vae, audio_vae = owner.load_vae()
    decoders = {"fp16": vae.decoder}
    vae.decoder = copy.deepcopy(vae.decoder)
    quantized_linears = quantize_decoder_blocks(vae)
    decoders["fp8"] = vae.decoder
    vae.set_decode_tile_shape(304, 320)
    manifest = json.loads((WORK / "eval_set.json").read_text())
    assert hashlib.sha256((WORK / "eval_set.json").read_bytes()).hexdigest() == (WORK / "stage1/eval_set_sha256.txt").read_text().strip()
    (OUT / "runtime_inventory.json").write_text(
        json.dumps(
            {
                "decoder_checkpoint": config["research_lightvae_decoder"],
                "core_fp8_linears": quantized_linears,
                "fp16_decoder_linear_dtypes": sorted({str(module.weight.dtype) for module in decoders["fp16"].modules() if isinstance(module, torch.nn.Linear)}),
                "decode_tile": [304, 320],
                "spatial_overlap": [vae.tile_sample_min_overlap_height, vae.tile_sample_min_overlap_width],
                "token_overlap": vae.token_overlap,
                "frame_overlap": vae.frame_overlap,
                "token_drop": vae.token_drop,
                "use_compile": vae.decoder.use_compile,
            },
            indent=2,
        )
        + "\n"
    )
    items = [item for item in manifest["prompts"] if not args.ids or item["id"] in args.ids]
    warmed = set()
    for source in args.sources:
        source_root = WORK / "stage1/baseline" if source == "HHHH" else WORK / "stage3/full/HH"
        for item in items:
            for seed in args.seeds:
                folder = OUT / "replay" / source / item["id"] / f"seed_{seed}"
                folder.mkdir(parents=True, exist_ok=True)
                if (folder / "pair.json").exists():
                    continue
                input_path = source_root / item["id"] / f"seed_{seed}/latents.pt"
                data = torch.load(input_path, weights_only=True, map_location="cpu")
                latent = unpatchify_video_tokens(data["video"][len(item["inputs"]) * 1008 :], video_latent_num_frames(item["num_frames"]), 48, 84).to("cuda")
                audio = audio_vae.decode(unpack_audio_tokens(data["audio"], round(item["num_frames"] / 24 * 40)).to("cuda"))
                audio = Audio(waveform=audio[0].float().cpu(), sampling_rate=32000)
                references = None
                rows = {}
                for precision in ["fp16", "fp8"]:
                    vae.decoder = decoders[precision]
                    warm_key = (precision, item["num_frames"])
                    if warm_key not in warmed:
                        vae.decode(latent)
                        torch.cuda.synchronize()
                        warmed.add(warm_key)
                    torch.cuda.reset_peak_memory_stats()
                    before = query_gpu_boundary()
                    started = time.perf_counter()
                    output = vae.decode(latent)
                    torch.cuda.synchronize()
                    decode_s = time.perf_counter() - started
                    frames = MiniMaxH3Runner._video_to_uint8_frames(output)
                    del output
                    after = query_gpu_boundary()
                    resource = boundary_verdict(before, after, {os.getpid()})
                    assert resource["boundary_checks_pass"], resource
                    assert len(frames) == item["num_frames"]
                    indexes = ((torch.arange(16) + 0.5) * len(frames) / 16).long().clamp_max(len(frames) - 1)
                    torch.save(frames[indexes], folder / f"{precision}_sample_rgb.pt")
                    row = {
                        "id": item["id"],
                        "seed": seed,
                        "source": source,
                        "precision": precision,
                        "categories": item["categories"],
                        "task": item["task"],
                        "decode_s": decode_s,
                        "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
                        "laplacian_log_mean": laplacian(frames),
                        "resource": resource,
                        "input_latents": str(input_path),
                        "rgb_sample_frame_indices": indexes.tolist(),
                    }
                    encode_video(
                        frames, fps=24, audio=audio, output_path=str(folder / f"{precision}.mp4"), video_chunks_number=1, video_codec_options={"preset": "ultrafast", "crf": "23"}, show_progress=False
                    )
                    if precision == "fp16":
                        references = frames
                    else:
                        squared = 0.0
                        maximum = 0
                        for a, b in zip(frames.split(8), references.split(8)):
                            diff = a.float() - b.float()
                            squared += float(diff.square().sum(dtype=torch.float64))
                            maximum = max(maximum, int(diff.abs().max()))
                        mse = squared / frames.numel()
                        row.update(psnr_uint8=10 * math.log10(255**2 / max(mse, 1e-20)), mse_uint8=mse, max_uint8_abs_diff=maximum, equal_uint8=maximum == 0)
                        del references
                    rows[precision] = row
                    (folder / f"{precision}.json").write_text(json.dumps(row, indent=2) + "\n")
                pair = {
                    "id": item["id"],
                    "seed": seed,
                    "source": source,
                    "categories": item["categories"],
                    "task": item["task"],
                    "psnr_uint8": rows["fp8"]["psnr_uint8"],
                    "laplacian_delta": rows["fp8"]["laplacian_log_mean"] - rows["fp16"]["laplacian_log_mean"],
                    "rows": rows,
                }
                (folder / "pair.json").write_text(json.dumps(pair, indent=2) + "\n")
                print("VAE_PAIR", source, item["id"], seed, pair["psnr_uint8"], pair["laplacian_delta"], flush=True)
                del latent, frames, data
                torch.cuda.empty_cache()
    if args.workload_record:
        torch.cuda.synchronize()
        record = json.loads(args.launch_record.read_text())
        record.update(end=time.monotonic(), scope="All paired replay decodes and encoded media complete; interpreter teardown separate")
        args.workload_record.write_text(json.dumps(record, indent=2) + "\n")
        time.sleep(4)


if __name__ == "__main__":
    main()
