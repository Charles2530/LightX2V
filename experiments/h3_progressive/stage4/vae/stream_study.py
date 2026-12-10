"""Task-local causal chunk streaming, compared with full decode plus x264."""

import argparse
import json
import os
import queue
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
WORK = ROOT / "experiments/h3_progressive"
OUT = WORK / "stage4/vae/stream_followup"
sys.path.insert(0, str(ROOT / "tools/h3_5090"))
from run_formal import configure_environment, install_research_patches

configure_environment()
import torch
from request_measurement import boundary_verdict, query_gpu_boundary

from lightx2v.models.networks.minimax_h3.packing import unpack_audio_tokens, unpatchify_video_tokens, video_latent_num_frames
from lightx2v.models.runners.minimax_h3.minimax_h3_runner import MiniMaxH3Runner
from lightx2v.models.video_encoders.hf.ltx2.audio_vae.ops import Audio
from lightx2v.models.video_encoders.hf.minimax_h3.decode_optimizations import quantize_decoder_blocks
from lightx2v.utils.ltx2_media_io import encode_video, get_videostream_metadata
from lightx2v.utils.set_config import build_startup_config


def decoded_chunks(vae, latents):
    """Mirror _decode, yielding only finalized chunks and cropping its last tail."""
    assert not vae.decode_parallel and not vae.cpu_offload
    device = vae._activate()
    latents = vae.denormalize_latents(latents.to(device=device, dtype=vae.sensitive_layer_dtype)).to(vae.infer_dtype)
    size = vae.tokens_chunk_size
    ratio = vae.temporal_compression_ratio
    original_tokens = latents.shape[2]
    pad = (-(original_tokens + vae.token_drop)) % size
    clips = (original_tokens + vae.token_drop + pad) // size - int(vae.token_drop > 0)
    if pad:
        latents = torch.cat([latents, latents[:, :, -1:].repeat(1, 1, pad, 1, 1)], dim=2)
    layout = vae._spatial_tile_layout(latents)
    tiles = vae._get_all_tiles(latents, clips, layout)
    overlap = None
    for index in range(clips):
        with torch.no_grad():
            decoded = [vae.decoder(vae.post_quant_conv(tile)) for tile in tiles[index * layout.num_tiles : (index + 1) * layout.num_tiles]]
            clip = vae._stitch_clip(decoded, layout.height_overlaps, layout.width_overlaps)
            chunk = clip[:, :, : size * ratio][:, :, vae.frame_pre_padding :]
            if overlap is not None:
                chunk = vae._blend(overlap, chunk, vae.frame_overlap, dim=-3)
            if vae.token_drop:
                overlap = clip[:, :, size * ratio : 2 * size * ratio][:, :, vae.frame_pre_padding :]
        yield vae.postprocess(chunk.to(vae.sensitive_layer_dtype)).float()
    if overlap is not None:
        if pad:
            intra_tail = vae.clip_length % ratio
            frames = sum(intra_tail if intra_tail and (original_tokens + offset) % size == 0 else ratio for offset in range(pad))
            overlap = overlap[:, :, :-frames]
        yield vae.postprocess(overlap.to(vae.sensitive_layer_dtype)).float()


def write_video(vae, latent, audio, path, streaming):
    options = dict(fps=24, audio=audio, output_path=str(path), video_chunks_number=1, video_codec_options={"preset": "ultrafast", "crf": "23"}, show_progress=False)
    if not streaming:
        encode_video(MiniMaxH3Runner._video_to_uint8_frames(vae.decode(latent)), **options)
        return
    pending = queue.Queue(maxsize=2)

    def consume():
        while True:
            chunk = pending.get()
            if chunk is None:
                return
            yield chunk

    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(encode_video, consume(), **options)

        def send(chunk):
            while True:
                if future.done():
                    future.result()
                    raise RuntimeError("encoder exited before all chunks")
                try:
                    pending.put(chunk, timeout=0.1)
                    return
                except queue.Full:
                    pass

        try:
            for chunk in decoded_chunks(vae, latent):
                send(MiniMaxH3Runner._video_to_uint8_frames(chunk))
        finally:
            if not future.done():
                send(None)
        future.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids", nargs="*", default=["T01_P1", "T03_FACE", "T04_TEXT", "I01_P5", "I02_FACE", "F01_CLAP", "F05_STATIC_FACE"])
    parser.add_argument("--precision", choices=["fp16", "fp8"], default="fp16")
    args = parser.parse_args()
    out = OUT / args.precision
    out.mkdir(parents=True, exist_ok=False)
    config = json.loads((WORK / "stage1/baseline/config.json").read_text())
    for key in ["device_mesh", "tensor_parallel", "cfg_parallel", "pipefusion_parallel"]:
        config.pop(key, None)
    config.update(vae_decode_parallel=False, vae_encode_parallel=False)
    config = build_startup_config(config, configure_runtime=False)
    install_research_patches(config, out)
    owner = MiniMaxH3Runner.__new__(MiniMaxH3Runner)
    owner.config = config
    vae, audio_vae = owner.load_vae()
    if args.precision == "fp8":
        quantize_decoder_blocks(vae)
    items = [item for item in json.loads((WORK / "eval_set.json").read_text())["prompts"] if item["id"] in args.ids]
    results = []
    for item in items:
        folder = out / item["id"]
        folder.mkdir()
        data = torch.load(WORK / "stage3/full/HH" / item["id"] / "seed_0/latents.pt", weights_only=True, map_location="cpu")
        latent = unpatchify_video_tokens(data["video"][len(item["inputs"]) * 1008 :], video_latent_num_frames(item["num_frames"]), 48, 84).to("cuda")
        audio_tensor = audio_vae.decode(unpack_audio_tokens(data["audio"], round(item["num_frames"] / 24 * 40)).to("cuda"))
        audio = Audio(waveform=audio_tensor[0].float().cpu(), sampling_rate=32000)
        vae.set_decode_tile_shape(304, 320)
        reference = MiniMaxH3Runner._video_to_uint8_frames(vae.decode(latent))
        offset = 0
        max_diff = 0
        equal_float = True
        reference_float = vae.decode(latent)
        for chunk in decoded_chunks(vae, latent):
            equal_float &= torch.equal(chunk, reference_float[:, :, offset : offset + chunk.shape[2]])
            rgb = MiniMaxH3Runner._video_to_uint8_frames(chunk)
            max_diff = max(max_diff, int((rgb.to(torch.int16) - reference[offset : offset + len(rgb)].to(torch.int16)).abs().max()))
            offset += len(rgb)
        assert offset == len(reference) == item["num_frames"] and max_diff == 0 and equal_float
        del reference, reference_float
        for streaming in [False, True]:
            write_video(vae, latent, audio, folder / f"warmup_{streaming}.mp4", streaming)
        timings = {"serial": [], "stream": []}
        for repeat in range(3):
            for streaming in [False, True] if repeat % 2 == 0 else [True, False]:
                name = "stream" if streaming else "serial"
                before = query_gpu_boundary()
                torch.cuda.reset_peak_memory_stats()
                started = time.perf_counter()
                path = folder / f"{name}_{repeat}.mp4"
                write_video(vae, latent, audio, path, streaming)
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - started
                after = query_gpu_boundary()
                resource = boundary_verdict(before, after, {os.getpid()})
                assert resource["boundary_checks_pass"]
                metadata = get_videostream_metadata(str(path))
                assert metadata == (24.0, item["num_frames"], 1344, 768), metadata
                timings[name].append({"wall_s": elapsed, "peak_gib": torch.cuda.max_memory_allocated() / 2**30, "resource": resource, "media": metadata})
        medians = {name: statistics.median(row["wall_s"] for row in rows) for name, rows in timings.items()}
        result = {
            "id": item["id"],
            "seed": 0,
            "precision": args.precision,
            "num_frames": offset,
            "equal_float": equal_float,
            "max_uint8_abs_diff": max_diff,
            "psnr": "infinite",
            "lpips": 0.0,
            "lpips_basis": "all decoded RGB frames exactly equal",
            "median_wall_s": medians,
            "speedup": medians["serial"] / medians["stream"],
            "requests": timings,
            "scope": "video decode + uint8/D2H + x264 + mux; audio decode excluded; HH real latent replay, not full request",
        }
        (folder / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
        results.append(result)
        print("STREAM_RESULT", item["id"], args.precision, medians, result["speedup"], flush=True)
        del latent, audio_tensor
        torch.cuda.empty_cache()
    (out / "report.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
