"""Decode saved oracle latents only: no DiT, text encoder or new diffusion branches."""

import argparse
import os
import sys
import time

from common import ROOT, SCENES, WORK, write

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
for key, name in [
    ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
    ("TRITON_CACHE_DIR", "triton"),
    ("CUDA_CACHE_PATH", "cuda"),
]:
    os.environ.setdefault(key, str(WORK / "cache" / name))
sys.path[:0] = [str(ROOT), str(ROOT / "tools/h3_5090")]
from run_formal import configure_environment

configure_environment()
import json

import numpy as np
import torch
import torch.distributed as dist

from lightx2v.models.audio_encoders.hf.minimax_h3 import MiniMaxH3AudioVAE
from lightx2v.models.networks.minimax_h3.packing import (
    unpack_audio_tokens,
    unpatchify_video_tokens,
)
from lightx2v.models.video_encoders.hf.ltx2.audio_vae.ops import Audio
from lightx2v.models.video_encoders.hf.minimax_h3.video_vae import MiniMaxH3VideoVAE
from lightx2v.utils.ltx2_media_io import encode_video


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ids", nargs="+", default=SCENES)
    p.add_argument("--phase", default="all")
    a = p.parse_args()
    torch.set_grad_enabled(False)
    torch.set_num_threads(8)
    if not dist.is_initialized():
        dist.init_process_group("nccl")
    config = json.loads((WORK / "config.json").read_text())
    vae = MiniMaxH3VideoVAE.from_pretrained(
        config["model_path"],
        device="cuda",
        cpu_offload=False,
        checkpoint_path=config["video_vae_quantized_ckpt"],
        quant_scheme=config["video_vae_quant_scheme"],
        encoder_conv_mode=config["vae_encoder_conv_mode"],
        sensitive_layer_dtype=torch.float32,
        use_compile=config["vae_use_compile"],
        attn_type=config["vae_attn_type"],
        offload_granularity="model",
        decoder_checkpoint_path=config["video_vae_decoder_ckpt"],
    )
    vae.set_decode_tile_shape(*config["vae_decode_tile_shape"]["768x1344"])
    avae = MiniMaxH3AudioVAE.from_pretrained(config["model_path"], device="cuda", cpu_offload=False)
    for scene in a.ids:
        geom = json.loads((WORK / "quality_data" / scene / "geometry.json").read_text())
        cv = geom["num_condition_video_rows"]
        paths = sorted(
            (WORK / "jobs" / scene).glob("*/job.json"),
            key=lambda p: (p.parent.name != "dense", p.parent.name),
        )
        for path in paths:
            folder = path.parent
            if a.phase != "all" and json.loads(path.read_text())["phase"] != a.phase:
                continue
            if (folder / "decode.json").exists():
                continue
            data = torch.load(folder / "latents.pt", map_location="cpu", weights_only=True)
            latents = unpatchify_video_tokens(
                data["video"][cv:].to("cuda"),
                geom["num_latent_frames"],
                geom["latent_height"],
                geom["latent_width"],
                channels=24,
                patch_size=(1, 2, 2),
            )
            audio = unpack_audio_tokens(data["audio"].to("cuda"), geom["num_audio_latents"])
            torch.cuda.synchronize()
            start = time.perf_counter()
            video = vae.decode(latents)
            waveform = avae.decode(audio)
            frames = (video[0].permute(1, 2, 3, 0).float() * 255).round().to(torch.uint8).cpu().contiguous()
            assert frames.shape == (geom["num_frames"], 768, 1344, 3), frames.shape
            encode_video(
                video=frames,
                fps=24,
                audio=Audio(waveform=waveform[0].float().cpu(), sampling_rate=avae.sampling_rate),
                output_path=str(folder / "video.mp4"),
                video_chunks_number=1,
                video_codec_options={"preset": "ultrafast", "crf": "23"},
            )
            np.save(folder / "middle.npy", frames[len(frames) // 2].numpy())
            write(
                folder / "decode.json",
                {
                    "classification": json.loads(path.read_text())["classification"],
                    "decoder": "same baseline LightVAE, video core not additionally quantized",
                    "frames": len(frames),
                    "shape": list(frames.shape),
                    "audio_hz": avae.sampling_rate,
                    "decode_and_save_s": time.perf_counter() - start,
                    "DiT_forward_count": 0,
                    "inference_speedup": None,
                },
            )
            del data, video, waveform, frames, latents, audio
            print("DECODED", scene, folder.name, flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
