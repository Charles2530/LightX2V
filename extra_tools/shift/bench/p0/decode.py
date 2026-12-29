"""Decode paired held-out H3 endpoints with only the two VAEs."""

import json
import os
import sys
from pathlib import Path

import torch

from lightx2v.models.audio_encoders.hf.minimax_h3 import MiniMaxH3AudioVAE
from lightx2v.models.networks.minimax_h3.packing import (
    FRAMES_PER_CHUNK,
    audio_latent_num_frames,
    unpack_audio_tokens,
    unpatchify_video_tokens,
    video_latent_num_frames,
)
from lightx2v.models.video_encoders.hf.minimax_h3 import MiniMaxH3VideoVAE
from lightx2v.models.video_encoders.hf.minimax_h3_causal.video_writer import MiniMaxH3StreamingVideoWriter
from lightx2v.utils.audio_io import Audio

root = Path(os.environ["R"])
rank = int(sys.argv[1][-1])
out = root / "budget"
out.mkdir(exist_ok=True)
ordered = [json.loads(line) for line in (root / f"run{rank}.jsonl").read_text().splitlines()]
assert len({r["key"] for r in ordered}) == len(ordered) == 224
assert all(r["nfe"] in (4, 6, 8, 10, 12, 14) for r in ordered)
(out / f"manifest{rank}.json").write_text(json.dumps(ordered, indent=2))

model = os.environ["MODEL"]
video_vae = MiniMaxH3VideoVAE.from_pretrained(model, device="cuda", cpu_offload=False)
audio_vae = MiniMaxH3AudioVAE.from_pretrained(model, device="cuda", cpu_offload=False)


@torch.inference_mode()
def decode(entry):
    torch.manual_seed(entry["seed"])
    path = out / (entry["key"] + ".mp4")
    if path.exists():
        return
    v, a = torch.load(root / "latent" / (entry["key"] + ".pt"), map_location="cuda", weights_only=True)
    assert torch.isfinite(v).all() and torch.isfinite(a).all()
    z = unpatchify_video_tokens(v, video_latent_num_frames(56), 20, 36, channels=24, patch_size=(1, 2, 2))
    writer = MiniMaxH3StreamingVideoWriter(str(path), 56, 24, audio_sampling_rate=audio_vae.sampling_rate, pinned_memory=True)
    try:
        video = video_vae.decode(z, output_writer=writer)
        wave = audio_vae.decode(unpack_audio_tokens(a, audio_latent_num_frames(56)))
        if video is not None:
            for chunk in video.split(FRAMES_PER_CHUNK, dim=2):
                writer.write(video_vae.rgb_to_uint8(chunk))
        writer.audio = Audio(waveform=wave[0].float().cpu(), sampling_rate=audio_vae.sampling_rate)
        writer.finish()
    finally:
        writer.close()
    print("decoded", path.name)


for entry in ordered:
    decode(entry)
