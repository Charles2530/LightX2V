"""Compare identical FP8 tiles across ranks before testing stream assembly."""

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
WORK = ROOT / "experiments/h3_progressive"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--launch-record", type=Path, required=True)
    parser.add_argument("--workload-record", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT / "tools/h3_5090"))
    from run_formal import configure_environment, install_research_patches

    configure_environment()
    import torch
    import torch.distributed as dist

    rank = int(os.environ["RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", timeout=timedelta(seconds=90))
    from streaming import decoded_chunks

    from lightx2v.models.networks.minimax_h3.packing import unpatchify_video_tokens, video_latent_num_frames
    from lightx2v.models.runners.minimax_h3.minimax_h3_runner import MiniMaxH3Runner
    from lightx2v.models.video_encoders.hf.minimax_h3.decode_optimizations import quantize_decoder_blocks
    from lightx2v.utils.set_config import build_startup_config

    def digest(value):
        return hashlib.sha256(value.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()

    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
    config = json.loads((WORK / "stage1/baseline/config.json").read_text())
    for key in ["device_mesh", "tensor_parallel", "cfg_parallel", "pipefusion_parallel"]:
        config.pop(key, None)
    config.update(vae_decode_parallel=True, vae_encode_parallel=False)
    config = build_startup_config(config, configure_runtime=False)
    install_research_patches(config, args.output)
    owner = MiniMaxH3Runner.__new__(MiniMaxH3Runner)
    owner.config = config
    vae, audio_vae = owner.load_vae()
    del audio_vae
    count = quantize_decoder_blocks(vae)
    vae.set_decode_tile_shape(304, 320)
    weights = {}
    for prefix, component in [("decoder", vae.decoder), ("post_quant_conv", vae.post_quant_conv)]:
        for name, module in component.named_modules():
            for attribute in ["weight", "weight_scale", "bias"]:
                value = getattr(module, attribute, None)
                if isinstance(value, torch.Tensor):
                    weights[f"{prefix}.{name}.{attribute}"] = digest(value)
        for name, value in component.named_buffers():
            weights[f"{prefix}.buffer.{name}"] = digest(value)
    weights_per_rank = [None] * 2
    dist.all_gather_object(weights_per_rank, weights)
    conflicts = [name for name in weights if weights[name] != weights_per_rank[1 - rank].get(name)]
    data = torch.load(WORK / "stage1/baseline/T01_P1/seed_0/latents.pt", weights_only=True, map_location="cpu")
    latent = unpatchify_video_tokens(data["video"], video_latent_num_frames(243), 48, 84).to("cuda")
    normalized = vae.denormalize_latents(latent.to(dtype=vae.sensitive_layer_dtype)).to(vae.infer_dtype)
    clips = (normalized.shape[2] + vae.token_drop) // vae.tokens_chunk_size - int(vae.token_drop > 0)
    layout = vae._spatial_tile_layout(normalized)
    tiles = vae._get_all_tiles(normalized, clips, layout)
    tile_rows = []
    for index in sorted({0, layout.num_tiles // 2, len(tiles) // 2, len(tiles) - 1}):
        tile = tiles[index]
        hashes = [None] * 2
        dist.all_gather_object(hashes, digest(tile))
        with torch.no_grad():
            projected = vae.post_quant_conv(tile)
            projected_hashes = [None] * 2
            dist.all_gather_object(projected_hashes, digest(projected))
            output = vae.decoder(projected)
            repeated = vae.decoder(vae.post_quant_conv(tile))
        row = {
            "tile": index,
            "latent_hashes": hashes,
            "post_quant_output_hashes": projected_hashes,
            "same_rank_repeat_equal": torch.equal(output, repeated),
            "same_rank_repeat_max": float((output - repeated).abs().max()),
        }
        if rank == 1:
            dist.send(output.contiguous(), dst=0)
        else:
            peer = torch.empty_like(output, memory_format=torch.contiguous_format)
            dist.recv(peer, src=1)
            row.update(cross_rank_equal=torch.equal(output, peer), cross_rank_max=float((output - peer).abs().max()), cross_rank_mean=float((output.float() - peer.float()).abs().mean()))
            tile_rows.append(row)
            (args.output / "tile_probe.json").write_text(json.dumps({"quantized_linears": count, "weight_conflicts": conflicts, "tiles": tile_rows}, indent=2) + "\n")
        dist.barrier()
    reference = vae.decode(latent)
    offset = 0
    chunks = []
    for chunk in decoded_chunks(vae, latent):
        target = reference[:, :, offset : offset + chunk.shape[2]]
        a = MiniMaxH3Runner._video_to_uint8_frames(chunk)
        b = MiniMaxH3Runner._video_to_uint8_frames(target)
        chunks.append(
            {
                "start_frame": offset,
                "n_frames": chunk.shape[2],
                "float_equal": torch.equal(chunk, target),
                "float_max": float((chunk - target).abs().max()),
                "uint8_max": int((a.to(torch.int16) - b.to(torch.int16)).abs().max()),
            }
        )
        offset += chunk.shape[2]
    if rank == 0:
        (args.output / "stream_probe.json").write_text(
            json.dumps({"weight_conflicts": conflicts, "n_tiles": len(tiles), "tiles_per_clip": layout.num_tiles, "n_clips": clips, "chunks": chunks}, indent=2) + "\n"
        )
    dist.barrier()
    dist.destroy_process_group()
    torch.cuda.synchronize()
    if rank == 0:
        record = json.loads(args.launch_record.read_text())
        record.update(end=time.monotonic(), scope="Frozen-latent FP8 cross-rank tile and stream probe complete; teardown separate")
        args.workload_record.write_text(json.dumps(record, indent=2) + "\n")
    time.sleep(4)


if __name__ == "__main__":
    main()
