"""Task-local SP2 clip streaming with the original tile stitch and causal blend."""

import hashlib
import queue
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.distributed as dist

from lightx2v.models.runners.minimax_h3.minimax_h3_runner import MiniMaxH3Runner
from lightx2v.utils.ltx2_media_io import encode_video


def clip_task_counts(global_counts, start, end):
    """Intersect one clip with the native full-video contiguous rank ranges."""
    counts = []
    offset = 0
    for count in global_counts:
        counts.append(max(0, min(end, offset + count) - max(start, offset)))
        offset += count
    return counts


def gather_assigned_clip(vae, tiles, task_counts, template):
    rank = dist.get_rank()
    start = sum(task_counts[:rank])
    local = [vae.decoder(vae.post_quant_conv(tile)) for tile in tiles[start : start + task_counts[rank]]]
    if rank != 0:
        if local:
            batch = torch.stack(local).contiguous()
            for request in dist.batch_isend_irecv([dist.P2POp(dist.isend, batch, 0, group=vae.decode_group)]):
                request.wait()
        return None, template
    if local:
        template = (local[0].shape, local[0].dtype, local[0].device)
    shape, dtype, device = template
    buffers, operations = [], []
    for source, count in enumerate(task_counts[1:], start=1):
        if count:
            buffer = torch.empty((count, *shape), dtype=dtype, device=device)
            buffers.append(buffer)
            operations.append(dist.P2POp(dist.irecv, buffer, source, group=vae.decode_group))
    if operations:
        for request in dist.batch_isend_irecv(operations):
            request.wait()
    for buffer in buffers:
        local.extend(buffer.unbind())
    return local, template


def decoded_chunks(vae, latents):
    assert not vae.cpu_offload
    device = vae._activate()
    latents = vae.denormalize_latents(latents.to(device=device, dtype=vae.sensitive_layer_dtype)).to(vae.infer_dtype)
    size = vae.tokens_chunk_size
    ratio = vae.temporal_compression_ratio
    original_tokens = latents.shape[2]
    pad = (-(original_tokens + vae.token_drop)) % size
    clips = (original_tokens + vae.token_drop + pad) // size - int(vae.token_drop > 0)
    if clips <= 0:
        raise ValueError("Video latent sequence is too short for causal decoding")
    intra_tail = vae.clip_length % ratio
    pad_frames = sum(intra_tail if intra_tail and (original_tokens + offset) % size == 0 else ratio for offset in range(pad))
    remaining_frames = clips * vae.clip_length + (vae.frame_overlap if vae.token_drop else 0) - pad_frames
    if pad:
        latents = torch.cat([latents, latents[:, :, -1:].repeat(1, 1, pad, 1, 1)], dim=2)
    layout = vae._spatial_tile_layout(latents)
    tiles = vae._get_all_tiles(latents, clips, layout)
    overlap = None
    rank = dist.get_rank() if vae.decode_parallel else 0
    global_counts = vae._balanced_task_counts(len(tiles), dist.get_world_size()) if vae.decode_parallel else None
    template = None
    for index in range(clips):
        with torch.no_grad():
            clip_tiles = tiles[index * layout.num_tiles : (index + 1) * layout.num_tiles]
            if vae.decode_parallel:
                counts = clip_task_counts(global_counts, index * layout.num_tiles, (index + 1) * layout.num_tiles)
                decoded, template = gather_assigned_clip(vae, clip_tiles, counts, template)
                if rank != 0:
                    continue
            else:
                decoded = [vae.decoder(vae.post_quant_conv(tile)) for tile in clip_tiles]
            clip = vae._stitch_clip(decoded, layout.height_overlaps, layout.width_overlaps)
            chunk = clip[:, :, : size * ratio][:, :, vae.frame_pre_padding :]
            if overlap is not None:
                chunk = vae._blend(overlap, chunk, vae.frame_overlap, dim=-3)
            if vae.token_drop:
                overlap = clip[:, :, size * ratio : 2 * size * ratio][:, :, vae.frame_pre_padding :]
        chunk = chunk[:, :, :remaining_frames]
        remaining_frames -= chunk.shape[2]
        if chunk.shape[2]:
            yield vae.postprocess(chunk.to(vae.sensitive_layer_dtype)).float()
    if rank == 0 and overlap is not None:
        overlap = overlap[:, :, :remaining_frames]
        if overlap.shape[2]:
            yield vae.postprocess(overlap.to(vae.sensitive_layer_dtype)).float()


def verify_stream(vae, latent, native_decode):
    latent_hash = hashlib.sha256(latent.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
    latent_hashes = [latent_hash]
    if vae.decode_parallel:
        latent_hashes = [None] * dist.get_world_size()
        dist.all_gather_object(latent_hashes, latent_hash)
    reference = native_decode(latent)
    offset = 0
    equal_float = True
    max_uint8 = 0
    for chunk in decoded_chunks(vae, latent):
        target = reference[:, :, offset : offset + chunk.shape[2]]
        equal_float &= torch.equal(chunk, target)
        a = MiniMaxH3Runner._video_to_uint8_frames(chunk)
        b = MiniMaxH3Runner._video_to_uint8_frames(target)
        max_uint8 = max(max_uint8, int((a.to(torch.int16) - b.to(torch.int16)).abs().max()))
        offset += chunk.shape[2]
    if reference is not None:
        assert offset == reference.shape[2]
    result = {"equal_float": equal_float, "max_uint8_abs_diff": max_uint8, "n_frames_rank0": offset, "parallel": vae.decode_parallel, "latent_sha256_per_rank": latent_hashes}
    if vae.decode_parallel:
        values = [result if dist.get_rank() == 0 else None]
        dist.broadcast_object_list(values, src=0)
        result = values[0]
    return result


def write_stream(vae, latent, audio, output_path, timings=None):
    """All ranks must call; rank 0 owns CPU x264, all ranks retain CUDA on caller."""
    rank = dist.get_rank() if vae.decode_parallel else 0
    if rank != 0:
        for _ in decoded_chunks(vae, latent):
            pass
        return
    import time

    pending = queue.Queue(maxsize=2)
    wait_for_chunk_s = 0.0

    def consume():
        nonlocal wait_for_chunk_s
        while True:
            started = time.perf_counter()
            chunk = pending.get()
            wait_for_chunk_s += time.perf_counter() - started
            if chunk is None:
                return
            yield chunk

    def encode():
        started = time.perf_counter()
        encode_video(consume(), fps=24, audio=audio, output_path=str(output_path), video_chunks_number=1, video_codec_options={"preset": "ultrafast", "crf": "23"}, show_progress=False)
        if timings is not None:
            timings["encoder_thread_wall_including_wait_s"] = time.perf_counter() - started
            timings["encode_mux_active_host_wall_s"] = timings["encoder_thread_wall_including_wait_s"] - wait_for_chunk_s

    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(encode)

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

        started = time.perf_counter()
        post_s = 0.0
        next_chunk_s = 0.0
        try:
            chunks = decoded_chunks(vae, latent)
            while True:
                decode_start = time.perf_counter()
                try:
                    chunk = next(chunks)
                except StopIteration:
                    break
                next_chunk_s += time.perf_counter() - decode_start
                post_start = time.perf_counter()
                rgb = MiniMaxH3Runner._video_to_uint8_frames(chunk)
                post_s += time.perf_counter() - post_start
                send(rgb)
        finally:
            if not future.done():
                send(None)
        future.result()
        if timings is not None:
            timings.update(
                stream_decode_postprocess_encode_s=time.perf_counter() - started,
                uint8_d2h_host_s=post_s,
                decoder_producer_host_submission_s=next_chunk_s,
                note="Encoder wall includes producer waits; producer is asynchronous submission, D2H includes GPU completion; timings overlap and must not be added",
            )
