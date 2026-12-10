"""CPU causal assembly regression against the production H3 decode algorithm."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[4]


def extract(path, names, class_name=None):
    tree = ast.parse(path.read_text())
    nodes = tree.body if class_name is None else next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name).body
    functions = [node for node in nodes if isinstance(node, ast.FunctionDef) and node.name in names]
    for node in functions:
        node.decorator_list = []
    module = ast.Module(body=functions, type_ignores=[])
    namespace = {"torch": torch, "_SpatialTileLayout": object}
    exec(compile(module, str(path), "exec"), namespace)
    return namespace


native = extract(ROOT / "lightx2v/models/video_encoders/hf/minimax_h3/video_vae.py", {"_decode", "_blend", "_get_all_tiles"}, "MiniMaxH3VideoVAE")
stream_functions = extract(Path(__file__).with_name("streaming.py"), {"decoded_chunks", "clip_task_counts", "gather_assigned_clip"})
stream = stream_functions["decoded_chunks"]


class VAE:
    cpu_offload = False
    decode_parallel = False
    tokens_chunk_size = 5
    token_overlap = 2
    token_drop = 3
    temporal_compression_ratio = 4
    frame_overlap = 5
    frame_pre_padding = 3
    clip_length = 17
    sensitive_layer_dtype = torch.float32
    infer_dtype = torch.float16
    _decode = native["_decode"]
    _get_all_tiles = native["_get_all_tiles"]
    _blend = staticmethod(native["_blend"])

    def _activate(self):
        return torch.device("cpu")

    def denormalize_latents(self, value):
        return value * 0.9 + 0.1

    def postprocess(self, value):
        return (value * 0.229 + 0.485).clamp_(0, 1)

    def _spatial_tile_layout(self, value):
        return SimpleNamespace(num_tiles=1, height_slices=[slice(None)], width_slices=[slice(None)], height_overlaps=[], width_overlaps=[])

    def post_quant_conv(self, value):
        return value

    def decoder(self, value):
        # This exercises assembly and overlap, not a learned-decoder quality test.
        return value.repeat_interleave(4, dim=2)

    def _stitch_clip(self, tiles, height_overlaps, width_overlaps):
        return tiles[0]


@pytest.mark.parametrize("frames", [124, 192, 243])
def test_native_causal_assembly_for_all_requested_frame_counts(frames):
    vae = VAE()
    tokens = (frames - 5) // 17 * 5 + 2
    latent = torch.randn(1, 3, tokens, 2, 3, generator=torch.Generator().manual_seed(17))
    normalized = vae.denormalize_latents(latent.float()).half()
    expected = vae.postprocess(vae._decode(normalized).float())
    actual = torch.cat(list(stream(vae, latent)), dim=2)
    assert expected.shape[2] == actual.shape[2] == frames
    assert torch.equal(expected, actual)


@pytest.mark.parametrize("tokens", [3, 4, 6, 8, 11])
def test_padded_causal_tail_matches_production(tokens):
    vae = VAE()
    latent = torch.randn(1, 3, tokens, 2, 3, generator=torch.Generator().manual_seed(21))
    expected = vae.postprocess(vae._decode(vae.denormalize_latents(latent.float()).half()).float())
    actual = torch.cat(list(stream(vae, latent)), dim=2)
    assert torch.equal(expected, actual)


@pytest.mark.parametrize("clips", [7, 11, 14])
@pytest.mark.parametrize("tiles_per_clip", [1, 15, 16])
@pytest.mark.parametrize("world", [2, 3])
def test_clip_assignment_preserves_every_native_global_tile_owner(clips, tiles_per_clip, world):
    total = clips * tiles_per_clip
    base, extra = divmod(total, world)
    global_counts = [base + int(rank < extra) for rank in range(world)]
    observed = [[] for _ in range(world)]
    for clip in range(clips):
        start = clip * tiles_per_clip
        counts = stream_functions["clip_task_counts"](global_counts, start, start + tiles_per_clip)
        assert sum(counts) == tiles_per_clip
        offset = start
        for rank, count in enumerate(counts):
            observed[rank].extend(range(offset, offset + count))
            offset += count
    offset = 0
    for rank, count in enumerate(global_counts):
        assert observed[rank] == list(range(offset, offset + count))
        offset += count


def test_rank0_receives_later_clip_with_no_local_tile(monkeypatch):
    gather = stream_functions["gather_assigned_clip"]
    shape = (1, 3, 2, 2, 3)
    template = (shape, torch.float32, torch.device("cpu"))
    remote = torch.arange(2 * 36).reshape(2, *shape).float()

    def receive(operations):
        assert len(operations) == 1
        buffer, source = operations[0]
        assert source == 1
        buffer.copy_(remote)
        return [SimpleNamespace(wait=lambda: None)]

    distributed = SimpleNamespace(get_rank=lambda: 0, irecv=None, P2POp=lambda operation, buffer, source, group: (buffer, source), batch_isend_irecv=receive)
    monkeypatch.setitem(gather.__globals__, "dist", distributed)
    vae = SimpleNamespace(decode_group=None)
    actual, retained_template = gather(vae, [None, None], [0, 2], template)
    assert torch.equal(torch.stack(actual), remote)
    assert retained_template == template


"""/mnt/afs_1/charles/codes/5090/LightX2V-main/.venv_h3_runtime/bin/python -m pytest /mnt/afs_1/charles/codes/5090/LightX2V-main/experiments/h3_progressive/stage5/vae_accept/test_stream_geometry.py -q"""
