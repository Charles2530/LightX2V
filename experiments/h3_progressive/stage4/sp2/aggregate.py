"""Preserve per-head FP8 packing and attention, aggregate only wire exchanges."""

import torch


def exchange_heads(packed_heads, a2a, group, world):
    # Each existing singleton-head pack remains bit-exact. Concatenate equal
    # per-destination segments, exchange, then reconstruct the original shape.
    items = [record[0] for record in packed_heads]
    result = [[] for _ in items]
    for field in range(2):
        original = [row[field] for row in items]
        if original[0] is None:
            for dest in result:
                dest.append(None)
            continue
        shapes = [x.shape for x in original]
        slices = [x.reshape(world, -1) for x in original]
        combined = torch.stack(slices, dim=1).contiguous()
        received, _ = a2a.exchange(combined, group=group, async_op=False)
        for index, (shape, dest) in enumerate(zip(shapes, result)):
            dest.append(received[:, index].contiguous().reshape(shape))
    return [((row[0], row[1]),) for row in result]


def install():
    from lightx2v.common.ops.attn.ulysses_attn import UlyssesAttnWeight
    from lightx2v.common.ops.attn.utils.seq_p import split_main_aux_output

    @torch.compiler.disable
    def aggregated(prepost, a2a, q, k, v, aux_q, aux_k, aux_v, attention_module, seq_p_group, quant_scheme, qkv_fusion, aux_first, world_size, rank, attention_kwargs, valid_seq_len, head_group_size):
        if head_group_size != 1 or quant_scheme != "fp8":
            raise ValueError("Aggregated experiment requires singleton FP8 heads")
        heads = q.shape[1] // world_size
        local_len = q.shape[0]
        global_len = local_len * world_size
        dims = q.shape[-1]
        aux_len = 0 if aux_q is None else aux_q.shape[0]
        packs = [prepost.pack_qkv(q, k, v, world_size, quant_scheme, qkv_fusion, head_index=i) for i in range(heads)]
        exchanged = exchange_heads(packs, a2a, seq_p_group, world_size)
        outputs = []
        aux = []
        attn_packs = []
        for i, payload in enumerate(exchanged):
            aq, ak, av = prepost.unpack_qkv(payload, q, k, v, aux_q, aux_k, aux_v, rank, world_size, aux_first, head_index=i)
            result = UlyssesAttnWeight._run_attention(attention_module, aq, ak, av, attention_kwargs, valid_seq_len)
            output, local_aux = split_main_aux_output(result, global_len, aux_len, aux_first)
            if local_aux is not None:
                aux.append(local_aux.reshape(aux_len, 1, dims))
            attn_packs.append(prepost.pack_attn(output, local_len, world_size, 1, dims, quant_scheme))
        returned = exchange_heads(attn_packs, a2a, seq_p_group, world_size)
        for payload in returned:
            out = prepost.unpack_attn(payload, q.dtype, dims)
            outputs.append(out.reshape(local_len, world_size, 1, dims))
        output = torch.cat(outputs, dim=2).reshape(local_len, -1)
        aux_output = None
        if aux:
            joined = torch.cat(aux, dim=1)
            aux_output = UlyssesAttnWeight._gather_aux(joined, world_size, seq_p_group).reshape(aux_len, -1)
        return output, aux_output

    UlyssesAttnWeight._apply_head_pipeline = staticmethod(aggregated)
