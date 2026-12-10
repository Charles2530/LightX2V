"""Limit in-flight head exchanges while preserving the Ulysses arithmetic."""

from collections import deque

import torch

from lightx2v.common.ops.attn.ulysses_attn import UlyssesAttnWeight, _HeadGroupExchange
from lightx2v.common.ops.attn.utils.seq_p import split_main_aux_output


def install(window):
    if window < 1:
        raise ValueError("Head window must be positive")

    def apply_head_pipeline(
        prepost,
        a2a,
        q,
        k,
        v,
        aux_q,
        aux_k,
        aux_v,
        attention_module,
        seq_p_group,
        quant_scheme,
        qkv_fusion,
        aux_first,
        world_size,
        rank,
        attention_kwargs,
        valid_seq_len,
        head_group_size,
    ):
        local_len, q_heads, hidden_dims = q.shape
        shard_heads = q_heads // world_size
        global_len = local_len * world_size
        aux_len = 0 if aux_q is None else aux_q.shape[0]
        if not isinstance(head_group_size, int) or not 1 <= head_group_size <= shard_heads:
            raise ValueError("Invalid head group size")
        if head_group_size != 1:
            raise ValueError("Windowed pipeline currently supports one head per group")

        def launch(begin):
            packed = prepost.pack_qkv(
                q,
                k,
                v,
                world_size,
                quant_scheme,
                qkv_fusion,
                head_index=begin,
            )
            exchanged, works = UlyssesAttnWeight._exchange_packed_async(packed, a2a, seq_p_group)
            return _HeadGroupExchange(
                size=1,
                q=q,
                k=k,
                v=v,
                aux_q=aux_q,
                aux_k=aux_k,
                aux_v=aux_v,
                head_index=begin,
                packed=packed,
                exchanged=exchanged,
                works=works,
            )

        pending = deque(launch(begin) for begin in range(min(window, shard_heads)))
        next_head = len(pending)
        attn_records = []
        local_aux_heads = []
        for _ in range(shard_heads):
            record = pending.popleft()
            UlyssesAttnWeight._wait_works(record.works)
            if next_head < shard_heads:
                pending.append(launch(next_head))
                next_head += 1

            attn_q, attn_k, attn_v = prepost.unpack_qkv(
                record.exchanged,
                record.q,
                record.k,
                record.v,
                record.aux_q,
                record.aux_k,
                record.aux_v,
                rank,
                world_size,
                aux_first,
                head_index=record.head_index,
            )
            group_attn = UlyssesAttnWeight._run_attention(attention_module, attn_q, attn_k, attn_v, attention_kwargs, valid_seq_len)
            if group_attn.shape[1] != hidden_dims:
                raise ValueError("Head output width mismatch")
            output, local_aux_attn = split_main_aux_output(group_attn, global_len, aux_len, aux_first)
            if local_aux_attn is not None:
                local_aux_heads.append(local_aux_attn.reshape(local_aux_attn.shape[0], 1, hidden_dims))
            packed_attn = prepost.pack_attn(output, local_len, world_size, 1, hidden_dims, quant_scheme)
            exchanged_attn, attn_works = UlyssesAttnWeight._exchange_packed_async(packed_attn, a2a, seq_p_group)
            attn_records.append((packed_attn, exchanged_attn, attn_works, group_attn.dtype))

        group_outputs = []
        for _, exchanged_attn, attn_works, output_dtype in attn_records:
            UlyssesAttnWeight._wait_works(attn_works)
            group_output = prepost.unpack_attn(exchanged_attn, output_dtype, hidden_dims)
            group_outputs.append(group_output.reshape(group_output.shape[0], world_size, 1, hidden_dims))
        result = torch.cat(group_outputs, dim=2).reshape(group_outputs[0].shape[0], -1)
        if local_aux_heads:
            local_aux = torch.cat(local_aux_heads, dim=1)
            aux_output = UlyssesAttnWeight._gather_aux(local_aux, world_size, seq_p_group).reshape(local_aux.shape[0], -1)
        else:
            aux_output = None
        return result, aux_output

    UlyssesAttnWeight._apply_head_pipeline = staticmethod(apply_head_pipeline)
