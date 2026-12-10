"""One real block input, explicitly outside formal request measurements."""

import json
from pathlib import Path

import torch


def capture_first_block(runner, path):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    infer = runner.model.transformer_infer
    original = infer.run_block
    state = {"saved": False, "projection_inputs": {}}

    def wrapped(block_idx, block, hidden_states, pre_infer_out):
        if block_idx not in state["projection_inputs"]:
            modulation = infer._get_cached_adaln(block_idx) if infer.use_adaln_cache else infer._compute_adaln_table(block, pre_infer_out)
            shift, scale = modulation.chunk(6, dim=-1)[:2]
            indices = pre_infer_out.adaln_indices[:16]
            # Tiny samples of the actual normalized/modulated activation,
            # captured only on this dedicated non-timing request.
            normalized = block.norm1.apply(hidden_states[:16])
            value = normalized * (1 + scale.index_select(0, indices)) + shift.index_select(0, indices)
            state["projection_inputs"][block_idx] = value.detach().cpu()
        if block_idx == 0 and not state["saved"]:
            if pre_infer_out.sequence_parallel_state is not None:
                raise ValueError("Capture a real unsharded SP1 input")
            modulation = infer._get_cached_adaln(0) if infer.use_adaln_cache else infer._compute_adaln_table(block, pre_infer_out)
            data = {
                "hidden_states": hidden_states.detach().cpu(),
                "modulation": modulation.detach().cpu(),
                "adaln_indices": pre_infer_out.adaln_indices.detach().cpu(),
                "rotary_emb": tuple(x.detach().cpu() for x in pre_infer_out.rotary_emb),
            }
            data["layout"] = {name: getattr(runner.scheduler.layout, name).detach().cpu() for name in ["position_ids", "token_tags", "video_indices", "audio_indices", "text_indices"]}
            data["video_latents"] = runner.scheduler.video_latents.detach().cpu()
            data["audio_latents"] = runner.scheduler.audio_latents.detach().cpu()
            data["prompt_embeds"] = runner.inputs["text_encoder_output"]["prompt_embeds"].detach().cpu()
            data["unique_timesteps"] = runner.scheduler.unique_timesteps.detach().cpu()
            data["timestep_indices"] = pre_infer_out.timestep_indices.detach().cpu()
            data["num_frames"] = int(runner.scheduler.num_frames)
            data["num_condition_video_rows"] = int(runner.scheduler.layout.num_condition_video_rows)
            data["num_condition_audio_rows"] = int(runner.scheduler.layout.num_condition_audio_rows)
            if infer.use_adaln_cache:
                data["all_modulations"] = [infer._get_cached_adaln(index).detach().cpu() for index in range(int(runner.config.get("num_layers", 50)))]
                data["norm_out_modulation"] = pre_infer_out.norm_out_modulation.detach().cpu()
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(data, path)
            metadata = {
                "source": "real SP1 MiniMax-H3 run_block input",
                "block_idx": 0,
                "step_index": int(runner.scheduler.step_index),
                "shape": list(hidden_states.shape),
                "formal_request_timing": False,
            }
            path.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
            state["saved"] = True
        return original(block_idx, block, hidden_states, pre_infer_out)

    infer.run_block = wrapped

    def detach():
        infer.run_block = original
        if not state["saved"]:
            raise RuntimeError("No block input was captured")
        if len(state["projection_inputs"]) != int(runner.config.get("num_layers", 50)):
            raise RuntimeError("Projection input capture did not cover every transformer layer")
        torch.save(state["projection_inputs"], path.with_name(path.stem + "_projection_inputs.pt"))

    return detach
