"""Observe baseline activations; exact dense sampled-query attribution is replayed separately."""

import argparse
import types

from run_branches import ROOT, WORK, LightX2VPipeline, json, np, torch, write


def sample_queries(id_):
    d = np.load(WORK / "analysis" / f"{id_}_uncertainty.npz")
    stable = d["d34"].ravel() < 4
    reg = d["regions"].ravel()
    rng = np.random.default_rng(88107)
    groups = [np.flatnonzero((reg == r) & (stable == st)) for r in np.unique(reg) for st in [False, True]]
    groups = [g for g in groups if len(g)]
    selected = []
    for g in groups:
        selected.extend(rng.choice(g, min(len(g), 4096 // len(groups)), replace=False).tolist())
    remaining = np.setdiff1d(np.arange(len(reg)), np.array(selected))
    selected.extend(rng.choice(remaining, 4096 - len(selected), replace=False).tolist())
    ids = np.array(selected, dtype=np.int64)
    return ids, stable[ids], reg[ids]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ids", nargs="+", required=True)
    a = p.parse_args()
    torch.set_grad_enabled(False)
    config = json.loads((WORK / "config.json").read_text())
    items = {x["id"]: x for x in json.loads((ROOT / "experiments/h3_progressive/eval_set.json").read_text())["prompts"]}
    with LightX2VPipeline(config) as pipe:
        runner = pipe.runner
        s = runner.scheduler
        ti = runner.model.transformer_infer
        native_segment = runner.run_segment
        from lightx2v.common.ops.attn.dynamic_sparse_attn import dynamic_sparse_sage2

        native_kernel = dynamic_sparse_sage2._init_fn
        for id_ in a.ids:
            folder = WORK / id_ / "sources"
            folder.mkdir(exist_ok=True)
            ids, stable, reg = sample_queries(id_)
            np.savez_compressed(folder / "queries.npz", ids=ids, stable=stable, regions=reg)
            pack = torch.load(WORK / id_ / "dense_drafts.pt", map_location="cpu", weights_only=True)
            snap = pack["snapshots"][1]
            final = pack["snapshots"][-1]
            item = items[id_]
            req = dict(task=item["task"], prompt=item["prompt"], size=item["size"], num_frames=item["num_frames"], seed=0, return_result_tensor=True)
            req.update({k: str(ROOT / v["path"]) for k, v in item["inputs"].items()})
            captured = set()

            def kernel(q, k, v, topk_ratio, block_q, block_k, arch):
                index = getattr(ti, "block_idx", None)
                if s.step_index == 1 and q.shape[2] == s.layout.sequence_length and index in [0, 10, 20, 49] and index not in captured:
                    dest = folder / f"layer_{index}.pt"
                    qi = s.layout.video_indices[s.num_condition_video_rows :][torch.from_numpy(ids).to("cuda")]
                    # Observe the original custom-op arguments without breaking the compiled graph.
                    weights = ti.offload_manager.cuda_buffers[0].attn
                    payload = dict(
                        q=q[0, :, qi].permute(1, 0, 2).contiguous().cpu(),
                        k=k[0].permute(1, 0, 2).contiguous().cpu(),
                        v=v[0].permute(1, 0, 2).contiguous().cpu(),
                        out_weight=weights.to_out.weight.cpu().clone(),
                        out_scale=weights.to_out.weight_scale.cpu().clone(),
                        query_indices=qi.cpu(),
                        token_tags=s.layout.token_tags.cpu(),
                        video_indices=s.layout.video_indices.cpu(),
                        audio_indices=s.layout.audio_indices.cpu(),
                        text_indices=s.layout.text_indices.cpu(),
                        num_condition_video_rows=s.num_condition_video_rows,
                        geometry=pack["geometry"],
                        layer=index,
                        baseline_step=2,
                    )
                    torch.save(payload, dest)
                    captured.add(index)
                    for stale in [dest.with_name(dest.stem + "_fractions.npy"), dest.with_name(dest.stem + "_verification.json")]:
                        if stale.exists():
                            stale.unlink()
                    print("SOURCE_CAPTURED_NATIVE_KERNEL", id_, index, flush=True)
                return native_kernel(q, k, v, topk_ratio, block_q, block_k, arch)

            def segment(self, segment_idx=0):
                s.video_latents = snap["xt_video"].to("cuda").clone()
                s.audio_latents = snap["xt_audio"].to("cuda").clone()
                s.step_pre(1)
                dynamic_sparse_sage2.register_kernel("cuda", kernel)
                self.model.infer(self.inputs)
                dynamic_sparse_sage2.register_kernel("cuda", native_kernel)
                assert captured == {0, 10, 20, 49}, captured
                cv = s.num_condition_video_rows
                observed = s.video_latents[cv:] + s.video_sigmas[1] * s.video_noise_pred[cv:].float()
                expected = snap["video"][cv:].to("cuda")
                delta = observed - expected
                verification = dict(mean_abs=float(delta.abs().mean()), max_abs=float(delta.abs().max()), relative_l2=float(delta.norm() / expected.norm()), equal=torch.equal(observed, expected))
                write(folder / "native_capture_verification.json", verification)
                print("NATIVE_CAPTURE_VERIFICATION", id_, verification, flush=True)
                assert verification["relative_l2"] < 1e-5, verification
                # Output is only for verifying the activation pass; no changed trajectory is used for labels.
                torch.save(dict(video_velocity=s.video_noise_pred.cpu(), audio_velocity=s.audio_noise_pred.cpu()), folder / "step2_velocity.pt")
                s.video_latents = final["video"].to("cuda")
                s.audio_latents = final["audio"].to("cuda")
                s.step_index = 3
                return s.video_latents, s.audio_latents

            runner.run_segment = types.MethodType(segment, runner)
            result = pipe.generate(**req)
            del result
            runner.run_segment = native_segment
            write(
                folder / "method.json",
                dict(
                    query_count=4096,
                    layers=[0, 10, 20, 49],
                    query_sampling="balanced strata: region x pixel d34<4 versus >=4; remaining slots uniformly without replacement",
                    activation_trajectory="original sparse H3 baseline, dense exact attention attribution replay for sampled queries only",
                    attention_arithmetic="float32 softmax across all keys, no sparsity mask, no TF32",
                    contribution="L2 norm of sum_h alpha_ijh (v_jh @ WO_h), includes cross-head cancellation; source totals sum token norms then normalize",
                    value_source="actual FP8-baseline projected V; original low precision captured losslessly; WO dequantized by output-channel scales",
                ),
            )


if __name__ == "__main__":
    main()
