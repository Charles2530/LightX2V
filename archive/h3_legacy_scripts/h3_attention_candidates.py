"""Training-free attention candidates; upstream SVG-EAR functions are reused."""

import torch


class SVGEAR:
    def __init__(self, q_clusters=128, k_clusters=512, init_iters=10, step_iters=2, top_p=0.9):
        self.q_clusters = q_clusters
        self.k_clusters = k_clusters
        self.init_iters = init_iters
        self.step_iters = step_iters
        self.top_p = top_p
        self.reset()

    def reset(self):
        self.q_centroids = None
        self.k_centroids = None
        self.last_density = None

    @torch.inference_mode()
    def __call__(self, q, k, v, force_dense=False):
        from svg.kernels.triton.permute import apply_inverse_permutation_triton, permute_tensor_by_labels_triton
        from svg.kmeans_utils import batch_kmeans_Euclid, density_calculation, dynamic_block_sparse_prune_fwd_flashinfer, identify_dynamic_map_estimated, scatter_mean_fused

        b, h, n, d = q.shape
        assert q.shape == k.shape == v.shape and b == 1
        qc, kc = min(self.q_clusters, n), min(self.k_clusters, n)
        iterations = self.init_iters if self.q_centroids is None else self.step_iters
        qlabels, qcent, qsize, _ = batch_kmeans_Euclid(q.reshape(b * h, n, d), qc, max_iters=iterations, init_centroids=self.q_centroids)
        klabels, kcent, ksize, _ = batch_kmeans_Euclid(k.reshape(b * h, n, d), kc, max_iters=iterations, init_centroids=self.k_centroids)
        self.q_centroids, self.k_centroids = qcent, kcent
        qsize, ksize = qsize.reshape(b, h, qc), ksize.reshape(b, h, kc)
        qp, qidx = permute_tensor_by_labels_triton(q, qlabels, dim=2)
        kp, kidx = permute_tensor_by_labels_triton(k, klabels, dim=2)
        vp, _ = permute_tensor_by_labels_triton(v, klabels, dim=2, sorted_indices=kidx)
        qcents, kcents = qcent.reshape(b, h, qc, d), kcent.reshape(b, h, kc, d)
        vcents = scatter_mean_fused(vp, ksize).reshape(b, h, kc, d)
        if force_dense:
            mask = torch.ones((b, h, qc, kc), device=q.device, dtype=torch.bool)
        else:
            mask = identify_dynamic_map_estimated(qp, kp, vp, qsize, ksize, qcents, kcents, vcents, top_p=self.top_p, gamma=1.0, min_kc_ratio=0.05).contiguous()
        self.last_density = density_calculation(mask, qsize, ksize).detach()
        op = dynamic_block_sparse_prune_fwd_flashinfer(qp, kp, vp, kcents, vcents, mask, qsize, ksize, is_cpu=False)
        return apply_inverse_permutation_triton(op, qidx, dim=2)


def sage2_sparse(q, k, v, sparsity):
    from lightx2v.common.ops.attn.dynamic_sparse_attn import dynamic_sparse_sage2

    return dynamic_sparse_sage2(q, k, v, 1 - sparsity, 128, 64, "sm120")


def sage3_dense(q, k, v):
    from sageattn3 import sageattn3_blackwell

    # Upstream subtracts K mean in-place. Preserve shared benchmark inputs;
    # include this necessary defensive copy in the measured time.
    return sageattn3_blackwell(q, k.clone(), v, is_causal=False)
