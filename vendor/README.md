# Local CUDA 13.0 runtime extensions

These directories are runtime artifacts used by `run_h3_extreme.sh`:

- `sparge_attn_cu130_current_stream`: the current-stream Sage2 extension.
- `lxk_clean`: the SM120 FP8-F16 GEMM package and its compiled extension.

They are built for the current machine's Python/CUDA ABI (CUDA 13.0 and the
RTX 5090), so they are intentionally kept beside the experiment script rather
than referenced from `/tmp`. Rebuild or replace them if the Python, PyTorch,
CUDA, or GPU architecture changes.
