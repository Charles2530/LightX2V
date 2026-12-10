# MiniMax-H3 RTX 5090 runtime

This directory is the local dependency record for the H3 experiments. The
runtime used for the measured CUDA 13.0 runs is `.venv_h3_runtime` in the
repository root. `requirements-cu130-lock.txt` records the exact package set;
`tools/h3_5090/run_formal.sh` always uses that local interpreter and never
falls back to a user Conda environment.

The environment is offline-first (`HF_HUB_OFFLINE=1` and
`TRANSFORMERS_OFFLINE=1`). Model checkpoints remain in the shared model store;
code, configs, the Python runtime, and experiment outputs remain under this
project/experiment tree.
