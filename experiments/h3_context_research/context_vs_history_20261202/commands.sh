# Root: /mnt/afs_1/charles/codes/5090/LightX2V-main; all72sourcebranches reused.
# Training and replay prep (causal_v2):
OMP_NUM_THREADS=8 .venv_h3_runtime/bin/python /mnt/afs_1/charles/experiments/context_vs_history_20261202/causal_v2/offline.py
OMP_NUM_THREADS=4 .venv_h3_runtime/bin/python /mnt/afs_1/charles/experiments/context_vs_history_20261202/causal_v2/paired_analysis.py
OMP_NUM_THREADS=4 .venv_h3_runtime/bin/python /mnt/afs_1/charles/experiments/context_vs_history_20261202/causal_v2/calibration_sensitivity.py
# T04 primary paired timing is causal_v2/online/T04_TEXT. I02/F01 use pre-generation-reference-aligned requests.
# Running existing results is idempotent; use --force-warmup when resuming inference in a new process.
bash /mnt/afs_1/charles/experiments/context_vs_history_20261202/causal_v2/aligned_reference/finish_alignment.sh
# Final evaluation and read-only integrity checks:
bash /mnt/afs_1/charles/experiments/context_vs_history_20261202/final/finalize.sh
