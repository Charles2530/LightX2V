# H3 projective solver P0 study

This entry point compares native Euler (A), physical AB2 (A2), SI + Pure Last
(Last), its shared-history physical terminal fork (PhysLast), weight-only
SI + Pure Last (W), and CAB-2 (CAB). All use native video/audio shifts 12/3 and
the same number of model evaluations.

The core projective recurrence is in the separately installed DynaShift package.
The runner only adapts H3's clean-directed velocity, modality slices and native
sigma tables. Each request has independent histories. Normal production
inference and the conditioning-based DynaShift plugin retain their behavior.

## Environment and inputs

Use the repository environment with editable DynaShift installed. The experiment
uses original Base FL2AV weights and online AdaLN, with BF16, torch SDPA,
no CFG, 576 x 320, 56 frames, 24 fps and 32 kHz stereo audio.

The study reuses external artifacts under extra_tools/shift/results. These
artifacts contain the 16 prompts with seeds 722001 through 722016 and their
recorded condition features, same-noise endpoints, original decoded clips and
metric features. They are required inputs and are kept on AFS.

| Directory | Required artifacts |
| --- | --- |
| h3_29 | online.json and verified CLIP/CLAP models |
| h3_minimax_1229/extension | features, latent, budget manifests, original clips, metric CSV and NPZ |
| h3_projective_1229 | original 8/14-step baseline artifacts |
| h3_pure_1229 | Last and eight-step PhysLast artifacts |

CLIP/CLAP require the same Transformers installation as the earlier study.
FFmpeg and OpenCV decode and inspect original MP4s. The algorithm package only
requires PyTorch. The CAB comparison also requires Diffusers.

## Run

From the repository root, activate the prepared environment and use the same
two idle H100s throughout. The launcher checks each selected GPU and applies
a 3,500-second timeout to every process.

~~~bash
export PATH=$PWD/.venv/bin:$PATH
python -m pip install -e ./DynaShift --no-deps
# Load the existing network proxy before the one-time CAB source download.
if [ -z "$https_proxy" ]; then source ~/initial/bootstrap/proxy.sh; fi
bash extra_tools/shift/bench/p0/reproduce.sh
~~~

The default devices are 0 and 1. The launch and pair scripts show the individual
commands for other idle devices. Each run gets a new timestamped result folder,
or uses IDENTIFY_ROOT when supplied. On an interrupted generation, completed
trajectory keys in run0.jsonl and run1.jsonl are skipped. Logs and outputs from
the interrupted attempt should be retained when restarting a stage.

The initial pilot runs one W trajectory and one CAB trajectory at eight steps.
Phase 1 completes W and CAB at 8/14 steps. Phase 2 runs A, A2, Last, W and CAB
at 4/6/10/12 steps, branching PhysLast from the Last history without evaluating
the network again. Decode and score use both VAEs and cached metric models.
The last stage checks fixed AdaLN against already recorded online endpoints.

## CAB protocol

The optional baseline downloads the upstream scheduler at commit
941180a3fa257aa3bc8bbb9096125fa488006e5d, verifies its SHA256, and loads it into
the Diffusers package namespace. It is stored in the run's sources directory.
The upstream implementation is not vendored into this repository.

The correction weight is the paper's HunyuanVideo value and code default 0.9,
held fixed across all H3 samples and budgets. H3 velocities are negated before
calling the official Flow prediction update. The first two official updates
are physical Euler and fixed-coefficient AB2, respectively. Later updates use
noise-to-signal coordinates and the independent two-history correction.

Pass all N+1 native nodes, including terminal zero, to the official
set_timesteps method. Its removal of the final input node followed by appending
zero then preserves the native grid exactly and uses exactly N model calls.
This is the matched-grid protocol. The paper's default grid merging and
model-specific tuning are not part of this experiment. The complete formulas
and source references are in cab-protocol.txt.

## Outputs and checks

- samples.csv contains one row per logical method, step budget and seed.
  The 14-step PhysLast rows reference the exact same original endpoints as Last,
  because the terminal Pure gauge is already one.
- summary*.csv contains all requested metrics. Error aggregates are geometric
  means. Decoded metrics and sharpness use arithmetic means.
- paired.csv contains full-vs-A2/PhysLast/W/CAB effects, paired 20,000-resample
  bootstrap intervals, strict wins, ties and medians.
- nfe.csv identifies source artifacts, reuse and branch trajectories.
  trajectories.csv deduplicates newly executed trajectories for actual NFE.
- Video error bands use the 2 x 2 spatial blocks already present in H3 packing.
  The block mean is an orthogonal projection and the residual is its complement.
  Their MSE contributions sum exactly to full video MSE. No cutoff is fitted.
- Cache consistency records are separate from quality and runtime metrics.
  This study does not measure an end-to-end speedup.

The 16-prompt panel has been reused across solver studies, with one seed per
prompt. Paired intervals describe this panel, and do not establish generalization
to fresh prompts or seeds. No multiplicity correction is applied.

## Additional analysis

~~~bash
# Reuse the environment variables set in reproduce.sh, and select an existing run.
python extra_tools/shift/bench/p0/analysis.py
python extra_tools/shift/bench/p0/band_check.py
python extra_tools/shift/bench/p0/tables.py
# Choose two or three examples after inspecting the per-sample scores.
python extra_tools/shift/bench/p0/reels.py 722003:6 722007:8 722010:6
~~~

Each reel follows A / A2 / W / CAB / Last / 200 Ref. It preserves 56 frames per
clip and stereo audio. Reels include a shared 2 dB attenuation for encoding
headroom. All quality metrics are computed on the original clips.

The full recurrence and its coordinate form are identical in real arithmetic.
Earlier 8/14-step Last artifacts use the coordinate form. New 4/6/10/12-step
Last runs use FP32 residual recurrence with scalar coefficients computed from
the rounded native sigma nodes. Random trajectory checks cover both forms.
Absolute differences from rearranging floating-point arithmetic can remain.

The prompt text and seeds are included in prompts.json. The cached encoder
features, exact original noise hashes, 200-step reference endpoints and metric
features remain external inputs. A new machine needs those artifacts to replay
this exact study. Re-encoding and regenerating references creates a new study
and should be recorded separately.

The reported fixed-cache comparison reuses the exact original coordinate-form
Last update to match the recorded online artifacts. It uses two prompts at
8 and 14 steps and compares latent tensors before VAE decoding. The new full
recurrence is checked independently against the coordinate form in unit.py.
