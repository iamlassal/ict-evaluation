# Event-camera handover benchmark

A small evaluation suite for Qwen3-VL, SmolVLM2, and InternVL3: zero-shot classification,
visual few-shot demonstrations, three fixed prompts, uniform frame sampling,
and multiclass/binary metrics. The dataset is a read-only input.

## TOML commands and optional generated splits

From the repository root in the existing Python environment:

```bash
PYTHONPATH=src python -m evaluation.evaluate --config configs/classification/default.toml
PYTHONPATH=src python -m evaluation.train --config configs/lora/smoke.toml
PYTHONPATH=src python -m evaluation.reasoning reasoning.toml
PYTHONPATH=src python -m evaluation.vqa vqa.toml
PYTHONPATH=src python -m evaluation.vqa temporal.toml
```

Edit the commented files before running. Classification and LoRA TOML keys use
the CLI option names with underscores; omitted options keep CLI defaults.
Explicit CLI values override TOML values. LoRA requires exactly one true action
(`check_environment`, `smoke_test`, or `train`); change the file's action before
switching actions. Full training retains the existing fixed methodology and GPU
restriction. All old CLI commands still work. Paths remain relative to the
working directory. Reasoning/VQA keep their existing root configuration paths
for compatibility; VQA/temporal still require reviewed annotations and definitions.

Every experiment accepts the same optional settings:

```toml
split_mode = "predefined"        # Default: existing splits/*.txt, unchanged.
split_ratios = [0.7, 0.15, 0.15]  # Train/val/test; used only in generated mode.
split_seed = 42                  # Independent of generation/training seeds.
```

Set `split_mode = "generated"` explicitly to split all numeric trial directories
under `dataset/trials/`, including trials absent from the predefined files.
Ratios must be finite, nonnegative and sum to one; the seed is an integer from
0 through 4294967295. Generation reads labels only, stratifies jointly by handover
direction and outcome, and keeps each known `label.json` `participant_id` wholly
in one split. Missing participant IDs are treated as individual trials; participant
isolation cannot be guaranteed for those recordings. IDs are never inferred from
filenames or source paths.

A seeded greedy assignment balances stratum counts and split sizes, placing
larger participant groups first. Ratios and stratification are approximate when
groups are indivisible or strata are rare; a rare class may be absent from a split.
Each positive-ratio split receives at least one group, or generation fails if
there are too few groups. Zero-ratio splits are empty. Use identical split settings
and dataset labels across experiments. Frame counts, limits, model choice,
few-shot selection and batching do not affect membership.

Each run's `config.json` saves the split settings and exact `splits` trial-ID lists
(all three in generated mode), independently of the evaluated subset. The TOML
source is also saved. Generated lists are sorted by trial ID. Nothing writes or
replaces dataset split files. Predefined training still never opens test data;
generated splitting deliberately reads the whole cohort's labels to establish
membership, while training and model selection use train/val recordings only.
VQA trial IDs and annotation split fields must match the chosen membership;
annotations are never relabeled automatically.

**Verification status (Stage 10, 2026-12-08):** Existing university Coder
artifacts confirm real validation inference for all three models and the
SmolVLM2 adapter, plus verified LoRA training. These artifacts were inspected
this session; inference, training, and tests were not unnecessarily repeated.
Historical stage reports below retain their original scope.

On Coder workspace `scarlet-antelope-61`, under `/home/coder/ICT`,
`results/verification/20261129T200119Z-0cu6dtv6/report.json` records
`host_verified: true`: 174 tests passed without errors or skips, and nine
inference configurations completed. The zero-shot checks each used two frames
from validation trial `000201` (expected `no_grasp`):

| Model | Prediction | Resolved base revision |
| --- | --- | --- |
| Qwen3-VL | `success` | `89644892e4d85e24eaac8bacfd4f463576704203` |
| SmolVLM2 | `drop` | `be92141c8d0ceb98596a923c308ac2bbb4a7c466` |
| InternVL3 | `success` | `cb57a075cb75a2e6d1b668b128d48bb00ae321d2` |
| SmolVLM2 epoch-1 adapter | `drop` | `be92141c8d0ceb98596a923c308ac2bbb4a7c466` |

Each check retains its `config.json` and `predictions.csv`, including raw
responses, positive inference timings, and GPU allocations. This establishes
execution, not accuracy. The recorded environment used Python 3.12.3,
PyTorch 2.9.1+rocm6.4, Transformers 4.57.1, and a gfx90a GPU. Host Git revision
was unavailable, so these results certify the saved run, not an exact local
source revision.

`checkpoints/smolvlm2_lora_stage9/config.json` records completed training with
`first_backward_verified`, `frozen_vision_forward_verified`,
`first_adapter_update_verified`, and `reload_verified` all true.
`best.json` selects `epoch-1/adapter`; no further training smoke run is needed.

**Dataset provenance:** The researcher confirmed on 2026-12-08 that these are
temporary recordings from an event camera attached to different models of
robotic arms. They are not the proposed new humanoid dataset. Exact arm models
and per-recording platform attribution remain unspecified; the proposal's
humanoid dataset deliverable is not complete. Participant/session isolation
also remains unverified. See [PROGRESS.md](PROGRESS.md) for the handover.

## Reasoning-assisted classification (Stage 11)

Edit the commented [reasoning.toml](reasoning.toml), then run one configuration:

```bash
PYTHONPATH=src python -m evaluation.reasoning
# Or select a separate TOML file:
PYTHONPATH=src python -m evaluation.reasoning path/to/experiment.toml
```

Paths in the TOML are relative to the working directory, or absolute. The
example uses the cached SmolVLM2 revision, 16 chronological frames, a 192-token
generation budget, and the first validation trial. When changing models, also
change `revision` to that model's checkpoint commit (verified commits above).
Set `adapter` to a compatible saved SmolVLM2 adapter, or leave it empty.

The `reasoning` prompt requests a few chronological observations and a brief
evidence-based explanation, allowing uncertainty, followed by `OUTCOME: <label>`.
Only a single, valid, final outcome line is accepted. Missing, conflicting,
duplicate, or malformed outcome lines count as invalid; raw responses are
always retained. Both handover directions use their own valid labels.

For matched comparisons, run separate TOMLs with `prompt` set to `reasoning`,
`minimal` (direct classification), and `observation-guided`, holding the dataset,
split, limit, frames, resolved revision, adapter, seed, and generation budget
fixed. Existing prompts and strict single-label normalization are unchanged;
the old evaluation CLI still defaults to 16 generation tokens. The new budget
also participates in the context-limit check; inputs are never truncated.

Each invocation creates a new directory below `output` with `predictions.csv`,
`metrics.json`, and `config.json`. These preserve the TOML, exact prompts,
resolved model/adapter identity, generation settings, raw answers, source frame
indices and timestamps, and model input audits. Metrics reuse the existing
classification scorer, including invalid answers in its denominator. This
compares classification behavior; it does not score explanation correctness.
Validation development reads train/validation only, without test-set inference.

The 2026-12-08 Coder smoke comparison completed 12 predictions on validation
trial `000201` (expected `no_grasp`), using 16 frames and 192 generation tokens:

| Model | Direct | Observation-guided | Reasoning |
| --- | --- | --- | --- |
| Qwen3-VL | `success` | `success` | `success` |
| SmolVLM2 | `success` | `success` | invalid |
| InternVL3 | `success` | `success` | `success` |
| SmolVLM2 epoch-1 adapter | `drop` | `drop` | invalid |

Both SmolVLM2 reasoning responses placed `OUTCOME: drop` before their explanation;
they were preserved and scored invalid, without retries. All four reasoning
responses contain explanatory text, but its correctness has not been evaluated.
One trial establishes execution only; all 12 predictions were incorrect.
The 50 focused tests passed locally and on Coder. Saved metrics, matching
frame hashes/timestamps and within-model settings, and deployed source hashes
were checked. Artifacts are copied locally under
`results/reasoning/stage11-20261208/` (including `comparison.json`), with original
runs under `/home/coder/ICT/results/reasoning/stage11-20261208/` on Coder.
The executed source is isolated at `/home/coder/ICT/stage11-20261208/`.

## Manual semantic and temporal annotations (Stage 12)

See [annotations/README.md](annotations/README.md) for the draft JSON fields,
permitted statuses, illustrative example, and researcher agreement still needed.
Edit [annotation_templates.toml](annotation_templates.toml), then generate empty
templates for explicitly selected recordings:

```bash
PYTHONPATH=src python -m evaluation.annotation_templates annotation_templates.toml
```

Annotations stay outside the read-only dataset. Each recording gets an editable
JSON file and a CSV lookup of original frame indices and metadata-derived times.
No outcome labels or predictions are read; existing annotations are never
overwritten. Definitions and a human-annotated validation pilot remain pending;
the Stage 13 runner below requires researcher provenance before evaluation.

## Semantic and temporal VQA (Stage 13)

Edit the commented [vqa.toml](vqa.toml) with the approved definitions reference,
phase labels, annotation directory and explicit validation trial IDs, then run:

```bash
PYTHONPATH=src python -m evaluation.vqa vqa.toml
PYTHONPATH=src:tests python -m unittest test_vqa -v
```

The default config intentionally stops while definitions are pending. The
[annotation notes](annotations/README.md#stage-13-reader-contract) describe the
optional checkpoint fields. Questions run individually through the existing
predictors. Phase/readiness use only uniformly sampled prefixes through their
checkpoints, with original indices/times; insufficient frames fail explicitly.

Each run saves configuration/model identity, annotation snapshots, prompts,
raw responses, expected answers, checkpoint IDs, frame provenance and
per-question metrics. Accuracy includes all known applicable categorical
targets; uncertain and invalid model answers count as incorrect. Missing and
inapplicable targets are counted separately and excluded from accuracy.
Explanations remain unscored until researchers fill `manual_scores.csv` using
`explanation_rubric.json` and the saved evidence; no automatic judge is used.

Compare pretrained models and the existing SmolVLM2 classification adapter by
running separate configurations with identical trials, checkpoints, phase labels,
frame counts, seeds and generation budgets. No VQA training is added. Tests use
synthetic annotations and mocked inference; real VQA results remain pending.

## Temporal controls and next actions (Stage 14)

Use [temporal.toml](temporal.toml) with the same VQA runner:

```bash
PYTHONPATH=src python -m evaluation.vqa temporal.toml
PYTHONPATH=src:tests python -m unittest test_temporal test_vqa -v
```

Initially supports SmolVLM2, pretrained or with its classification adapter.
Run one configuration per condition: `chronological`, `shuffled`, `reversed`,
`text-only`. Keep all other settings and annotation files fixed. The visual
conditions share prompts, sampled content/count and presentation timestamps.
Shuffling is deterministic per seed, trial and prefix endpoint; a random
permutation may occasionally be identity. Source chronology is checked before
permuting pixels. Saved source indices/times and their presentation positions
make the transformation explicit, including processor frame hashes. Presented
timestamps are fixed slots, not the source times of shuffled/reversed pixels.
Text-only sends no frames, visual placeholders, source times or annotation hints.

Phase/readiness/action questions use only annotated prefixes, inclusive of the
checkpoint. No future duration, phase target, safety label, evidence note or
action target reaches inference. Original-event targets remain unchanged for
all controls; corrupted sequences are not physically plausible handovers, and
lower accuracy does not prove genuine temporal reasoning.

Next-action scoring requires a researcher policy reference, agreed action
vocabulary and per-checkpoint acceptable actions; multiple answers are allowed.
The policy must cover direction/phase and be applied by researchers to the
checkpoint, not inferred from outcomes. See the [annotation contract](annotations/README.md).
Missing policies/checkpoints are skipped and reported; missing targets remain
unscored. Unsafe release counts require explicit researcher safety annotations;
unknown safety is reported separately. No robot controller or policy is supplied.

For a bounded real-model execution check with synthetic data and synthetic
targets only, using the existing cached model/environment:

```bash
PYTHONPATH=src:tests python tests/smoke_temporal.py results/temporal/new-synthetic-smoke
```

This saves fixtures and 12 predictions (three questions × four conditions),
loads one model once, and does not establish real-world accuracy or safety.

## Verify on the university Coder host

1. Upload the changed `src/`, `tests/`, `pyproject.toml`, and README into the
   existing checkout. Preserve `dataset/`, checkpoint caches, adapters, and prior
   `results/`. If transferring through Git, record the deployed commit. If Git
   metadata is unavailable, the report explicitly says so.
2. Open a Coder terminal in that checkout and activate the **existing working
   Python environment**. Do not copy the local venv or replace the ROCm PyTorch
   installation with the CPU/NVIDIA examples below. No package installation or
   upgrade is performed by verification.
3. Run the command below. `dataset` must refer to the complete host dataset;
   absolute paths also work. The direct-file command uses the uploaded `src/`
   and `tests/` without requiring a new editable installation.

```bash
python src/evaluation/verify.py --dataset dataset --device cuda
```

The default `--mode cached` uses `--local-files-only` and Hugging Face offline
environment flags. All three real checkpoints and their processor/tokenizer
files must already be cached. A missing checkpoint fails verification. To
explicitly permit downloads for this invocation, use:

```bash
python src/evaluation/verify.py --dataset dataset --device cuda --mode allow-downloads
```

This mode permits downloads but respects any offline flags already set in the
host shell. Checkpoint IDs are the suite's existing Qwen3-VL-2B, SmolVLM2-2.2B,
and InternVL3-2B-hf checkpoints; resolved revisions are saved in their configs.

Verification checks Python >=3.12 and the declared runtime versions, including
PEFT and Accelerate, then checks ROCm availability, GPU name, and free/total
memory. It validates all real dataset splits, labels, metadata, JPEGs, and split
integrity using the existing validator. Reading test data for integrity checks
does **not** run test-set inference. It runs the existing unittest suite, including
native processor and tiny synthetic CPU training tests, offline. Any unit-test
failure, import error, or skipped test prevents host certification and blocks
checkpoint execution until the prerequisite issue is resolved.

Each model then executes one zero-shot and one visual one-shot configuration,
using the first validation recording, two uniformly selected target frames, and
two frames from one training demonstration. Each configuration runs in a fresh
process. The verifier checks the saved source-frame hashes and timestamps,
video/token audits, valid direction-specific classification output, positive
inference timings, and measured peak GPU allocation. It uses the existing model
adapters, prompts, sampling, generation, and evaluator without changing them.
Incorrect but valid labels are allowed: **this verifies infrastructure, not
scientific model accuracy**. Invalid generated answers fail the output check;
they are preserved for diagnosis and are not retried with changed prompts.

To also verify an **existing SmolVLM2 adapter**, supply its directory containing
`training_metadata.json`, `adapter_config.json`, and `adapter_model.safetensors`:

```bash
python src/evaluation/verify.py --dataset dataset --device cuda --adapter /absolute/path/to/adapter
```

This adds adapter zero-shot validation and adapter one-shot validation/train
checks, each with one target. The adapter evaluator loads only train/validation;
it does not open the test split. Training demonstrations exclude the target ID.
The dataset must have another eligible training recording of that direction.
Regression tests cover both the omitted-test-split case and held-out provenance.
The adapter's recorded immutable base revision is reused.

Real LoRA training is **off by default**. Only an explicit request invokes the
existing bounded smoke test (at most two optimizer updates, normally nine train
recordings, and two validation recordings, one per direction):

```bash
python src/evaluation/verify.py --dataset dataset --device cuda --training-smoke
```

This retains the existing training settings, validates gradients/updates, saves
an adapter, and checks reload predictions. It never invokes `--train` or final
test-set evaluation. Optional adapter/training checks become required when
requested. A requested smoke test still needs the existing 16-frame training
inputs; the standalone inference checks use two frames.

Every invocation creates a unique directory under `results/verification/`
(override its parent with `--output-root`). It contains `report.json`,
`summary.txt`, per-check logs, `unit-tests.json`, and each evaluation's ordinary
config, predictions, and metrics. The report includes Git revision/dirty state
when available, package/ROCm versions, GPU memory, dataset validation, limitations,
and passed/failed/skipped statuses with failure messages and artifact paths.
Counts distinguish unique target recordings, unique visual recordings including
demonstrations, completed predictions, and checkpoint executions (evaluation
invocations with at least one completed prediction). Partial/failed runs retain
their completed prediction counts; smoke-training recording counts are separate.
These are not counts of all training/loss forward passes.

Exit status **0** and `host_verified: true` require every required check to pass.
Failed or skipped required checks return **1**. `--preflight-only` omits real
checkpoint execution and always returns nonzero; `--device cpu` cannot certify
the ROCm host. Nothing installs dependencies, edits the dataset, overwrites old
experiment results, or deletes logs. Diagnose the preserved logs, fix the host
inputs/environment if needed, and rerun into a new directory.

The correctness fixes affect new runs only: adapter few-shot selection tolerates
an intentionally unloaded test split while enforcing loaded split provenance;
`improved_over_base` now requires a higher mean direction macro-F1. Lower loss
still breaks checkpoint-selection ties, but alone is not classification gain.
Historical result files have not been rewritten.

Known limitations remain:

- Participant/session isolation remains unverified. The validator rejects
  overlap among known participant IDs; missing IDs and session identity still
  prevent a general isolation claim.
- Different VLM processors expose different temporal information: Qwen uses
  paired-frame timestamps, Smol uses whole seconds, and InternVL frame ordinals.
- All-frame mode may exceed context limits. Passing this bounded check does not
  establish that longer videos or larger few-shot configurations fit.
- Training-time memory and standalone inference memory are not directly comparable.

Local regression checks need no real dataset or GPU. With only the lightweight
project modules importable, run the dependency-free subset:

```bash
PYTHONPATH=src:tests python -m unittest test_evaluate test_few_shot test_metrics test_models test_performance test_prompts test_internvl3.InternVLContractTests test_training.TrainingContracts test_verify -v
```

On the complete host, the verifier runs full discovery. Local full discovery may
fail on missing dependencies or skip native tests; such a result is not host
verification. All dataset tests construct temporary synthetic fixtures.

For this change, the available Python 3.13.18 fallback passed all 124 tests in
the dependency-free subset. Full discovery recorded 124 passes, 23 skips, and
one dataset-module import error (missing Pillow). Python 3.12 syntax checks
passed. A local diagnostic invocation returned exit status 1, saved a failed
report, and counted zero real checkpoint executions. No real inference or LoRA
training was launched; successful host verification remains pending on Coder.

## Environment

On x86_64 NixOS, from the repository root:

```bash
nix develop
python -m pip install -e .
python -m pip check
python -m unittest discover -s tests -v
```

The minimal flake provides Python 3.12 and the C++ runtime required by binary
wheels. Its shell hook creates and activates `.venv`; it never reinstalls
packages. Dependencies are declared in `pyproject.toml` and installed with pip.
The shell uses PyTorch's CPU wheel index, without bundling CUDA or ROCm into Nix.
Keep the generated `flake.lock` in version control; it could not be generated
in this restricted workspace. `.venv`, results, and generated files are ignored.

PyTorch 2.9.1 and torchvision 0.24.1 supply inference and video tensor transforms;
Transformers is pinned to 4.57.1 because the adapters use its versioned video APIs.
NumPy supplies sampling, Pillow reads JPEGs, and num2words supplies Smol's video
prompt formatting. No video decoder is needed for the pre-existing JPEG frames.

For an explicit CPU installation in a fresh, activated Python 3.12 venv:

```bash
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e .
```

On a separate NVIDIA Linux host, use that host's driver-compatible PyTorch wheel.
For example, **only if CUDA 12.6 is compatible with its driver**:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
env -u PIP_EXTRA_INDEX_URL python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu126
env -u PIP_EXTRA_INDEX_URL python -m pip install -e .
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
```

These wheel pairs follow the [official PyTorch installation matrix](https://pytorch.org/get-started/previous-versions/#v291).
Do not copy the local venv to the GPU host. An existing CPU wheel satisfies the
same version pin, so use separate environments for different backends. A NixOS
GPU host also needs its own driver integration; this CPU flake does not supply it.

For the university AMD Instinct MI210 host, preserve the existing ROCm-enabled
PyTorch installation. Use `--device cuda` (or `auto`): PyTorch exposes ROCm
through `torch.cuda`. The fresh CPU/NVIDIA installation examples above are not
instructions to replace that working environment. Stage 6 adds no dependencies
and makes no changes to the flake, PyTorch, ROCm, or Transformers versions.

## Dataset and labels

```text
dataset/
  splits/{train,val,test}.txt
  trials/000001/
    label.json
    video_info.txt
    events_visualization/frame_000000.jpg
    events_visualization/frame_000001.jpg
    ...
```

Split files contain numeric trial IDs, preserved as strings and evaluated in
file order. `label.json` supplies `task` and integer `outcome`. `video_info.txt`
must supply positive `fps_used`; `frame_interval_us`, when present, must agree
with FPS. No timestamps or FPS are invented.

| Outcome | robot to human handover | human to robot handover |
|---|---|---|
| 0 | success | success |
| 1 | no_approach | no_approach |
| 2 | no_grasp | no_release |
| 3 | drop | drop |

The Dataset validates all three splits, duplicate/overlapping IDs, directories,
labels, metadata, readable frames, and required frame counts before model loading.
Frame indices must be contiguous from zero; missing files are errors. Known
`participant_id` values must not overlap between splits. Missing participant IDs
make participant separation unverified. No inconsistency is automatically repaired.

Sampling is `numpy.linspace(0, N-1, K, dtype=int64)`, with chronological indices
and both endpoints for K >= 2. K=1 selects frame zero; K>N fails. Samples retain
PIL frames, original indices, FPS, total frame count, and timestamps `index/FPS`.
`--frames all` uses `numpy.arange(N, dtype=int64)` and loads every frame, with
the original timeline and a per-recording length. The default remains 16.
Few-shot validation allows different training and target frame requirements.

**Earlier dataset snapshot:** 199 train, 25 validation, and 25 test IDs had
no duplicate IDs, cross-split overlap, or missing directories. However, all 252
trial directories lacked both label and video metadata; 245 contained no frame JPEGs,
and 29 JPEGs were empty. Three directories were unreferenced. That copy could not
run real-data evaluation or a baseline until its missing inputs became available.
Participant separation could not be established. The dataset was not modified.
The Stage 9 session now exposes labels and video metadata in all 252 trial
directories. Training/validation labels were inspected, but JPEG validation has
not run because project dependencies are absent. Do not assume this establishes
that the local copy is complete; use the complete university-host dataset.
Participant IDs remain absent from all 199 training and 25 validation labels.

## Models, prompts, and demonstrations

| CLI model | Checkpoint | Architecture / processor |
|---|---|---|
| qwen3vl | Qwen/Qwen3-VL-2B-Instruct | Qwen3VLForConditionalGeneration / Qwen3VLProcessor |
| smolvlm2 | HuggingFaceTB/SmolVLM2-2.2B-Instruct | SmolVLMForConditionalGeneration / SmolVLMProcessor |
| majority | No checkpoint | Training-majority baseline |

Both VLMs use architecture-aware loading with runtime class checks, SDPA, eval
mode, and greedy generation: `do_sample=False`, one beam, one response, at most
16 new tokens. Auto device selects available CUDA, otherwise CPU. CPU uses
float32; CUDA uses bfloat16 when supported, otherwise float16.

Prompts are centralized in `prompts.py` and use only the handover direction:

- `minimal`: the unchanged baseline question and four valid labels.
- `domain-aware`: explains brightness-change events, red/green event polarities,
  black regions, limited stationary-object visibility, and outcome categories.
- `observation-guided`: directs attention to approach, grasp, release, transfer,
  dropping, and visible completion.

All request exactly one label and no explanation. The visible annotations do not
establish timing thresholds, category precedence, partial-transfer rules, or which
color denotes positive polarity. Prompts do not invent these details.

Few-shot mode requires `--shots`; `--example-frames` defaults to 8. Examples come
only from training, match the target direction, and exclude every evaluated
target ID. Candidates are sorted by ID and shuffled using the seed and direction;
selection covers available outcome classes before repeating a class. One fixed,
ordered set is reused for all targets of each direction. Insufficient examples
fail before model loading. A training-split evaluation must leave eligible
training examples outside its target set.

Each demonstration contributes its actual sampled video, the selected question,
and an assistant answer containing its label. The target video and identical
question follow, without its answer. Target labels never enter model inputs.

### Video processing and inspection

Both paths explicitly disable resampling and pass original FPS and frame indices.
Qwen receives ordered videos with matching `VideoMetadata`. Its processor groups
frames in pairs, padding an odd final frame; this padding is audited without
changing Dataset indices. Prompt timestamps average each original pair and use
one decimal place. Multi-video grids, patch counts, metadata, and video tokens
are checked. See the [pinned Qwen processor](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/qwen3_vl/processing_qwen3_vl.py).

Smol's native formatter uses a shared batch frame count. Few-shot processing
therefore processes and expands each video separately with its own metadata,
then concatenates real frame tensors and masks on the image axis in conversation
order. Its native timestamps use whole seconds; full precision stays in the
saved audit. Image tokens must match the total supplied frames. See the
[pinned Smol processor](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/smolvlm/processing_smolvlm.py).

For each smoke test, inspect `model_info` and each recording's `video` in
`config.json`: source frame hashes, original/processor indices, FPS, timestamps,
expected timestamp text, padding, and tensor shapes. Few-shot audits have an
ordered `video.videos` list: demonstrations followed by the target, with IDs and
roles. Compare with the Dataset samples and inspect the rendered/model input
text. Valid text generation alone does not verify visual processing.

## Running experiments

Defaults: Qwen, validation split, zero-shot, minimal prompt, 16 target frames,
seed 42. `--help` describes every option. `--limit` selects the first N split
entries. Seed must be in 0..4294967295. Qwen needs at least two frames per video;
Smol permits one. Demonstration arguments require few-shot mode.

After installing dependencies and supplying complete data, start with these
**one-recording checks separately**, inspecting each result before proceeding:

```bash
# Qwen and Smol zero-shot
python src/evaluation/evaluate.py --model qwen3vl --split val --limit 1 --device cuda
python src/evaluation/evaluate.py --model smolvlm2 --split val --limit 1 --device cuda

# One visual demonstration for each model
python src/evaluation/evaluate.py --model qwen3vl --mode few-shot --shots 1 --example-frames 8 --limit 1 --device cuda
python src/evaluation/evaluate.py --model smolvlm2 --mode few-shot --shots 1 --example-frames 8 --limit 1 --device cuda
```

Then check two demonstrations for each model before larger configurations.
The following examples also retain `--limit 1`; they have **not** been executed
with real models here:

```bash
# Prompt comparisons
python src/evaluation/evaluate.py --model qwen3vl --prompt domain-aware --limit 1
python src/evaluation/evaluate.py --model qwen3vl --prompt observation-guided --limit 1

# Two-shot (both models) and four-shot
python src/evaluation/evaluate.py --model qwen3vl --mode few-shot --shots 2 --example-frames 8 --seed 42 --limit 1
python src/evaluation/evaluate.py --model smolvlm2 --mode few-shot --shots 2 --example-frames 8 --seed 42 --limit 1
python src/evaluation/evaluate.py --model qwen3vl --mode few-shot --shots 4 --example-frames 8 --seed 42 --limit 1

# Frame-count comparison on the same first recording
python src/evaluation/evaluate.py --model qwen3vl --frames 8 --limit 1
python src/evaluation/evaluate.py --model qwen3vl --frames 16 --limit 1

# Training-majority baseline through the same evaluator and result writer
python src/evaluation/evaluate.py --model majority --split val --limit 1
```

The baseline fits each direction independently from all training labels, breaking
ties by lowest outcome ID. It validates data but does not sample images, import
Transformers, or load a VLM. VLM frame settings are irrelevant; saved prompt,
frame count, and sampling are null and generation settings are empty. It rejects
few-shot, prompt variants, CUDA, and checkpoint options.

Use the same split, limit, seed, and appropriate frame counts for comparisons.
Reserve test for final selected configurations. `--revision COMMIT` pins the
checkpoint; `--local-files-only` prevents downloads and requires a complete local
cache. No full benchmark or experiment matrix runs automatically.

## Results, reproducibility, and metrics

Each new output directory contains:

- `predictions.csv`: trial ID, direction, expected/normalized label, untouched raw
  response, correctness, ordered demonstration IDs for few-shot runs, and VLM
  timing/peak allocated GPU memory measurements.
- `metrics.json`: unchanged `overall` and `by_direction` multiclass/binary metrics,
  plus `performance` when measurements are present.
- `config.json`: mode, split, strategy, exact prompts, checkpoint/revision/classes,
  target/example frame counts, seed, demonstration IDs/labels/timing, generation
  parameters, Python/package versions, target IDs, input audits, and run status.

Default names include model, mode, strategy, frame/shot settings, and a UTC
timestamp; baseline names use `majority_SPLIT_TIMESTAMP`. `--output PATH` must
name a new directory. Existing results are never silently overwritten.

CSV rows are flushed after each completed prediction; JSON files are replaced
atomically. Status is `running`, `complete`, `failed`, or `interrupted`, with
`completed` and `target_count`. Complete means all requested targets, including
any `--limit`, finished. Caught interruptions recover metrics/counts from saved
CSV. A hard kill or power failure can leave JSON behind CSV; there is no automatic
resume or multi-file transaction. Preserve the CSV and regenerate metrics:

```bash
python - <<'PY'
import csv, json
from pathlib import Path
from evaluation.evaluate import result_metrics
run = Path("results/YOUR_RUN")
with (run / "predictions.csv").open(newline="") as source:
    metrics = result_metrics(csv.DictReader(source))
(run / "metrics.regenerated.json").write_text(json.dumps(metrics, indent=2) + "\n")
PY
```

This loads no model and imports no torch, NumPy, or Pillow. Repeated configurations
preserve target order, uniform indices, and selected demonstrations when data is
unchanged. Reuse the saved checkpoint commit and package versions; library or
GPU changes can change greedy outputs. The dependency ranges are not a complete
package lock. Save `python -m pip freeze` alongside a run for the full environment.

Responses accept only a direction-valid label, ignoring case, surrounding
whitespace, and one final period. Explanations, multiple labels, and numeric IDs
become `invalid`; raw text is retained. Primary per-direction metrics use their
four labels. Overall metrics use five: success, no_approach, no_grasp, no_release,
drop. Macro averages include absent classes. Confusion matrices use expected rows
and predicted columns, including an invalid column.

Binary detection treats success as negative and any valid failure as positive;
an incorrect failure subtype is still a true positive. Invalid predictions on
failures count as FN; invalids on successes are abstentions outside TP/FP/TN/FN.
Thus `TP+FP+TN+FN+invalid_on_success=N`. Precision is TP/(TP+FP), recall TP/(TP+FN),
and F1 is 2TP/(2TP+FP+FN). Binary accuracy is (TP+TN)/N; every invalid is incorrect.
Coverage reports the non-invalid fraction. Zero denominators return 0.

## Final verification (Stage 5)

Full discovery was run using the available Python 3.13.18 fallback:

```bash
/tmp/vlm-eval-check-venv/bin/python -m unittest discover -s tests -v
```

- **73 passed, nine skipped, one module import error. The suite is not green.**
  Missing Pillow blocks the dataset module's 24 tests, including newly added
  Dataset-to-CLI integration/reproducibility tests. All project dependencies
  other than the editable package are absent from this fallback environment.
- Passing tests cover label spaces, normalization, multiclass/binary metrics,
  training-majority selection, split-restricted demonstrations, fixed ordering,
  prompt/label isolation, model adapter contracts, CLI options, raw responses,
  incremental saves, interruption recovery, metric regeneration, and overwrite
  prevention. Adapter/CLI tests use doubles, not actual model inference.
- Nine real CPU processor/mapping tests are supplied but skipped. They require
  project dependencies, not GPUs or checkpoints, and inspect actual incoming and
  normalized frames, metadata/timestamps, native tokens, odd padding, and one/two
  demonstrations. Their local tokenizer templates do not verify checkpoint templates.
- **Qwen zero/few-shot: not run. Smol zero/few-shot: not run.** No GPU devices are
  exposed and neither checkpoint was downloaded. Architecture loading, real
  processor execution, generation, and scientific benchmark performance remain
  unverified. Source inspection supports the intended APIs, not runtime success.
- `nix develop` failed on a read-only cache, then on denied Nix daemon access
  after using a writable temporary cache. No local `.venv` or Python 3.12 runtime
  could be verified. A pip dependency-resolution dry run found no available
  torch wheel in this environment; `pip check` reports missing dependencies.
  No working dependency was upgraded or reinstalled.
- Nix expression syntax, Python 3.12 syntax, project TOML, and CLI help passed.
  All 12 README evaluation commands passed argument parsing; this does not imply
  that their dataset loading or inference ran.
- All 3,647 dataset paths, sizes, modification times, and SHA-256 content hashes
  match the Stage 5 starting snapshot. Existing dataset inconsistencies remain.
  No real-data baseline, full benchmark, training, or additional experiment was run.

Stage 5 changes are limited to `evaluate.py`, the shared majority-fitting helper
in `metrics.py`, `test_evaluate.py`, `test_dataset.py`, and this README. CLI baseline
integration, seed validation, and interruption recovery were completed without
changing prompts, sampling, VLM preprocessing, dependencies, or the Nix flake.

## Inference performance (Stage 6)

Both VLMs automatically measure each zero-shot or few-shot prediction using
`time.perf_counter()`. No CLI settings, prompts, generation settings, sampling,
classification metric definitions, or historical result files are changed.
The majority baseline remains unmeasured and retains its existing result format.

| Prediction field | Boundary / units |
|---|---|
| `preprocessing_seconds` | Model-specific preparation, including frame conversion, prompt rendering, existing provenance/timestamp checks, and device tensor transfer; seconds. |
| `generation_seconds` | `model.generate()` under inference mode, including completion of its GPU work; seconds. |
| `total_seconds` | Preprocessing through generation and output decoding; seconds. |
| `peak_gpu_allocated_bytes` | Peak live tensor allocations tracked by PyTorch on the active device during the prediction; bytes. |

CUDA and ROCm predictions synchronize immediately before the initial timestamp,
after input transfer, after generation, and after output decoding. The shared
preprocessing/generation boundary uses one timestamp and synchronization. CPU
predictions use the same wall-clock boundaries without calling GPU statistics or
synchronization APIs. Dataset loading, JPEG decoding, demonstration selection,
model loading/downloading, and result serialization are excluded and are not
separately measured. Output decoding is included only in total time. Existing
input auditing is included in preprocessing, so these are timings of this
benchmark's prediction path, not isolated processor microbenchmarks.

Peak statistics are reset before each prediction, after the initial GPU
synchronization. The reported peak includes resident model weights and other
live tensors on that device; it is **not incremental allocation**, reserved
allocator memory, or total device usage across processes. CPU runs and
unavailable GPU statistics produce an empty CSV value / JSON `null`, never a
fabricated zero. The per-recording config includes an unavailability reason.
Timing still works if memory statistics are unsupported; synchronization errors
remain inference errors.

`config.json` records these measurements alongside the existing input audits.
`model_info.hardware` records the active backend (`cpu`, `cuda`, or `rocm`), GPU
name when active, PyTorch version, ROCm/HIP and CUDA build versions when present,
platform, machine architecture, and processor description when available.

`metrics.json.performance` summarizes each measurement with its unit, available
`count`, `unavailable_count`, `mean`, `median`, population `std`, `min`, `max`, and
`p95`. P95 linearly interpolates sorted values at index `0.95 * (n - 1)`.
A singleton has zero standard deviation; an empty measurement set has null
statistics. Missing historical fields are unavailable, not zero. The regeneration
command above rebuilds both classification and performance metrics from CSV,
without loading a checkpoint. `evaluation.performance.performance_metrics(rows)`
also regenerates just the performance section using the standard library.
Completed rows and their aggregates survive caught failures and interruptions
through the existing incremental saving/recovery path.

There is no automatic warm-up or discarded first prediction. Warm-up effects,
GPU contention, frame and demonstration counts, and generated output lengths
can affect latency and peak memory. Measurements are hardware/environment
specific; compare runs with matched configurations and retain the first-call
measurements when interpreting aggregates.

### Stage 6 verification in this workspace

Executed with the existing Python 3.13.18 fallback (the project Python 3.12/ROCm
venv is not exposed here):

```bash
PYTHONPATH=src:tests /tmp/vlm-eval-check-venv/bin/python -m unittest \
  test_models test_performance test_evaluate test_few_shot test_metrics test_prompts -v
PYTHONPATH=src /tmp/vlm-eval-check-venv/bin/python -m unittest discover -s tests -v
```

- **Applicable dependency-free suite: 80 tests passed**, including seven new
  performance tests. They verify CPU/GPU boundary ordering for both models and
  zero/few-shot paths, no timing during model loading, per-prediction peak resets,
  unavailable memory handling, hardware metadata, statistics, legacy records,
  CSV/JSON regeneration, and failure/interruption recovery. GPU APIs and model
  execution use doubles; additional adapter checks use the real wall clock.
- **Full discovery: 80 passed, nine skipped, one module import error.** Missing
  Pillow prevents the dataset test module from importing. Real CPU processor
  tests skip because dependencies are absent. The full suite is not green in
  this workspace; no tests were removed or weakened to hide missing packages.
- CLI help and Python 3.12 syntax parsing of all source/test files passed.
- **Real GPU smoke test: not run.** There is no `/dev/kfd` or `/dev/dri`, no local
  `.venv`, and the available fallback has no torch, Transformers, NumPy, or Pillow.
  Actual MI210 timings, allocated-memory readings, and checkpoint inference need
  verification in the existing working ROCm environment. The one-recording
  commands above remain available for that check.
- No dependencies were installed/upgraded, and no full evaluation, dataset
  changes, historical-result writes, or Stage 7 work were performed.

Stage 6 changes are confined to `models.py`, `evaluate.py`, the new standard-library
`performance.py`, `test_models.py`, the new `test_performance.py`, and this README.

## Temporal sampling (Stage 7)

`--frames` accepts any positive integer or the literal `all`. Numeric sampling
continues to use the same NumPy linspace and endpoints; insufficient source
frames remain an error. `all` retains every available frame in chronological
order, including recordings longer than 64 frames. Original FPS, indices, and
full-precision timestamps are retained; frames are never interpolated. Qwen
still requires at least two frames per video, including in all-frame mode.
Smol permits a one-frame recording.

In few-shot mode, `--frames all` applies only to the target. `--example-frames`
remains a positive integer, defaults to 8, and is validated independently.
Demonstration indices, FPS, timestamps, and fixed selection remain unchanged.

Each successful recording's `config.json` video audit contains the following.
For few-shot runs these fields occur in each entry of `video.videos`, ordered
as demonstrations followed by the target.

| Field | Meaning |
|---|---|
| `total_frames` | Number of original source frames. |
| `requested_frames` | Requested numeric count or `"all"`. |
| `selected_frames` | Number of original frames supplied to the processor. |
| `processed_frames` | Frame slots represented in the processed visual tensors, including Qwen's explicit temporal padding. |
| `temporal_padding_frames` | Qwen's duplicated final frame for an odd count (0 or 1); always 0 for Smol. |
| `video_token_count` | Visual placeholder tokens in the model input: Qwen video tokens after spatial merging, or Smol image tokens for video frames. Excludes timestamp/text/boundary tokens. |

For example, Qwen with 65 selected frames has 66 processed frame slots and 33
temporal groups; all 65 original frames are represented. Smol has 65 processed
frames. Few-shot audits also report the total visual-token count across videos;
per-video counts are derived from grids/frame tensors and checked against the
conversation's actual visual-token total. Original indices never include the
padding duplicate; `processor_frame_indices` explicitly records it.

Both adapters pass `do_sample_frames=False` and disable tokenizer truncation.
Zero-shot Qwen now checks pixel-patch and video-token counts in addition to the
temporal grid and metadata; Smol checks image-token counts alongside its frame
tensor and metadata. Existing few-shot checks remain in place. Smol continues
processing each few-shot video separately to retain independent frame counts.
The pinned [Qwen video processor](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/qwen3_vl/video_processing_qwen3_vl.py)
groups pairs and may resize spatial resolution according to video length;
this does not remove temporal frames. The pinned
[Smol video processor](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/smolvlm/video_processing_smolvlm.py)
resizes frames spatially without image splitting. Existing native prompt timestamp
precision remains unchanged: Qwen pair averages to one decimal place, Smol whole
seconds; source timestamps are saved at full precision.

The expanded input plus the 16-token generation allowance is checked against
available checkpoint/tokenizer context limits before device transfer and
inference. Memory, context, and processor failures stop the evaluation with the
trial ID, requested and selected target counts, original error, and corrective
options. No retry with fewer frames occurs. Explicitly select a smaller numeric
`--frames` value or reduce demonstrations for a separate experiment if capacity
is insufficient. All-frame feasibility depends on recording length and hardware.
Completed predictions and Stage 6 aggregates survive failures as before.

Example one-recording checks for the working ROCm environment (run individually,
inspect each audit, and use identical split/limit/model/prompt for comparisons):

```bash
python src/evaluation/evaluate.py --model qwen3vl --split val --frames 32 --limit 1 --device cuda
python src/evaluation/evaluate.py --model qwen3vl --split val --frames 64 --limit 1 --device cuda
python src/evaluation/evaluate.py --model qwen3vl --split val --frames all --limit 1 --device cuda
python src/evaluation/evaluate.py --model smolvlm2 --split val --frames all --limit 1 --device cuda
python src/evaluation/evaluate.py --model smolvlm2 --split val --frames all --mode few-shot --shots 1 --example-frames 8 --limit 1 --device cuda
```

Existing 8/16-frame commands remain valid. Default output names distinguish
`allframes` from numeric configurations. No experiment matrix is launched.
Stage 6 CSV fields, timing boundaries, GPU synchronization, peak-memory resets,
hardware metadata, and metric definitions are preserved. Added input checks are
included in preprocessing time, so their small overhead should be considered
when comparing latency with earlier code. Prompts, generation settings, and
numeric frame selection are unchanged. Historical results remain readable.

### Stage 7 verification in this workspace

Executed using the existing Python 3.13.18 fallback:

```bash
PYTHONPATH=src:tests /tmp/vlm-eval-check-venv/bin/python -m unittest \
  test_models test_performance test_evaluate test_few_shot test_metrics test_prompts -v
PYTHONPATH=src /tmp/vlm-eval-check-venv/bin/python -m unittest discover -s tests -v
```

- **88 dependency-free tests passed.** Tests cover all-frame CLI/config handling,
  variable target lengths, independent demonstration counts, frame/token audits,
  rejected resampling or lost tokens/patches, context-limit rejection before
  generation, actionable saved failures, and existing Stage 6 measurements.
  Processor and model execution in these tests use doubles.
- **Full discovery: 88 passed, 13 skipped, one module import error.** Missing
  Pillow blocks the dataset test module. The real CPU processor tests require
  the unavailable project dependencies. The suite is not fully green here.
  New real-processor tests check numeric 8/16/32/64 counts, odd/all-frame inputs
  above sampling caps, and all-frame targets with two shorter demonstrations,
  including pixel contents/order and metadata for each model independently.
- **Limited sampling smoke passed with real NumPy 2.5.4** from the read-only Nix
  store, executing the source sampling function in isolation. It checked numeric
  counts including 67, all-frame lengths through 769, endpoints, uniqueness, and
  invalid/insufficient-frame errors. This does not verify JPEG/Dataset loading.
- CLI help and Python 3.12 syntax parsing passed. One-recording, local-cache-only
  GPU commands with `--frames all` were attempted separately for both models;
  both stopped at missing NumPy before model loading. No real processor,
  checkpoint generation, GPU timing, or memory smoke measurement was obtained.
- The working Python 3.12/ROCm venv is not exposed; `/dev/kfd` and `/dev/dri` are
  absent. The fallback lacks torch, Transformers, NumPy, Pillow, torchvision,
  and num2words. An isolated wheel-download attempt found no available NumPy
  distribution. No installed dependencies, version pins, or environment files
  were changed. Real model verification remains required on the working host.
- Dataset file paths, sizes, modification times, and SHA-256 hashes match the
  starting snapshot (3,647 files). No dataset or historical-result changes,
  checkpoint downloads, full benchmarks, or Stage 8 work were performed.

Stage 7 implementation changes are confined to `dataset.py`, `evaluate.py`, and
`models.py`, with tests and this README updated. No new dependencies were added.

## Third VLM: InternVL3 (Stage 8)

`--model internvl3` selects the approved `OpenGVLab/InternVL3-2B-hf` checkpoint.
The native Transformers 4.57.1 `AutoModelForImageTextToText` mapping loads
`InternVLForConditionalGeneration`, with `InternVLProcessor` and
`InternVLVideoProcessor`. Model/processor classes and image-token IDs are checked.
The resolved checkpoint revision is shared by the model and processor and saved
in the existing model metadata. No remote model code, additional dependency,
quantization library, or external FlashAttention package is required. Existing
PyTorch/ROCm installations, dependency pins, and Nix configuration are unchanged.
The checkpoint card lists MIT project licensing with a Qwen-licensed component.

All three prompt strategies and both handover directions use the existing
classification prompts. Zero-shot and visual few-shot modes use the same
training-only demonstration selection, deterministic generation, metrics, and
incremental CSV/JSON serialization. The Qwen/Smol preprocessing functions are
unchanged. InternVL uses the existing synchronized Stage 6 timing and peak
allocated-memory boundaries; its input auditing is included in preprocessing.

### Native video processing and token audits

The [4.57.1 processor](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/internvl/processing_internvl.py)
formats video as `Frame1: <img>...context-image tokens...</img>`, followed by
`Frame2: ...`, and so on. Video frames are resized and normalized individually;
the video path does not use the image path's dynamic tiling. Each video is
processed separately because this version's batched video path assumes equal
frame counts. The native expanded text and pixel tensors are then assembled into
one conversation in demonstration/target order. Actual demonstrations retain
their assistant answers; the target receives no ground-truth label.

Numeric sampling and `--frames all` remain Dataset operations. InternVL receives
preselected arrays with `do_sample_frames=False` and tokenizer truncation
disabled. The adapter requires one processed image tensor and one native image
block for every selected frame, with no temporal padding. It counts the emitted
context-image token IDs **inside each frame block**, checks those counts against
the processor's configured `image_seq_length`, and repeats the check on the final
conversation after tokenization. It also checks the counts against the actual
processed dimensions, checkpoint patch sizes, and pixel-shuffle downsample ratio
before device transfer. Native model inference independently checks that visual
features and placeholder counts match.

The [checkpoint configuration](https://huggingface.co/OpenGVLab/InternVL3-2B-hf/blob/main/config.json)
and [preprocessing configuration](https://huggingface.co/OpenGVLab/InternVL3-2B-hf/blob/main/preprocessor_config.json)
specify 448×448 processing, 14×14 patches, and a 0.5 spatial downsample ratio.
These imply `(448 / 14 × 0.5)^2 = 256` visual tokens per frame for this configuration.
Thus 16 target frames imply 4,096 visual tokens, or 6,144 with one eight-frame
demonstration. These are **configuration-derived expectations, not measurements
from a checkpoint run in this workspace**. The implementation does not hard-code
256; token counts can differ with processor/model geometry and must agree with
actual emitted IDs. Boundary tokens, frame labels, and question/answer text are
excluded from `video_token_count`.

Each video audit includes `frame_token_counts`, `processed_frame_shape`,
`visual_tokens_per_processed_frame` (the geometry cross-check), `frame_labels`,
and the existing requested/selected/processed counts and source hashes.
Few-shot audits contain separate `videos` entries and a total visual-token count.

**Timestamp limitation:** native InternVL video prompts encode frame ordinals,
not elapsed time. The adapter retains that format without adding timestamp
annotations. Original indices, FPS, and full-precision `index/FPS` timestamps are
saved per recording/demonstration. `timestamp_encoding` explicitly records that
time is audit-only, and `timestamp_text` is empty. InternVL's combined processor
discards returned video metadata, recorded as `processor_returns_video_metadata:
false`; source timing must not be mistaken for processor-returned timing. The
model sees chronological order but not the original sampling intervals.

**Capacity:** all source frames are retained or the run fails explicitly. The
shared check applies the checkpoint/tokenizer context limit to the complete
conversation plus 16 generation tokens. The selected checkpoint config specifies
32,768 positions; at its expected resolution, 128 frames alone consume that many
visual tokens, before text or demonstrations. There is no silent reduction,
truncation, or memory retry with fewer frames. Context, memory, or processor
failures preserve completed results and identify the failing trial and sampling
configuration. Model weight size is not a measurement of peak inference memory.

### One-recording checks on the working MI210 host

Run these individually in the existing Python 3.12/ROCm environment. Each uses
only the first validation recording and a new output directory:

```bash
python -m unittest discover -s tests -v
python src/evaluation/evaluate.py --model internvl3 --split val --mode zero-shot --prompt minimal --frames 16 --limit 1 --device cuda
python src/evaluation/evaluate.py --model internvl3 --split val --mode few-shot --prompt minimal --shots 1 --example-frames 8 --frames 16 --limit 1 --device cuda
```

`--prompt domain-aware`, `--prompt observation-guided`, and `--frames all` are
also supported. Record the saved checkpoint revision and use `--revision COMMIT`
for matched repeat runs. Inspect `config.json` frame/token audits and
`predictions.csv` timing/peak bytes. No full benchmark runs automatically.

### Stage 8 verification in this workspace

The working `.venv`, `/dev/kfd`, and `/dev/dri` are absent. The available Python
3.13.18 fallback lacks torch, torchvision, Transformers, NumPy, and Pillow.
Network package retrieval cannot resolve PyPI. No working dependencies were
installed, replaced, or upgraded.

Executed with the existing fallback interpreter:

```bash
PYTHONPATH=src:tests /tmp/vlm-eval-check-venv/bin/python -m unittest \
  test_models test_internvl3 test_performance test_evaluate test_few_shot test_metrics test_prompts -v
PYTHONPATH=src /tmp/vlm-eval-check-venv/bin/python -m unittest discover -s tests -v
```

- **93 dependency-free tests passed.** Five native InternVL tests in the targeted
  command were skipped. Adapter tests cover one/odd/65-frame videos, unequal
  demonstration lengths, non-256 token counts, token/frame loss, malformed
  blocks, native frame ordering, geometry checks, and preserved timestamps.
  Existing loader, context-limit, CLI, prompt, few-shot, serialization, and
  CPU/ROCm measurement tests now also exercise InternVL. Model/GPU execution
  in these passing tests uses doubles, not checkpoint inference.
- **Full discovery: 93 passed, 18 skipped, one module import error.** Missing
  Pillow prevents the dataset module from importing. The full suite is not
  green in this workspace; tests were not removed or weakened to hide it.
- Five new offline native CPU tests are supplied for actual frame pixels/order,
  numeric/all sampling, independent demonstrations, both directions and all
  prompts, varying resolutions/token counts, legacy processor configuration
  loading, architecture mapping, and tiny random-model visual features and
  generation. They need project dependencies but no network, weights, or GPU.
  They have **not run here** and do not verify the downloaded checkpoint.
- CLI help, 18 InternVL argument combinations, and Python 3.12 syntax checks
  passed. AST comparison confirms every pre-existing preprocessing/helper
  function is unchanged. The evaluator, prompts, metrics, and performance
  implementation are byte-for-byte unchanged.
- **MI210 zero-shot/few-shot smoke tests: not run**, because GPU devices and the
  working environment are absent. Actual native processor outputs, checkpoint
  token counts, classification responses, latency, and peak GPU memory remain
  unmeasured. The commands above are the outstanding host verification steps.
  Stage 8 integration is implemented; its real-model acceptance check remains
  outstanding. There is no measured GPU-memory value to report.
- All 3,647 dataset file paths, sizes, modification times, and SHA-256 hashes
  match the starting snapshot. No dataset or historical-result changes,
  checkpoint downloads, full benchmark, or Stage 9 work occurred.

Implementation changes are confined to `models.py`; tests and this README are
updated. No new application module, abstraction layer, or dependency was added.

## SmolVLM2 LoRA experiment (Stage 9)

The approved experiment is implemented in `src/evaluation/train.py`. It trains
SmolVLM2 to generate a direction-valid outcome and its native end-of-answer
token. There is no new classification head, temporal adapter, distributed
training, quantization, or experiment framework. Training requires an explicit
`--smoke-test` or `--train` action; invoking the script without one prints usage.

### Environment: preserve the university ROCm installation

Use the existing Python 3.12 environment on the MI210 host. Do not run the CPU
or NVIDIA installation examples earlier in this document on that host. The
flake and existing dependency pins are unchanged. The optional `training` extra
adds only `peft==0.17.1` and `accelerate==1.10.1`; Accelerate is a PEFT dependency,
not a launcher or training framework used by this experiment.

These versions' declared requirements admit torch 2.9.1 and Transformers
4.57.1 ([PEFT](https://github.com/huggingface/peft/blob/v0.17.1/setup.py),
[Accelerate](https://github.com/huggingface/accelerate/blob/v1.10.1/setup.py)).
The pinned Transformers implementation provides native adapter injection and
serialization. This is source-level compatibility, not a successful host test.

First inspect the installed packages and imports without modifying anything:

```bash
python src/evaluation/train.py --check-environment
python -m pip check
```

The check accepts ROCm local-version suffixes such as `2.9.1+rocm6.4`, reports
runtime imports, GPU name, ROCm version, architecture and BF16 support when
dependencies are present, and exits nonzero for incompatible/missing pins.
Training on `cuda` explicitly requires a HIP-enabled build and BF16 support.
CPU is allowed only for an explicitly requested smoke test. The code never
installs packages, silently changes dtype, or selects a different backend.

If PEFT/Accelerate are absent, preserve installed versions in a constraints
file, then inspect a dry run before installing. Run these manually on the host:

```bash
python -m pip freeze --exclude-editable > /tmp/vlm-stage9-existing.txt
env -u PIP_EXTRA_INDEX_URL python -m pip install --dry-run \
  --constraint /tmp/vlm-stage9-existing.txt peft==0.17.1 accelerate==1.10.1
```

Proceed only if resolution leaves all existing packages, especially torch,
torchvision and Transformers, unchanged. A conflict is a reason to inspect the
environment, not remove its constraints or upgrade packages. After a clean dry
run, the corresponding install is:

```bash
env -u PIP_EXTRA_INDEX_URL python -m pip install \
  --constraint /tmp/vlm-stage9-existing.txt peft==0.17.1 accelerate==1.10.1
python -m pip check
python src/evaluation/train.py --check-environment
```

No installation was performed in this workspace.

### Fixed configuration and split isolation

| Setting | Value |
|---|---|
| Checkpoint | `HuggingFaceTB/SmolVLM2-2.2B-Instruct`, resolved to an immutable commit |
| Input | 16 uniformly sampled event frames, unchanged native preprocessing |
| Prompt | Existing minimal direction-specific prompt, no demonstrations |
| LoRA | Rank 8, alpha 16, dropout 0.05, no trained biases |
| Targets | All language decoder `self_attn.q_proj` and `self_attn.v_proj` layers only |
| Precision | BF16 base/compute on ROCm, FP32 LoRA parameters; float32 for CPU smoke tests |
| Batch | One recording, accumulation 8; final partial group uses its actual size |
| Optimizer | PyTorch AdamW, LR 5e-5, weight decay 0.01, clip norm 1.0 |
| Schedule | Linear warm-up for five optimizer updates, then constant LR |
| Epoch limit | 3; early stop after two non-improving validation checks |
| Seed | 42; deterministic per-epoch recording shuffle |
| Selection | Mean of both direction-specific macro-F1 scores; lower validation loss breaks ties |

The text decoder uses non-reentrant gradient checkpointing and training disables
KV caching. The vision encoder, connector, original decoder weights, embeddings,
and output head are frozen. The frozen vision encoder still executes on every
training input. Only the LoRA matrices receive gradients and optimizer state.
The exact trainable names/count are checked and saved; the selected checkpoint
is expected to have 48 targeted projections and 1,572,864 trainable parameters.

Training constructs `HandoverDataset` with `validation_splits=("train", "val")`.
It never opens `test.txt` or test labels/images. Duplicate IDs, train/validation
overlap, known participant overlap, labels, metadata, and frames are still
validated. The default Dataset/evaluator retains its existing all-split checks.
Adapter evaluation on train/val also excludes test from validation; an explicit
test evaluation restores all-split integrity checks. Participant separation
cannot be established when IDs are missing. Test overlap must be checked by
the existing full-split validator before final test evaluation.

The training labels visible in this session contain 23/26/28/28 robot-to-human
recordings and 25/24/24/21 human-to-robot recordings in outcome-ID order 0–3.
No oversampling or class weighting is applied. The effective sample size is
199 recordings, not the number of frames. Twenty-five validation recordings
make selection noisy; no hyperparameter search or test-based tuning occurs.

Training takes the exact processed inference prefix, then appends separately
tokenized ` label<end_of_utterance>` IDs. This preserves the inference prefix
even when tokenizing a concatenated string would merge across its boundary.
The suffix must decode exactly to the intended direction-specific answer and
one native terminator. Prompt/image/assistant-prefix labels are `-100`; no
padding is needed for microbatch 1. The mask helper also masks explicit padding.
The native model shifts labels once: the final prefix position predicts the
first answer token, and the final answer position predicts the terminator.
No label matching/search within the prompt is used. There is no truncation.
Loss is mean answer-token cross-entropy per recording, averaged over recordings.

### Verification and host smoke command

Run the CPU-only suite first in the installed project environment. Synthetic
native tests build tiny random models and a local tokenizer; they download no
checkpoint and require no GPU or real dataset:

```bash
python -m unittest discover -s tests -v
```

Then use the complete dataset on the university host:

```bash
python src/evaluation/train.py --smoke-test \
  --dataset dataset --device cuda --output results/smolvlm2_lora_smoke
```

The default smoke run uses at most nine shuffled training recordings, exercising
one group of eight and one group of one (two optimizer updates). It evaluates
the base and adapter on the first validation recording in each direction,
chosen without consulting outcomes. Smoke metrics are explicitly marked and
are not final validation results. `--smoke-steps N` changes the update bound;
smoke mode never runs more than one epoch. `--local-files-only` can be added
when all checkpoint assets are cached. `--revision COMMIT` pins a known base.

The run verifies trainable names/count, logs every first-seen training input and
mask, observes the frozen vision forward on the first backward pass, rejects
missing/nonfinite gradients, and confirms that the first update changes adapter
weights. It saves an adapter, releases the training model, loads a fresh base
and adapter, and compares each generated validation response with the saved
checkpoint evaluation. FP32 adapter weights are restored without retaining a
BF16-rounded copy. A mismatch fails the run. The CPU tests additionally compare
native loss with manually shifted answer-only cross-entropy, verify frozen base
weights remain identical, and show that changing pixels changes model outputs.

### Full experiment: explicit manual launch only

After the host suite and smoke checks pass, start the approved full experiment:

```bash
python src/evaluation/train.py --train \
  --dataset dataset --device cuda --output results/smolvlm2_lora_stage9
```

For an exact repeat of the smoke checkpoint, append its recorded
`model_info.revision` using `--revision COMMIT`. Every run requires a new output
directory. Full mode uses all 199 train recordings and all 25 validation
recordings, including a matched pretrained baseline. With these split sizes it
performs 25 optimizer updates per epoch, at most 75 total. The best adapter need
not outperform the base; `comparison.improved_over_base` records that result.

The selected checkpoint is recorded in `results/smolvlm2_lora_stage9/best.json`.
To evaluate a saved checkpoint through the usual CLI, use its actual directory:

```bash
python src/evaluation/evaluate.py --model smolvlm2 \
  --adapter results/smolvlm2_lora_stage9/epoch-1/adapter \
  --split val --mode zero-shot --prompt minimal --frames 16 --device cuda
```

`epoch-1` above is an example; use the epoch named in `best.json`. Adapter loading
uses its recorded base commit and rejects a conflicting `--revision`. Reserve
`--split test` for the final selected experiment; nothing launches it automatically.

### Saved artifacts and measurement boundaries

- `config.json`: settings, hardware/package metadata, exact prompts, train/val
  IDs and counts, trainable parameters, epoch losses/metrics, verification flags,
  baseline comparison, run status and duration.
- `inputs.jsonl`: first-seen training frame indices/hashes/timing, rendered
  prompts, label IDs, answer start, full input IDs and `-100` loss masks.
- `losses.jsonl`: per-recording loss and per-update learning rate, gradient norm,
  actual accumulation size, duration and peak allocated/reserved GPU bytes.
- `baseline/`: unchanged generated-prediction evaluator artifacts.
- `epoch-N/adapter/`: `adapter_model.safetensors`, PEFT configuration, and base
  commit/training metadata. Base weights are never saved or merged.
- `epoch-N/validation/` and `reloaded-validation/`: existing prediction CSV,
  metrics JSON and provenance/config JSON files.
- `best.json`: selected epoch/path and selection score/loss.

Training step peaks include resident weights and optimizer state, and are reset
per accumulation group. Epoch summaries take their maximum; validation retains
the evaluator's per-prediction memory/timing measurements. CUDA API calls also
serve ROCm. CPU memory fields are null. Update timings synchronize GPU work and
include frame loading, processing, forward/backward and optimizer execution;
epoch training time also includes input/log writing. Total duration includes
baseline, training, validation, saves and reload verification, but excludes the
initial dataset validation and initial model loading. These are hardware-specific
measurements. The earlier 12–24 GiB training estimate remains unmeasured here.

Logs flush incrementally; failures/interruption preserve completed records and
mark the run failed/interrupted. Epoch adapters are independently usable. There
is no optimizer-state resume CLI: this bounded, at-most-75-update experiment
restarts from the base in a new directory. No automatic retries, frame reduction,
or overwrite of historical results is performed.

### Stage 9 verification in this workspace

- The available fallback is Python 3.13.18; the working Python 3.12/ROCm venv and
  GPU devices remain unavailable. No packages, environment files, or dataset
  contents were changed. The flake is unchanged.
- **105 dependency-free tests passed.** The targeted regression command ran 115
  tests with 10 native tests skipped. Native CPU tests
  are supplied for masks/causal loss, pixel order, real LoRA backward/update,
  frozen weights, partial accumulation, adapter save/reload, evaluator smoke
  integration, and train/val-only Dataset access, but cannot execute without
  the project and training dependencies.
- **Full discovery: 105 passed, 23 skipped, one import error.** It still encounters
  the pre-existing missing-Pillow import error in `test_dataset`; the complete
  suite is not green in this environment. Python 3.12 syntax and both CLI help
  checks pass. Existing preprocessing functions, prompts and metrics are unchanged.
- The environment check and GPU smoke invocation stop at missing dependencies
  before data/model loading or output creation. No real-model forward/backward,
  GPU measurement, adapter inference or full training was performed here.
  Host acceptance remains outstanding; the commands above are the next checks.
