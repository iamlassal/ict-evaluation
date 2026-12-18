# Event-camera handover evaluation

This project evaluates how well vision-language models identify successful and failed object handovers between humans and robots. Given the handover direction and a sequence of visualized events, a model predicts the outcome of one recording. A separate visual question answering (VQA) task tests which events occurred and whether the receiver grasped the object before the giver released it.

Event visualizations encode changes in brightness, so stationary hands and objects can be difficult to observe. The experiments examine how frame count, temporal order, prompt wording, labeled demonstrations, and model adaptation affect predictions. The evaluator consumes pre-rendered JPEG sequences. Raw event conversion, online robot control, and prediction of readiness, handover phase, or next action are outside its scope.

## Models

| Command-line name | Hugging Face checkpoint |
| --- | --- |
| `qwen3vl` | `Qwen/Qwen3-VL-2B-Instruct` |
| `smolvlm2` | `HuggingFaceTB/SmolVLM2-2.2B-Instruct` |
| `internvl3` | `OpenGVLab/InternVL3-2B-hf` |

All three models support direct classification, reasoning-assisted classification, and VQA. Each uses its own Transformers processor and greedy decoding. LoRA training, adapter loading, and VQA input-order controls are specific to SmolVLM2.

## Installation

Use Python 3.12 or later. Run the following commands from the repository root in a POSIX shell.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e .
```

[pyproject.toml](pyproject.toml) pins PyTorch 2.9.1, torchvision 0.24.1, and Transformers 4.57.1. For GPU use, install PyTorch and torchvision builds matching those versions and the host's CUDA or ROCm runtime before installing the project. Inference accepts `cpu`, `cuda` (including ROCm), or `auto`, which selects a GPU when available.

The example TOML files set `local_files_only = true`. For an uncached checkpoint, set it to `false` or use a direct command without `--local-files-only`. When changing models, update `revision` to a valid reference for the new checkpoint. Use the resolved commit hash for repeat experiments.

## Dataset

Supply the dataset separately under `dataset/` or set `dataset` in the configuration. Evaluation reads the following layout.

```text
dataset/
├── splits/
│   ├── train.txt
│   ├── val.txt
│   └── test.txt
├── trials/
│   └── 000000/
│       ├── label.json
│       ├── video_info.txt
│       └── events_visualization/
│           ├── frame_000000.jpg
│           ├── frame_000001.jpg
│           └── ...
└── annotations/
    └── 000000.json          # Required only for VQA on this trial
```

Each split file lists one numeric trial ID per line. Preserve leading zeros and use each ID only once across the three files. Each `label.json` contains a direction string in `task`, an integer `outcome`, and optionally a `participant_id`. The meaning of outcome 2 depends on the direction.

| `task` | 0 | 1 | 2 | 3 |
| --- | --- | --- | --- | --- |
| `robot to human handover` | `success` | `no_approach` | `no_grasp` | `drop` |
| `human to robot handover` | `success` | `no_approach` | `no_release` | `drop` |

### Frame sampling

Frame indices must be contiguous from zero. The loader verifies the JPEGs and reads a positive frame rate from a line such as `fps_used: 20.0` in `video_info.txt`. If present, `frame_interval_us` must agree with the frame rate.

By default, the loader selects 16 frames uniformly across the recording, rounding indices down. Two or more samples include both endpoints. A single sample selects frame zero. The loader converts the selected images to RGB and derives relative times in seconds as `frame_index / fps_used`. These times describe the source frames.

Set `frames = "all"` to retain every frame. A fixed count exceeding the available frames raises an error. Qwen3-VL requires at least two frames per video, including demonstrations. Longer sequences and additional demonstrations increase memory and context requirements.

### Split selection

The default `split_mode = "predefined"` uses the split files. To generate membership in memory from all trial labels, use the following settings in an experiment configuration.

```toml
split_mode = "generated"
split_ratios = [0.7, 0.15, 0.15]
split_seed = 42
```

The generator approximately balances direction and outcome across train, validation, and test while keeping known participants together. Trials without a participant ID form individual groups, so participant separation cannot be established for them. Generation reads all labels, including those assigned to test, and leaves the split files unchanged.

Use the same membership across comparisons. Select prompts and checkpoints on validation data and reserve test evaluation for the final comparison.

## Running experiments

Paths resolve from the working directory. Classification and training accept `--config` with TOML keys corresponding to command-line options written with underscores. Explicit command-line values override configured values. Reasoning and VQA take a TOML path as a positional argument.

### Outcome classification

Start with a baseline that predicts the most frequent training outcome separately for each direction. It requires the dataset and no model download.

```sh
python -m evaluation.evaluate --model majority --split val
```

The following commands evaluate one validation recording with SmolVLM2, then run a four-shot comparison on the full validation split.

```sh
python -m evaluation.evaluate --config configs/classification/default.toml
python -m evaluation.evaluate --model smolvlm2 --split val --frames 16 \
  --mode few-shot --shots 4 --example-frames 8 --prompt minimal --seed 42
```

For a matched zero-shot run, remove `limit = 1` from a copy of the [classification configuration](configs/classification/default.toml). The limit restricts predictions to the first records in split order. Dataset validation can still inspect other recordings.

- **Zero-shot** supplies the target video, direction, and valid outcomes.
- **Few-shot** prepends labeled training videos of the same direction. Seeded selection cycles through available outcomes, excludes all target IDs, and reuses a fixed set per direction.
- **Prompt comparisons** use `minimal` for a direct question, `domain-aware` for event polarity and class definitions, or `observation-guided` for cues about approach, grasp, release, transfer, and drop.

Direct classification allows 16 generated tokens and expects one valid label. The parser accepts differences in case and surrounding whitespace and an optional final period.

### Reasoning-assisted classification

```sh
python -m evaluation.reasoning reasoning.toml
```

The `reasoning` prompt requests chronological observations and a brief explanation. Scoring uses only a single final `OUTCOME: <label>` line. The explanation receives no separate score. For direct comparisons, set `prompt` to `minimal` or `observation-guided` in [reasoning.toml](reasoning.toml) and keep the same token budget, recordings, and model revision. Here `limit = 0` selects the full split.

### Event questions and temporal controls

VQA uses reviewed annotations for validation or test recordings. The [browser annotator](handover-annotator/README.md) requires Go 1.22 or later. Start it from the repository root and open [the local interface](http://127.0.0.1:8765).

```sh
(cd handover-annotator && go run . -dataset ../dataset)
```

The annotator saves `dataset/annotations/<trial_id>.json`. Agree on observable event criteria and timing conventions before labeling. The evaluator requires `schema_version = 1`, a matching string `trial_id`, and `state = "complete"`. Each entry in `events` records a status and, when known, the original frame index. Missing or uncertain evidence remains unknown.

```sh
python -m evaluation.vqa vqa.toml
python -m evaluation.vqa temporal.toml
```

By default, [vqa.toml](vqa.toml) evaluates all completed recordings in the selected split. An explicit `trial_ids` list requires a completed annotation for every listed ID. Use `questions` to select a subset of the following question IDs.

- `human_approach`, `object_presented`, `receiver_grasp`, `giver_release`, `object_drop`, and `transfer_completed` ask whether each event occurred.
- `grasp_before_release` compares the two annotated frame indices. Equal or missing times leave the order unresolved. An absent or inapplicable event makes the comparison inapplicable.

For temporal controls, run [temporal.toml](temporal.toml) once per `input_order` value. Choose `chronological`, `shuffled`, `reversed`, or `text-only`. Visual conditions retain the same sampled frames and presentation times while varying frame order. Text-only inference omits visual input and timestamps. All conditions use the original recording's answers.

## SmolVLM2 fine-tuning

Install the training dependencies for LoRA training or adapter inference. Full training requires a BF16-capable ROCm GPU. A bounded training run also supports CPU via `--device cpu`.

```sh
python -m pip install -e '.[training]'
python -m evaluation.train --check-environment
python -m evaluation.train --config configs/lora/smoke.toml
```

The [bounded configuration](configs/lora/smoke.toml) limits training to two optimizer updates. For full training, run the following command with the same base revision.

```sh
python -m evaluation.train --train --device cuda \
  --revision be92141c8d0ceb98596a923c308ac2bbb4a7c466
```

Training freezes the base model and applies LoRA to the language model's self-attention query and value projections (rank 8, alpha 16, dropout 0.05). Each example uses 16 frames and the minimal prompt. Cross-entropy covers only answer tokens. Training accumulates gradients over eight single-recording microbatches at a learning rate of `5e-5` for up to three epochs.

Checkpoint selection maximizes the mean of the two direction-specific validation macro-F1 scores, breaking ties by lower validation loss. Both directions must be present in validation. The run saves baseline and per-epoch evaluations, adapter weights, loss logs, and `best.json`. It reloads the selected adapter and checks its predictions against the saved validation run.

For classification, pass the adapter directory recorded in `best.json` via `--model smolvlm2 --adapter PATH`. For reasoning or VQA, set `adapter` to that directory and use the matching base revision.

## Results and interpretation

Runs create separate directories under `results/` by default. Check the run status and completed count in `config.json` before interpreting `metrics.json`, since interrupted runs may contain partial predictions.

| Output | Contents |
| --- | --- |
| `config.json` | Experiment settings, model and split information, and run status |
| `predictions.csv` | Classification targets, raw responses, parsed labels, and available performance measurements |
| `predictions.jsonl` | VQA prompts, responses, targets, scoring status, and input timing per recording and question |
| `metrics.json` | Aggregate scores for the corresponding evaluation |

**Classification** reports accuracy, macro precision, recall and F1, per-class scores and support, confusion matrices, and invalid counts. Overall scores use five labels. Each direction uses its four valid labels. Undefined ratios contribute zero. Available performance summaries cover preprocessing time, generation time, total inference time, and peak GPU memory allocation.

**Binary failure detection** treats any failure as positive. Invalid responses reduce accuracy and coverage. On a failure they count as false negatives. On a success they remain outside the four binary confusion counts.

**VQA** reports accuracy and counts per question. Only known, applicable targets enter the denominator. Invalid or uncertain model answers count as incorrect on those targets. Review the scored count alongside accuracy because annotation coverage can vary by question.

## Repository structure

| Location | Purpose |
| --- | --- |
| [src/evaluation/](src/evaluation/) | Data loading, split selection, prompts, model interfaces, experiment runners, and metrics |
| [configs/](configs/) | Classification and LoRA configuration examples |
| [reasoning.toml](reasoning.toml), [vqa.toml](vqa.toml), [temporal.toml](temporal.toml) | Reasoning, event questions, and temporal controls |
| [handover-annotator/](handover-annotator/) | Local browser interface for reviewing and marking events |
| [annotations/](annotations/) | Manual annotation guidance and an illustrative example. VQA requires completed records. |
| [tests/](tests/) | Tests for data handling, inference, training, and scoring |
