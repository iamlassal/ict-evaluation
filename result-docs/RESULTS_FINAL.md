# Event-frame handover benchmark | Final results and discussion context

Campaign `campaign-20261217-1712` • 18 Dec 2026 · 02:53 CET • Final record: 66 of 70 jobs completed; 2 failed and 2 skipped. The campaign closed at 01:39:52 UTC (02:39:52 CET). Only completed jobs contribute scores. The job called `train` includes reloaded LoRA validation classification. Epoch diagnostics and derived baselines add no campaign jobs.

## Research scope

Can vision–language models classify the outcome of a human–robot object handover from event visualizations and answer questions about approach, object motion, possession and relative event order? The campaign compares pretrained models, prompt design, demonstrations, temporal input, frame count and supervised low-rank adaptation (LoRA). It also measures prediction cost. The broader project concerns failure detection and robot behavior. These experiments measure offline full-clip classification and visual question answering (VQA). They do not evaluate online intervention, action selection, safety or the factual quality of generated explanations.

## Dataset and reference labels

The inputs are JPEG visualizations of brightness changes from video-derived event data. Each recording has a source video reference, 640 × 480 resolution and 20 frames/s (50 ms per index). Red and green encode different polarities, black indicates little activity. The model receives the direction in text. No force, robot state or original RGB video is supplied as a separate modality. The artifacts do not establish performance on a native asynchronous sensor.

The predefined files assign 249 distinct trials. Of 252 complete or available annotation files, the unassigned IDs are 000000, 000200, 000247. These are excluded. The source folder names below describe provenance only. Campaign membership comes from the predefined files. No assigned label contains a participant ID.

|Split|N|Toyota HSR|Kinova Gen3|Source test_set|Source val_set|
|---|---|---|---|---|---|
|Training|199|135|64|150|49|
|Validation|25|16|9|0|25|
|Test|25|16|9|0|25|

R→H means robot gives to human. H→R means human gives to robot. Outcome codes come from the original recording labels. S = 0 success (completed handover), A = 1 no_approach (human did not approach), G = 2 no_grasp (human did not grasp in R→H), R = 2 no_release (human did not release in H→R), D = 3 drop (object fell). A dash marks an inapplicable category. Outcome labels and event annotations come from separate files. Do not derive one from the other.

|Split|Direction|N|S|A|G|R|D|
|---|---|---|---|---|---|---|---|
|Training|R→H|105|23|26|28|—|28|
|Training|H→R|94|25|24|—|24|21|
|Validation|R→H|12|4|2|2|—|4|
|Validation|H→R|13|6|3|—|2|2|
|Test|R→H|11|3|4|2|—|2|
|Test|H→R|14|4|2|—|3|5|

### Annotation rules and denominators

|ID|Question|Criterion|
|---|---|---|
|Q1|Did the human approach?|Human visibly initiates approach toward handover|
|Q2|Was the object presented?|Giver makes object accessible to receiver|
|Q3|Did the receiver grasp the object?|Receiver establishes grasp beyond contact|
|Q4|Did the giver release the object?|Giver relinquishes grasp|
|Q5|Was the object dropped?|Uncontrolled object fall|
|Q6|Was the object transferred successfully?|Receiver has sole stable control|
|Q7|Did grasp occur before release?|Derived from original grasp and release indices|

A reviewed event marked occurred maps to yes with a zero-based source frame (seconds = index / 20). Sufficient evidence of absence maps to no. Uncertain or unreviewed maps to missing. Inapplicable is separate. For Q7 either absent or inapplicable event makes order inapplicable. If both occurred, strictly earlier grasp means yes and strictly later means no. Ties, missing times and otherwise unresolved cases are missing. Counts below use all assigned trials. The derived VQA baseline predicts each question’s more frequent known training answer, pooled over directions.

|Split|Q|Yes|No|Missing|Inapplicable|Train mode|Mode right/N (%)|
|---|---|---|---|---|---|---|---|
|Training|Q1|149|50|0|0|yes|—|
|Training|Q2|168|29|1|1|yes|—|
|Training|Q3|105|93|0|1|yes|—|
|Training|Q4|86|106|6|1|no|—|
|Training|Q5|48|149|1|1|no|—|
|Training|Q6|57|140|1|1|no|—|
|Training|Q7|69|3|5|122|yes|—|
|Validation|Q1|20|5|0|0|yes|20/25 (80.00)|
|Validation|Q2|20|5|0|0|yes|20/25 (80.00)|
|Validation|Q3|16|9|0|0|yes|16/25 (64.00)|
|Validation|Q4|16|9|0|0|no|9/25 (36.00)|
|Validation|Q5|6|19|0|0|no|19/25 (76.00)|
|Validation|Q6|10|15|0|0|no|15/25 (60.00)|
|Validation|Q7|14|0|0|11|yes|14/14 (100.00)|
|Test|Q1|19|6|0|0|yes|19/25 (76.00)|
|Test|Q2|21|4|0|0|yes|21/25 (84.00)|
|Test|Q3|13|12|0|0|yes|13/25 (52.00)|
|Test|Q4|12|12|1|0|no|12/24 (50.00)|
|Test|Q5|6|18|1|0|no|18/24 (75.00)|
|Test|Q6|9|16|0|0|no|16/25 (64.00)|
|Test|Q7|9|0|1|15|yes|9/9 (100.00)|

## Models and experimental design

|Run name|Checkpoint|Pinned revision|Video processor|
|---|---|---|---|
|smolvlm2|HuggingFaceTB/SmolVLM2-2.2B-Instruct|be92141c8d0ceb98596a923c308ac2bbb4a7c466|SmolVLMVideoProcessor|
|qwen3vl|Qwen/Qwen3-VL-2B-Instruct|89644892e4d85e24eaac8bacfd4f463576704203|Qwen3VLVideoProcessor|
|internvl3|OpenGVLab/InternVL3-2B-hf|cb57a075cb75a2e6d1b668b128d48bb00ae321d2|InternVLVideoProcessor|

Each model uses local weights, CUDA, bfloat16, scaled dot-product attention and greedy decoding (one beam, sampling off). Seed 42. Uniform sampling selects floor-spaced indices from 0 to the last frame inclusive. All-frame mode retains every frame. Model-specific processors encode the sampled frames. Equal frame counts do not guarantee equal visual token counts.

Run names below omit the split prefix val- or test-. The minimal prompt states direction, lists legal labels and requests one label. Domain-aware adds event polarity, visibility limitations and category definitions. Observation-guided asks the model to consider approach, interaction, grasp, release, transfer and falling before choosing. The reasoning prompt requests two or three chronological observations, a short evidence-based explanation and one final OUTCOME line.

|Run family|Target frames|Max new tokens|Design|
|---|---|---|---|
|majority|—|—|Most common training outcome per direction. Lowest code breaks ties. R→H no_grasp ties drop at 28. H→R success has 25.|
|zero-model-prompt|16|16|Three standard prompts per model|
|reason-model-prompt|16|192|Minimal, observation-guided or reasoning. Compare within runner.|
|few-model|16|16|Minimal plus two labeled eight-frame training videos of the same direction. Fixed seeded selection cycles shuffled classes.|
|frames-N|N|16|SmolVLM2 minimal. 8, 32, 64, all. Reuse zero-shot minimal for 16.|
|LoRA-class / lora-class|16|16|SmolVLM2 minimal with selected classification adapter|
|vqa-model / lora-vqa|16|192|One question per call with roles and chronology cue. Adapter evaluation uses SmolVLM2 without VQA fine-tuning.|
|temporal-order|16 or 0|32|SmolVLM2 with identical order-neutral wording. Chronological, reversed, seeded shuffle or text only.|

Temporal controls permute the same sampled images. Shuffle is fixed by seed, trial ID and final source index across questions. Text-only retains direction and question. Targets always describe original chronology. Compare with the chronological control because standard VQA also changes wording and generation budget.

|Direction|Demonstrations in presentation order|
|---|---|
|H→R|000103 no_release, 000138 drop|
|R→H|000189 success, 000153 no_grasp|

## Scoring conventions

- Standard classification accepts one legal bare label ignoring case and surrounding whitespace, with an optional final period. Explicit reasoning requires exactly one outcome marker and a final line matching OUTCOME followed by a colon and a legal label. Other responses are invalid. Accuracy = correct / all recordings. Invalid predictions remain errors.
- Per class, support = true row sum, predicted count = column sum and TP = diagonal. Precision P = TP / predicted count, recall R = TP / support, F1 = 2TP / (support + predicted count). Undefined ratios are zero. Macro scores are unweighted means across five overall or four direction-legal classes, including zero-support classes. Overall macro-F1 differs from the mean of direction macro-F1s.
- Binary failure detection groups all failures as positive. Any valid failure prediction on a failure is TP even with wrong subtype. A failure prediction on success is FP. Success on success is TN. Success or invalid on failure is FN. Invalid on success is outside those four counts. Binary accuracy = (TP + TN) / all trials and coverage = valid / all trials. Binary P, R and F1 use TP/(TP+FP), TP/(TP+FN) and 2TP/(2TP+FP+FN).
- VQA strips surrounding whitespace, lowercases and removes one trailing period. Allowed answers are yes, no, uncertain and not_applicable. Others are invalid. Only known yes/no targets enter N. Exact matches are correct. Uncertain, invalid and predicted not_applicable on known targets are errors. Pooled accuracy = total correct / total known, not the average of question percentages.
- Accuracy and coverage columns are percentages. F1, P and R use 0–1. Signed Δ pp = 100 × (condition accuracy − reference accuracy). Δ F1 uses raw units. Calculations precede rounding. Dashes indicate unavailable values.

## Final campaign status

All 70 jobs have terminal records. No jobs remain running or pending.

|State|Jobs|
|---|---|
|Complete|66|
|Failed|2|
|Skipped|2|

|Job without score|State|Prerequisite|Reason|
|---|---|---|---|
|val-few-internvl3|Failed|—|Trial 000201 exceeded the model's context window.|
|test-few-internvl3|Skipped|val-few-internvl3|Validation prerequisite failed; no test inference.|
|val-frames-all|Failed|—|Trial 000201 exceeded the model's context window.|
|test-frames-all|Skipped|val-frames-all|Validation prerequisite failed; no test inference.|

Both failed validation jobs exited with code 1 on the first recording, 000201, before a completed prediction. The runner disabled truncation, did not retry with fewer frames, and requires a successful matching validation before starting dependent test jobs.

|Model and condition|Input tokens|Reserved generation|Required|Limit|Excess|
|---|---|---|---|---|---|
|InternVL3 two-shot|8,590|16|8,606|8,192|414|
|SmolVLM2 all-frame|29,608|16|29,624|8,192|21,432|

InternVL3 two-shot used the minimal prompt, 16 target frames and two labeled eight-frame training videos. The input alone exceeded its context window. SmolVLM2 all-frame minimal classification retained all 314 source frames of the first validation trial. The planned all-frame comparison and InternVL3 two-shot therefore have no score on either split. These exceptions identify context length, not GPU memory exhaustion, as the constraint.

## Measured LoRA training and checkpoint selection

SmolVLM2 text self-attention query and value projections in 48 modules. Frozen vision backbone. 1,572,864 of 2,248,357,744 parameters trainable (0.0700%). AdamW with linear warmup then constant rate. The answer-token cross-entropy is averaged within each recording then over recordings. Training uses the minimal classification prompt. Validation selects maximum mean direction macro-F1 among adapter epochs, breaking ties by lower validation loss. Epoch 0 is the pretrained reference. Reloaded predictions equal the selected epoch. Training routine duration 1191.278 s, excluding some job overhead.

|Setting|Value|
|---|---|
|rank|8|
|alpha|16|
|dropout|0.05|
|bias|none|
|microbatch|1|
|accumulation|8|
|learning_rate|5e-05|
|weight_decay|0.01|
|max_grad_norm|1.0|
|warmup_steps|5|
|max_epochs|3|
|patience|2|
|seed|42|

|Epoch|Cumulative updates|Train loss|Val loss|Val acc % (N=25)|Macro F1|Mean direction F1|Train s|Peak allocated MiB|Reserved MiB|
|---|---|---|---|---|---|---|---|---|---|
|0|0|–|0.95464|40.00|0.11429|0.14145|–|—|—|
|1 selected|25|0.69945|0.52083|36.00|0.21889|0.24874|310.225|5433.5|6510.0|
|2|50|0.49287|0.50156|24.00|0.16206|0.14653|309.314|5433.5|6510.0|
|3|75|0.46729|0.48968|32.00|0.18768|0.18782|309.169|5433.5|6510.0|

|Epoch|Updates|Examples|Last group|LR first to last|Gradient norm mean / max before clipping|
|---|---|---|---|---|---|
|1|25|199|7|1e-05 to 5e-05|2.2139 / 5.7083|
|2|25|199|7|5e-05 to 5e-05|0.7757 / 2.0286|
|3|25|199|7|5e-05 to 5e-05|0.7302 / 1.2282|

### Training curve data

Each column lists consecutive optimizer updates within one epoch. Values are group means of per-recording answer-token losses. The shorter final group receives its actual weight in the epoch mean.

|Update within epoch|Epoch 1|Epoch 2|Epoch 3|
|---|---|---|---|
|1|0.82410|0.62323|0.50383|
|2|0.96084|0.50708|0.43642|
|3|0.99263|0.55285|0.52227|
|4|0.95787|0.46044|0.41464|
|5|0.82995|0.52842|0.49694|
|6|1.04526|0.40886|0.51319|
|7|1.03053|0.57000|0.45292|
|8|0.68750|0.45589|0.50207|
|9|0.74231|0.52530|0.45788|
|10|0.71143|0.50415|0.42880|
|11|0.63607|0.50208|0.45337|
|12|0.60461|0.46616|0.46537|
|13|0.75168|0.44720|0.46717|
|14|0.48585|0.44469|0.49349|
|15|0.65874|0.49466|0.44040|
|16|0.61142|0.42858|0.48115|
|17|0.62514|0.49527|0.45847|
|18|0.43319|0.61042|0.47859|
|19|0.44544|0.47773|0.44366|
|20|0.60617|0.47440|0.48060|
|21|0.62469|0.49281|0.45617|
|22|0.63216|0.46530|0.43735|
|23|0.59870|0.47611|0.45211|
|24|0.50728|0.40241|0.48732|
|25|0.45170|0.50990|0.45664|

### Runtime and table conventions

Training environment recorded NVIDIA A100 80GB PCIe MIG 1g.20gb, CUDA 12.8. torch 2.9.1+cu128, torchvision 0.24.1+cu128, transformers 4.57.1, peft 0.17.1, accelerate 1.10.1. Job wall time and process peak RSS include startup. The validation LoRA-class job includes training, while predictor statistics cover reload evaluation. Predictor times include preprocessing, generation and decoding, excluding file reads and model loading. P95 uses linear interpolation at index 0.95 × (n − 1). GPU = peak allocated memory across predictions in MiB (bytes / 2²⁰), distinct from reserved or device-wide memory. No predictor measurements for the label-only baseline.

For compact class tables each cell gives **support / predicted count / precision / recall / F1**. Matrix rows are true outcomes and columns predicted outcomes including invalid (I). Each cell reports **overall (R→H, H→R)**. Direction-incompatible rows and columns contribute zero. Repeated epoch diagnostics are omitted when identical predictions already appear under another name.

## Measured results — Validation

### Classification overview

|Condition|Right/N (%)|Δ pp vs majority|Macro F1|Invalid|Success predictions|
|---|---|---|---|---|---|
|majority|8/25 (32.00)|+0.00|0.1615|0|13|
|zero-smolvlm2-minimal|10/25 (40.00)|+8.00|0.1143|0|25|
|zero-smolvlm2-domain-aware|6/25 (24.00)|-8.00|0.1140|0|13|
|zero-smolvlm2-observation-guided|10/25 (40.00)|+8.00|0.1143|0|25|
|zero-qwen3vl-minimal|10/25 (40.00)|+8.00|0.1143|0|25|
|zero-qwen3vl-domain-aware|10/25 (40.00)|+8.00|0.1143|0|25|
|zero-qwen3vl-observation-guided|9/25 (36.00)|+4.00|0.1091|0|23|
|zero-internvl3-minimal|10/25 (40.00)|+8.00|0.1143|0|25|
|zero-internvl3-domain-aware|10/25 (40.00)|+8.00|0.1143|0|25|
|zero-internvl3-observation-guided|10/25 (40.00)|+8.00|0.1143|0|25|
|LoRA-class|9/25 (36.00)|+4.00|0.2189|0|8|
|frames-8|9/25 (36.00)|+4.00|0.1091|0|23|
|frames-32|10/25 (40.00)|+8.00|0.1143|0|25|
|frames-64|10/25 (40.00)|+8.00|0.1143|0|25|
|reason-smolvlm2-minimal|10/25 (40.00)|+8.00|0.1143|0|25|
|reason-smolvlm2-reasoning|0/25 (0.00)|-32.00|0.0000|25|0|
|reason-smolvlm2-observation-guided|10/25 (40.00)|+8.00|0.1143|0|25|
|few-smolvlm2|4/25 (16.00)|-16.00|0.0992|0|0|
|few-qwen3vl|8/25 (32.00)|+0.00|0.2370|0|17|
|reason-internvl3-minimal|10/25 (40.00)|+8.00|0.1143|0|25|
|reason-internvl3-reasoning|10/25 (40.00)|+8.00|0.1143|0|25|
|reason-internvl3-observation-guided|10/25 (40.00)|+8.00|0.1143|0|25|
|reason-qwen3vl-minimal|10/25 (40.00)|+8.00|0.1143|0|25|
|reason-qwen3vl-reasoning|9/25 (36.00)|+4.00|0.1125|3|22|
|reason-qwen3vl-observation-guided|9/25 (36.00)|+4.00|0.1091|0|23|

### VQA overview

Scores show right/N (%). Invalid, uncertain and predicted N/A counts span all 175 responses. Question majority is derived from training annotations.

|Condition|Pooled|R→H|H→R|Δ pp vs question majority|Invalid|Uncertain|Pred N/A|
|---|---|---|---|---|---|---|---|
|Question majority|113/164 (68.90)|58/80 (72.50)|55/84 (65.48)|—|—|—|—|
|vqa-smolvlm2|98/164 (59.76)|48/80 (60.00)|50/84 (59.52)|-9.15|0|0|0|
|vqa-qwen3vl|106/164 (64.63)|54/80 (67.50)|52/84 (61.90)|-4.27|0|0|0|
|temporal-chronological|105/164 (64.02)|52/80 (65.00)|53/84 (63.10)|-4.88|0|0|0|
|temporal-reversed|100/164 (60.98)|47/80 (58.75)|53/84 (63.10)|-7.93|0|0|0|
|temporal-shuffled|100/164 (60.98)|48/80 (60.00)|52/84 (61.90)|-7.93|0|0|0|
|temporal-text-only|40/164 (24.39)|20/80 (25.00)|20/84 (23.81)|-44.51|112|0|0|
|lora-vqa|103/164 (62.80)|54/80 (67.50)|49/84 (58.33)|-6.10|0|0|0|
|vqa-internvl3|115/164 (70.12)|58/80 (72.50)|57/84 (67.86)|+1.22|0|0|0|

### Matched differences

Each row uses the same trial IDs and task on this split. Model comparisons use the same named condition but different checkpoints and processors. VQA N counts scored answers. Classification N counts recordings. Changed counts any label change, gains count previously incorrect answers now correct, and losses count the reverse. Paired change counts are supplied where verified; dashes mean unavailable. The three Qwen3-VL reasoning-runner prompts hold the 192-token budget fixed; zero-shot observation versus reasoning-runner observation holds wording fixed while comparing 16 versus 192 tokens. Two-shot versus zero-shot minimal adds demonstrations at a fixed generation budget.

|Contrast|Reference|Condition|N|Ref %|Cond %|Δ pp|Δ F1|Changed|Gains|Losses|
|---|---|---|---|---|---|---|---|---|---|---|
|Standard prompt|zero-smolvlm2-minimal|zero-smolvlm2-domain-aware|25|40.00|24.00|-16.00|-0.0003|—|—|—|
|Standard prompt|zero-smolvlm2-minimal|zero-smolvlm2-observation-guided|25|40.00|40.00|+0.00|+0.0000|—|—|—|
|Two-shot|zero-smolvlm2-minimal|few-smolvlm2|25|40.00|16.00|-24.00|-0.0150|—|—|—|
|Reasoning|reason-smolvlm2-minimal|reason-smolvlm2-observation-guided|25|40.00|40.00|+0.00|+0.0000|—|—|—|
|Reasoning|reason-smolvlm2-minimal|reason-smolvlm2-reasoning|25|40.00|0.00|-40.00|-0.1143|—|—|—|
|Standard prompt|zero-qwen3vl-minimal|zero-qwen3vl-domain-aware|25|40.00|40.00|+0.00|+0.0000|—|—|—|
|Standard prompt|zero-qwen3vl-minimal|zero-qwen3vl-observation-guided|25|40.00|36.00|-4.00|-0.0052|—|—|—|
|Reasoning|reason-qwen3vl-minimal|reason-qwen3vl-reasoning|25|40.00|36.00|-4.00|-0.0018|3|0|1|
|Standard prompt|zero-internvl3-minimal|zero-internvl3-domain-aware|25|40.00|40.00|+0.00|+0.0000|—|—|—|
|Standard prompt|zero-internvl3-minimal|zero-internvl3-observation-guided|25|40.00|40.00|+0.00|+0.0000|—|—|—|
|Reasoning|reason-internvl3-minimal|reason-internvl3-observation-guided|25|40.00|40.00|+0.00|+0.0000|—|—|—|
|Reasoning|reason-internvl3-minimal|reason-internvl3-reasoning|25|40.00|40.00|+0.00|+0.0000|—|—|—|
|LoRA|zero-smolvlm2-minimal|LoRA-class|25|40.00|36.00|-4.00|+0.1046|—|—|—|
|LoRA|vqa-smolvlm2|lora-vqa|164|59.76|62.80|+3.05|—|—|—|—|
|Frames|zero-smolvlm2-minimal|frames-8|25|40.00|36.00|-4.00|-0.0052|—|—|—|
|Frames|zero-smolvlm2-minimal|frames-32|25|40.00|40.00|+0.00|+0.0000|—|—|—|
|Frames|zero-smolvlm2-minimal|frames-64|25|40.00|40.00|+0.00|+0.0000|—|—|—|
|Temporal|temporal-chronological|temporal-reversed|164|64.02|60.98|-3.05|—|—|—|—|
|Temporal|temporal-chronological|temporal-shuffled|164|64.02|60.98|-3.05|—|—|—|—|
|Temporal|temporal-chronological|temporal-text-only|164|64.02|24.39|-39.63|—|—|—|—|
|Models|zero-smolvlm2-minimal|zero-qwen3vl-minimal|25|40.00|40.00|+0.00|+0.0000|—|—|—|
|Models|zero-smolvlm2-minimal|zero-internvl3-minimal|25|40.00|40.00|+0.00|+0.0000|—|—|—|
|Models|zero-qwen3vl-minimal|zero-internvl3-minimal|25|40.00|40.00|+0.00|+0.0000|—|—|—|
|Models|zero-smolvlm2-domain-aware|zero-qwen3vl-domain-aware|25|24.00|40.00|+16.00|+0.0003|—|—|—|
|Models|zero-smolvlm2-domain-aware|zero-internvl3-domain-aware|25|24.00|40.00|+16.00|+0.0003|—|—|—|
|Models|zero-qwen3vl-domain-aware|zero-internvl3-domain-aware|25|40.00|40.00|+0.00|+0.0000|—|—|—|
|Models|zero-smolvlm2-observation-guided|zero-qwen3vl-observation-guided|25|40.00|36.00|-4.00|-0.0052|—|—|—|
|Models|zero-smolvlm2-observation-guided|zero-internvl3-observation-guided|25|40.00|40.00|+0.00|+0.0000|—|—|—|
|Models|zero-qwen3vl-observation-guided|zero-internvl3-observation-guided|25|36.00|40.00|+4.00|+0.0052|—|—|—|
|Models|vqa-smolvlm2|vqa-qwen3vl|164|59.76|64.63|+4.88|—|—|—|—|
|Models|vqa-smolvlm2|vqa-internvl3|164|59.76|70.12|+10.37|—|—|—|—|
|Models|vqa-qwen3vl|vqa-internvl3|164|64.63|70.12|+5.49|—|—|—|—|
|Models|reason-smolvlm2-minimal|reason-qwen3vl-minimal|25|40.00|40.00|+0.00|+0.0000|—|—|—|
|Models|reason-smolvlm2-minimal|reason-internvl3-minimal|25|40.00|40.00|+0.00|+0.0000|—|—|—|
|Models|reason-qwen3vl-minimal|reason-internvl3-minimal|25|40.00|40.00|+0.00|+0.0000|—|—|—|
|Models|reason-smolvlm2-observation-guided|reason-internvl3-observation-guided|25|40.00|40.00|+0.00|+0.0000|—|—|—|
|Models|reason-smolvlm2-reasoning|reason-qwen3vl-reasoning|25|0.00|36.00|+36.00|+0.1125|22|9|0|
|Models|reason-smolvlm2-reasoning|reason-internvl3-reasoning|25|0.00|40.00|+40.00|+0.1143|—|—|—|
|Models|reason-qwen3vl-reasoning|reason-internvl3-reasoning|25|36.00|40.00|+4.00|+0.0018|3|1|0|
|Reasoning|reason-qwen3vl-minimal|reason-qwen3vl-observation-guided|25|40.00|36.00|-4.00|-0.0052|2|0|1|
|Reasoning|reason-qwen3vl-observation-guided|reason-qwen3vl-reasoning|25|36.00|36.00|+0.00|+0.0034|5|1|1|
|Token budget|zero-qwen3vl-observation-guided|reason-qwen3vl-observation-guided|25|36.00|36.00|+0.00|+0.0000|0|0|0|
|Two-shot|zero-qwen3vl-minimal|few-qwen3vl|25|40.00|32.00|-8.00|+0.1228|8|1|3|
|Two-shot|majority|few-qwen3vl|25|32.00|32.00|+0.00|+0.0755|18|4|4|
|Models|reason-smolvlm2-observation-guided|reason-qwen3vl-observation-guided|25|40.00|36.00|-4.00|-0.0052|2|0|1|
|Models|reason-internvl3-observation-guided|reason-qwen3vl-observation-guided|25|40.00|36.00|-4.00|-0.0052|2|0|1|
|Models|few-smolvlm2|few-qwen3vl|25|16.00|32.00|+16.00|+0.1378|24|7|3|

### Question results

All rows have 25 trials. Missing and inapplicable target counts appear in the annotation table. Δ pp uses chronological for temporal rows and pretrained SmolVLM2 VQA for other rows. Invalid, uncertain and predicted N/A cover all 25 responses.

|Condition|Q|Right/N (%)|R→H|H→R|Δ pp|Invalid|Uncertain|Pred N/A|
|---|---|---|---|---|---|---|---|---|
|vqa-smolvlm2|Q1|20/25 (80.00)|10/12 (83.33)|10/13 (76.92)|—|0|0|0|
|vqa-smolvlm2|Q2|20/25 (80.00)|12/12 (100.00)|8/13 (61.54)|—|0|0|0|
|vqa-smolvlm2|Q3|16/25 (64.00)|8/12 (66.67)|8/13 (61.54)|—|0|0|0|
|vqa-smolvlm2|Q4|16/25 (64.00)|8/12 (66.67)|8/13 (61.54)|—|0|0|0|
|vqa-smolvlm2|Q5|16/25 (64.00)|6/12 (50.00)|10/13 (76.92)|—|0|0|0|
|vqa-smolvlm2|Q6|10/25 (40.00)|4/12 (33.33)|6/13 (46.15)|—|0|0|0|
|vqa-smolvlm2|Q7|0/14 (0.00)|0/8 (0.00)|0/6 (0.00)|—|0|0|0|
|vqa-qwen3vl|Q1|14/25 (56.00)|7/12 (58.33)|7/13 (53.85)|-24.00|0|0|0|
|vqa-qwen3vl|Q2|20/25 (80.00)|12/12 (100.00)|8/13 (61.54)|+0.00|0|0|0|
|vqa-qwen3vl|Q3|17/25 (68.00)|8/12 (66.67)|9/13 (69.23)|+4.00|0|0|0|
|vqa-qwen3vl|Q4|16/25 (64.00)|8/12 (66.67)|8/13 (61.54)|+0.00|0|0|0|
|vqa-qwen3vl|Q5|15/25 (60.00)|7/12 (58.33)|8/13 (61.54)|-4.00|0|0|0|
|vqa-qwen3vl|Q6|10/25 (40.00)|4/12 (33.33)|6/13 (46.15)|+0.00|0|0|0|
|vqa-qwen3vl|Q7|14/14 (100.00)|8/8 (100.00)|6/6 (100.00)|+100.00|0|0|0|
|temporal-chronological|Q1|20/25 (80.00)|10/12 (83.33)|10/13 (76.92)|—|0|0|0|
|temporal-chronological|Q2|20/25 (80.00)|12/12 (100.00)|8/13 (61.54)|—|0|0|0|
|temporal-chronological|Q3|16/25 (64.00)|8/12 (66.67)|8/13 (61.54)|—|0|0|0|
|temporal-chronological|Q4|16/25 (64.00)|8/12 (66.67)|8/13 (61.54)|—|0|0|0|
|temporal-chronological|Q5|21/25 (84.00)|10/12 (83.33)|11/13 (84.62)|—|0|0|0|
|temporal-chronological|Q6|10/25 (40.00)|4/12 (33.33)|6/13 (46.15)|—|0|0|0|
|temporal-chronological|Q7|2/14 (14.29)|0/8 (0.00)|2/6 (33.33)|—|0|0|0|
|temporal-reversed|Q1|20/25 (80.00)|10/12 (83.33)|10/13 (76.92)|+0.00|0|0|0|
|temporal-reversed|Q2|16/25 (64.00)|9/12 (75.00)|7/13 (53.85)|-16.00|0|0|0|
|temporal-reversed|Q3|16/25 (64.00)|8/12 (66.67)|8/13 (61.54)|+0.00|0|0|0|
|temporal-reversed|Q4|16/25 (64.00)|8/12 (66.67)|8/13 (61.54)|+0.00|0|0|0|
|temporal-reversed|Q5|21/25 (84.00)|9/12 (75.00)|12/13 (92.31)|+0.00|0|0|0|
|temporal-reversed|Q6|9/25 (36.00)|3/12 (25.00)|6/13 (46.15)|-4.00|0|0|0|
|temporal-reversed|Q7|2/14 (14.29)|0/8 (0.00)|2/6 (33.33)|+0.00|0|0|0|
|temporal-shuffled|Q1|20/25 (80.00)|10/12 (83.33)|10/13 (76.92)|+0.00|0|0|0|
|temporal-shuffled|Q2|18/25 (72.00)|10/12 (83.33)|8/13 (61.54)|-8.00|0|0|0|
|temporal-shuffled|Q3|16/25 (64.00)|8/12 (66.67)|8/13 (61.54)|+0.00|0|0|0|
|temporal-shuffled|Q4|16/25 (64.00)|8/12 (66.67)|8/13 (61.54)|+0.00|0|0|0|
|temporal-shuffled|Q5|19/25 (76.00)|8/12 (66.67)|11/13 (84.62)|-8.00|0|0|0|
|temporal-shuffled|Q6|10/25 (40.00)|4/12 (33.33)|6/13 (46.15)|+0.00|0|0|0|
|temporal-shuffled|Q7|1/14 (7.14)|0/8 (0.00)|1/6 (16.67)|-7.14|0|0|0|
|temporal-text-only|Q1|10/25 (40.00)|0/12 (0.00)|10/13 (76.92)|-40.00|12|0|0|
|temporal-text-only|Q2|20/25 (80.00)|12/12 (100.00)|8/13 (61.54)|+0.00|0|0|0|
|temporal-text-only|Q3|0/25 (0.00)|0/12 (0.00)|0/13 (0.00)|-64.00|25|0|0|
|temporal-text-only|Q4|8/25 (32.00)|8/12 (66.67)|0/13 (0.00)|-32.00|13|0|0|
|temporal-text-only|Q5|2/25 (8.00)|0/12 (0.00)|2/13 (15.38)|-76.00|12|0|0|
|temporal-text-only|Q6|0/25 (0.00)|0/12 (0.00)|0/13 (0.00)|-40.00|25|0|0|
|temporal-text-only|Q7|0/14 (0.00)|0/8 (0.00)|0/6 (0.00)|-14.29|25|0|0|
|lora-vqa|Q1|20/25 (80.00)|10/12 (83.33)|10/13 (76.92)|+0.00|0|0|0|
|lora-vqa|Q2|20/25 (80.00)|12/12 (100.00)|8/13 (61.54)|+0.00|0|0|0|
|lora-vqa|Q3|16/25 (64.00)|8/12 (66.67)|8/13 (61.54)|+0.00|0|0|0|
|lora-vqa|Q4|16/25 (64.00)|8/12 (66.67)|8/13 (61.54)|+0.00|0|0|0|
|lora-vqa|Q5|7/25 (28.00)|4/12 (33.33)|3/13 (23.08)|-36.00|0|0|0|
|lora-vqa|Q6|10/25 (40.00)|4/12 (33.33)|6/13 (46.15)|+0.00|0|0|0|
|lora-vqa|Q7|14/14 (100.00)|8/8 (100.00)|6/6 (100.00)|+100.00|0|0|0|
|vqa-internvl3|Q1|20/25 (80.00)|10/12 (83.33)|10/13 (76.92)|+0.00|0|0|0|
|vqa-internvl3|Q2|20/25 (80.00)|12/12 (100.00)|8/13 (61.54)|+0.00|0|0|0|
|vqa-internvl3|Q3|16/25 (64.00)|8/12 (66.67)|8/13 (61.54)|+0.00|0|0|0|
|vqa-internvl3|Q4|16/25 (64.00)|8/12 (66.67)|8/13 (61.54)|+0.00|0|0|0|
|vqa-internvl3|Q5|19/25 (76.00)|8/12 (66.67)|11/13 (84.62)|+12.00|0|0|0|
|vqa-internvl3|Q6|10/25 (40.00)|4/12 (33.33)|6/13 (46.15)|+0.00|0|0|0|
|vqa-internvl3|Q7|14/14 (100.00)|8/8 (100.00)|6/6 (100.00)|+100.00|0|0|0|

### VQA confusion matrices on known targets

Each row gives counts for a single true answer, pooled across questions. U means uncertain and I means invalid. These counts exclude all missing and inapplicable targets.

|Condition|True|N|Pred yes|Pred no|U|Pred N/A|I|
|---|---|---|---|---|---|---|---|
|vqa-smolvlm2|yes|102|86|16|0|0|0|
|vqa-smolvlm2|no|62|50|12|0|0|0|
|vqa-qwen3vl|yes|102|92|10|0|0|0|
|vqa-qwen3vl|no|62|48|14|0|0|0|
|temporal-chronological|yes|102|86|16|0|0|0|
|temporal-chronological|no|62|43|19|0|0|0|
|temporal-reversed|yes|102|81|21|0|0|0|
|temporal-reversed|no|62|43|19|0|0|0|
|temporal-shuffled|yes|102|81|21|0|0|0|
|temporal-shuffled|no|62|43|19|0|0|0|
|temporal-text-only|yes|102|40|0|0|0|62|
|temporal-text-only|no|62|23|0|0|0|39|
|lora-vqa|yes|102|102|0|0|0|0|
|lora-vqa|no|62|61|1|0|0|0|
|vqa-internvl3|yes|102|96|6|0|0|0|
|vqa-internvl3|no|62|43|19|0|0|0|

### Computational performance

|Condition|Timed N|Prep mean s|Gen mean s|Total mean s|Median s|P95 s|GPU MiB|RSS MiB|Job s|
|---|---|---|---|---|---|---|---|---|---|
|majority|0|–|–|–|–|–|—|505.36|8.812|
|zero-smolvlm2-minimal|25|0.1813|0.9027|1.0841|1.0698|1.0931|4741.62|8783.88|40.622|
|zero-smolvlm2-domain-aware|25|0.1754|0.9105|1.0860|1.0742|1.0792|4761.29|8790.58|42.045|
|zero-smolvlm2-observation-guided|25|0.1808|0.9003|1.0813|1.0703|1.0794|4757.26|8789.86|40.202|
|zero-qwen3vl-minimal|25|0.0820|37.8095|37.8917|37.9154|38.0598|4541.80|4987.75|962.367|
|zero-qwen3vl-domain-aware|25|0.0763|37.4518|37.5284|37.5134|37.5856|4550.78|4987.44|949.918|
|zero-qwen3vl-observation-guided|25|0.0774|37.1932|37.2707|37.2298|37.5499|4548.90|4990.37|943.470|
|zero-internvl3-minimal|25|0.0842|1.0327|1.1170|1.0958|1.1064|4441.80|4903.73|44.805|
|zero-internvl3-domain-aware|25|0.0830|1.0306|1.1136|1.0973|1.1005|4442.00|4911.93|39.087|
|zero-internvl3-observation-guided|25|0.0836|1.0329|1.1166|1.0976|1.1011|4441.96|4915.00|39.141|
|vqa-smolvlm2|175|0.1820|0.9068|1.0889|1.0913|1.0954|4751.35|8754.05|204.398|
|vqa-qwen3vl|175|0.0783|37.3204|37.3989|37.4166|37.6872|4544.64|4954.60|6557.111|
|temporal-chronological|175|0.1801|0.9113|1.0916|1.0902|1.0948|4751.20|8751.54|205.741|
|temporal-reversed|175|0.1823|0.9093|1.0917|1.0922|1.0965|4751.20|8755.31|206.208|
|temporal-shuffled|175|0.1802|0.9114|1.0917|1.0904|1.0952|4751.20|8756.50|205.918|
|temporal-text-only|175|0.0005|0.1069|0.1076|0.1391|0.1538|4325.22|8756.58|29.390|
|LoRA-class|25|0.1819|0.9199|1.1020|1.0928|1.1586|4761.23|10134.56|1206.398|
|lora-vqa|175|0.1830|0.9147|1.0978|1.0962|1.1006|4757.35|8752.70|205.898|
|frames-8|25|0.0777|0.4843|0.5621|0.5486|0.5663|4571.10|8783.68|27.256|
|frames-32|25|0.3642|1.7812|2.1455|2.1351|2.1450|5154.79|8790.05|67.686|
|frames-64|25|0.7583|3.5460|4.3045|4.2940|4.3024|5980.35|8786.16|123.787|
|reason-smolvlm2-minimal|25|0.1822|0.8987|1.0810|1.0695|1.0922|4741.62|8787.82|40.622|
|reason-smolvlm2-reasoning|25|0.1836|1.3603|1.5441|1.5349|1.5405|4765.48|8784.66|51.428|
|reason-smolvlm2-observation-guided|25|0.1799|0.9010|1.0811|1.0713|1.0782|4757.26|8789.11|40.982|
|few-smolvlm2|25|0.3796|1.8124|2.1922|2.1515|2.2460|5204.91|8862.04|72.846|
|few-qwen3vl|25|0.169|74.305|74.473|74.381|75.104|5020.5|5061.9|1877.6|
|vqa-internvl3|175|0.0888|1.0294|1.1184|1.1175|1.1241|4441.86|4892.55|207.277|
|reason-internvl3-minimal|25|0.0848|1.0292|1.1141|1.0960|1.0999|4441.80|4916.52|39.631|
|reason-internvl3-reasoning|25|0.0841|1.4337|1.5180|1.4842|1.6764|4442.07|4918.41|48.950|
|reason-internvl3-observation-guided|25|0.0865|1.0315|1.1182|1.0998|1.1088|4441.96|4907.63|39.818|
|reason-qwen3vl-minimal|25|0.0786|37.3116|37.3904|37.3594|37.6147|4541.80|4987.21|946.146|
|reason-qwen3vl-reasoning|25|0.0774|42.4113|42.4891|42.3154|43.6744|4554.54|4989.50|1073.886|
|reason-qwen3vl-observation-guided|25|0.079|37.507|37.586|37.543|37.902|4548.9|4983.5|951.0|

Validation classification lookup by identical ordered predictions: epoch 0 = zero-smolvlm2-minimal, epoch 1 = LoRA-class, epoch 2 = epoch-2, epoch 3 = epoch-3.

#### Qwen3-VL inference cost contrasts

|Reference|Condition|Δ median s|Time ratio|Δ GPU MiB|
|---|---|---|---|---|
|reason-qwen3vl-minimal|reason-qwen3vl-observation-guided|+0.184|1.00×|+7.09|
|reason-qwen3vl-minimal|reason-qwen3vl-reasoning|+4.956|1.13×|+12.74|
|zero-qwen3vl-observation-guided|reason-qwen3vl-observation-guided|+0.314|1.01×|+0.00|
|zero-qwen3vl-minimal|few-qwen3vl|+36.466|1.96×|+478.73|

Time ratio is condition median divided by reference median. Two-shot changes both visual and textual context; timings cannot isolate their separate costs. New timing entries use the precision available in the final campaign export.

### Overall and directional scores

|Condition|Scope|N|Acc %|Macro P|Macro R|Macro F1|Invalid|Binary TP/FP/TN/FN|Binary P/R/F1|Binary acc %|Coverage %|
|---|---|---|---|---|---|---|---|---|---|---|---|
|majority|All|25|32.00|0.1256|0.3200|0.1615|0|8/4/6/7|0.6667/0.5333/0.5926|56.00|100.00|
|majority|R→H|12|16.67|0.0417|0.2500|0.0714|0|8/4/0/0|0.6667/1.0000/0.8000|66.67|100.00|
|majority|H→R|13|46.15|0.1154|0.2500|0.1579|0|0/0/6/7|0.0000/0.0000/0.0000|46.15|100.00|
|zero-smolvlm2-minimal|All|25|40.00|0.0800|0.2000|0.1143|0|0/0/10/15|0.0000/0.0000/0.0000|40.00|100.00|
|zero-smolvlm2-minimal|R→H|12|33.33|0.0833|0.2500|0.1250|0|0/0/4/8|0.0000/0.0000/0.0000|33.33|100.00|
|zero-smolvlm2-minimal|H→R|13|46.15|0.1154|0.2500|0.1579|0|0/0/6/7|0.0000/0.0000/0.0000|46.15|100.00|
|zero-smolvlm2-domain-aware|All|25|24.00|0.0949|0.1467|0.1140|0|6/6/4/9|0.5000/0.4000/0.4444|40.00|100.00|
|zero-smolvlm2-domain-aware|R→H|12|33.33|0.0833|0.2500|0.1250|0|0/0/4/8|0.0000/0.0000/0.0000|33.33|100.00|
|zero-smolvlm2-domain-aware|H→R|13|15.38|0.0417|0.2500|0.0714|0|6/6/0/1|0.5000/0.8571/0.6316|46.15|100.00|
|zero-smolvlm2-observation-guided|All|25|40.00|0.0800|0.2000|0.1143|0|0/0/10/15|0.0000/0.0000/0.0000|40.00|100.00|
|zero-smolvlm2-observation-guided|R→H|12|33.33|0.0833|0.2500|0.1250|0|0/0/4/8|0.0000/0.0000/0.0000|33.33|100.00|
|zero-smolvlm2-observation-guided|H→R|13|46.15|0.1154|0.2500|0.1579|0|0/0/6/7|0.0000/0.0000/0.0000|46.15|100.00|
|zero-qwen3vl-minimal|All|25|40.00|0.0800|0.2000|0.1143|0|0/0/10/15|0.0000/0.0000/0.0000|40.00|100.00|
|zero-qwen3vl-minimal|R→H|12|33.33|0.0833|0.2500|0.1250|0|0/0/4/8|0.0000/0.0000/0.0000|33.33|100.00|
|zero-qwen3vl-minimal|H→R|13|46.15|0.1154|0.2500|0.1579|0|0/0/6/7|0.0000/0.0000/0.0000|46.15|100.00|
|zero-qwen3vl-domain-aware|All|25|40.00|0.0800|0.2000|0.1143|0|0/0/10/15|0.0000/0.0000/0.0000|40.00|100.00|
|zero-qwen3vl-domain-aware|R→H|12|33.33|0.0833|0.2500|0.1250|0|0/0/4/8|0.0000/0.0000/0.0000|33.33|100.00|
|zero-qwen3vl-domain-aware|H→R|13|46.15|0.1154|0.2500|0.1579|0|0/0/6/7|0.0000/0.0000/0.0000|46.15|100.00|
|zero-qwen3vl-observation-guided|All|25|36.00|0.0783|0.1800|0.1091|0|1/1/9/14|0.5000/0.0667/0.1176|40.00|100.00|
|zero-qwen3vl-observation-guided|R→H|12|33.33|0.0833|0.2500|0.1250|0|0/0/4/8|0.0000/0.0000/0.0000|33.33|100.00|
|zero-qwen3vl-observation-guided|H→R|13|38.46|0.1136|0.2083|0.1471|0|1/1/5/6|0.5000/0.1429/0.2222|46.15|100.00|
|zero-internvl3-minimal|All|25|40.00|0.0800|0.2000|0.1143|0|0/0/10/15|0.0000/0.0000/0.0000|40.00|100.00|
|zero-internvl3-minimal|R→H|12|33.33|0.0833|0.2500|0.1250|0|0/0/4/8|0.0000/0.0000/0.0000|33.33|100.00|
|zero-internvl3-minimal|H→R|13|46.15|0.1154|0.2500|0.1579|0|0/0/6/7|0.0000/0.0000/0.0000|46.15|100.00|
|zero-internvl3-domain-aware|All|25|40.00|0.0800|0.2000|0.1143|0|0/0/10/15|0.0000/0.0000/0.0000|40.00|100.00|
|zero-internvl3-domain-aware|R→H|12|33.33|0.0833|0.2500|0.1250|0|0/0/4/8|0.0000/0.0000/0.0000|33.33|100.00|
|zero-internvl3-domain-aware|H→R|13|46.15|0.1154|0.2500|0.1579|0|0/0/6/7|0.0000/0.0000/0.0000|46.15|100.00|
|zero-internvl3-observation-guided|All|25|40.00|0.0800|0.2000|0.1143|0|0/0/10/15|0.0000/0.0000/0.0000|40.00|100.00|
|zero-internvl3-observation-guided|R→H|12|33.33|0.0833|0.2500|0.1250|0|0/0/4/8|0.0000/0.0000/0.0000|33.33|100.00|
|zero-internvl3-observation-guided|H→R|13|46.15|0.1154|0.2500|0.1579|0|0/0/6/7|0.0000/0.0000/0.0000|46.15|100.00|
|LoRA-class|All|25|36.00|0.2238|0.2533|0.2189|0|11/6/4/4|0.6471/0.7333/0.6875|60.00|100.00|
|LoRA-class|R→H|12|50.00|0.2571|0.3750|0.3030|0|6/1/3/2|0.8571/0.7500/0.8000|75.00|100.00|
|LoRA-class|H→R|13|23.08|0.2024|0.2500|0.1944|0|5/5/1/2|0.5000/0.7143/0.5882|46.15|100.00|
|frames-8|All|25|36.00|0.0783|0.1800|0.1091|0|1/1/9/14|0.5000/0.0667/0.1176|40.00|100.00|
|frames-8|R→H|12|33.33|0.0833|0.2500|0.1250|0|0/0/4/8|0.0000/0.0000/0.0000|33.33|100.00|
|frames-8|H→R|13|38.46|0.1136|0.2083|0.1471|0|1/1/5/6|0.5000/0.1429/0.2222|46.15|100.00|
|frames-32|All|25|40.00|0.0800|0.2000|0.1143|0|0/0/10/15|0.0000/0.0000/0.0000|40.00|100.00|
|frames-32|R→H|12|33.33|0.0833|0.2500|0.1250|0|0/0/4/8|0.0000/0.0000/0.0000|33.33|100.00|
|frames-32|H→R|13|46.15|0.1154|0.2500|0.1579|0|0/0/6/7|0.0000/0.0000/0.0000|46.15|100.00|
|frames-64|All|25|40.00|0.0800|0.2000|0.1143|0|0/0/10/15|0.0000/0.0000/0.0000|40.00|100.00|
|frames-64|R→H|12|33.33|0.0833|0.2500|0.1250|0|0/0/4/8|0.0000/0.0000/0.0000|33.33|100.00|
|frames-64|H→R|13|46.15|0.1154|0.2500|0.1579|0|0/0/6/7|0.0000/0.0000/0.0000|46.15|100.00|
|reason-smolvlm2-minimal|All|25|40.00|0.0800|0.2000|0.1143|0|0/0/10/15|0.0000/0.0000/0.0000|40.00|100.00|
|reason-smolvlm2-minimal|R→H|12|33.33|0.0833|0.2500|0.1250|0|0/0/4/8|0.0000/0.0000/0.0000|33.33|100.00|
|reason-smolvlm2-minimal|H→R|13|46.15|0.1154|0.2500|0.1579|0|0/0/6/7|0.0000/0.0000/0.0000|46.15|100.00|
|reason-smolvlm2-reasoning|All|25|0.00|0.0000|0.0000|0.0000|25|0/0/0/15|0.0000/0.0000/0.0000|0.00|0.00|
|reason-smolvlm2-reasoning|R→H|12|0.00|0.0000|0.0000|0.0000|12|0/0/0/8|0.0000/0.0000/0.0000|0.00|0.00|
|reason-smolvlm2-reasoning|H→R|13|0.00|0.0000|0.0000|0.0000|13|0/0/0/7|0.0000/0.0000/0.0000|0.00|0.00|
|reason-smolvlm2-observation-guided|All|25|40.00|0.0800|0.2000|0.1143|0|0/0/10/15|0.0000/0.0000/0.0000|40.00|100.00|
|reason-smolvlm2-observation-guided|R→H|12|33.33|0.0833|0.2500|0.1250|0|0/0/4/8|0.0000/0.0000/0.0000|33.33|100.00|
|reason-smolvlm2-observation-guided|H→R|13|46.15|0.1154|0.2500|0.1579|0|0/0/6/7|0.0000/0.0000/0.0000|46.15|100.00|
|few-smolvlm2|All|25|16.00|0.0641|0.2667|0.0992|0|15/10/0/0|0.6000/1.0000/0.7500|60.00|100.00|
|few-smolvlm2|R→H|12|16.67|0.0417|0.2500|0.0714|0|8/4/0/0|0.6667/1.0000/0.8000|66.67|100.00|
|few-smolvlm2|H→R|13|15.38|0.0385|0.2500|0.0667|0|7/6/0/0|0.5385/1.0000/0.7000|53.85|100.00|
|few-qwen3vl|All|25|32.00|0.2824|0.2400|0.2370|0|5/3/7/10|0.6250/0.3333/0.4348|48.00|100.00|
|few-qwen3vl|R→H|12|41.67|0.3409|0.3750|0.3000|0|1/0/4/7|1.0000/0.1250/0.2222|41.67|100.00|
|few-qwen3vl|H→R|13|23.08|0.1250|0.1250|0.1250|0|4/3/3/3|0.5714/0.5714/0.5714|53.85|100.00|
|reason-internvl3-minimal|All|25|40.00|0.0800|0.2000|0.1143|0|0/0/10/15|0.0000/0.0000/0.0000|40.00|100.00|
|reason-internvl3-minimal|R→H|12|33.33|0.0833|0.2500|0.1250|0|0/0/4/8|0.0000/0.0000/0.0000|33.33|100.00|
|reason-internvl3-minimal|H→R|13|46.15|0.1154|0.2500|0.1579|0|0/0/6/7|0.0000/0.0000/0.0000|46.15|100.00|
|reason-internvl3-reasoning|All|25|40.00|0.0800|0.2000|0.1143|0|0/0/10/15|0.0000/0.0000/0.0000|40.00|100.00|
|reason-internvl3-reasoning|R→H|12|33.33|0.0833|0.2500|0.1250|0|0/0/4/8|0.0000/0.0000/0.0000|33.33|100.00|
|reason-internvl3-reasoning|H→R|13|46.15|0.1154|0.2500|0.1579|0|0/0/6/7|0.0000/0.0000/0.0000|46.15|100.00|
|reason-internvl3-observation-guided|All|25|40.00|0.0800|0.2000|0.1143|0|0/0/10/15|0.0000/0.0000/0.0000|40.00|100.00|
|reason-internvl3-observation-guided|R→H|12|33.33|0.0833|0.2500|0.1250|0|0/0/4/8|0.0000/0.0000/0.0000|33.33|100.00|
|reason-internvl3-observation-guided|H→R|13|46.15|0.1154|0.2500|0.1579|0|0/0/6/7|0.0000/0.0000/0.0000|46.15|100.00|
|reason-qwen3vl-minimal|All|25|40.00|0.0800|0.2000|0.1143|0|0/0/10/15|0.0000/0.0000/0.0000|40.00|100.00|
|reason-qwen3vl-minimal|R→H|12|33.33|0.0833|0.2500|0.1250|0|0/0/4/8|0.0000/0.0000/0.0000|33.33|100.00|
|reason-qwen3vl-minimal|H→R|13|46.15|0.1154|0.2500|0.1579|0|0/0/6/7|0.0000/0.0000/0.0000|46.15|100.00|
|reason-qwen3vl-reasoning|All|25|36.00|0.0818|0.1800|0.1125|3|0/0/9/15|0.0000/0.0000/0.0000|36.00|88.00|
|reason-qwen3vl-reasoning|R→H|12|25.00|0.0833|0.1875|0.1154|3|0/0/3/8|0.0000/0.0000/0.0000|25.00|75.00|
|reason-qwen3vl-reasoning|H→R|13|46.15|0.1154|0.2500|0.1579|0|0/0/6/7|0.0000/0.0000/0.0000|46.15|100.00|
|reason-qwen3vl-observation-guided|All|25|36.00|0.0783|0.1800|0.1091|0|1/1/9/14|0.5000/0.0667/0.1176|40.00|100.00|
|reason-qwen3vl-observation-guided|R→H|12|33.33|0.0833|0.2500|0.1250|0|0/0/4/8|0.0000/0.0000/0.0000|33.33|100.00|
|reason-qwen3vl-observation-guided|H→R|13|38.46|0.1136|0.2083|0.1471|0|1/1/5/6|0.5000/0.1429/0.2222|46.15|100.00|
|epoch-2|All|25|24.00|0.1421|0.2400|0.1621|0|10/8/2/5|0.5556/0.6667/0.6061|48.00|100.00|
|epoch-2|R→H|12|33.33|0.1562|0.2500|0.1875|0|5/3/1/3|0.6250/0.6250/0.6250|50.00|100.00|
|epoch-2|H→R|13|15.38|0.1146|0.1667|0.1056|0|5/5/1/2|0.5000/0.7143/0.5882|46.15|100.00|
|epoch-3|All|25|32.00|0.1590|0.2533|0.1877|0|8/4/6/7|0.6667/0.5333/0.5926|56.00|100.00|
|epoch-3|R→H|12|25.00|0.1214|0.1875|0.1465|0|3/2/2/5|0.6000/0.3750/0.4615|41.67|100.00|
|epoch-3|H→R|13|38.46|0.2083|0.2917|0.2292|0|5/2/4/2|0.7143/0.7143/0.7143|69.23|100.00|

### Per-class scores

|Condition|Scope|S|A|G|R|D|
|---|---|---|---|---|---|---|
|majority|All|10/13/0.462/0.600/0.522|5/0/0.000/0.000/0.000|2/12/0.167/1.000/0.286|2/0/0.000/0.000/0.000|6/0/0.000/0.000/0.000|
|majority|R→H|4/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|2/12/0.167/1.000/0.286|—|4/0/0.000/0.000/0.000|
|majority|H→R|6/13/0.462/1.000/0.632|3/0/0.000/0.000/0.000|—|2/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|
|zero-smolvlm2-minimal|All|10/25/0.400/1.000/0.571|5/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|6/0/0.000/0.000/0.000|
|zero-smolvlm2-minimal|R→H|4/12/0.333/1.000/0.500|2/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|—|4/0/0.000/0.000/0.000|
|zero-smolvlm2-minimal|H→R|6/13/0.462/1.000/0.632|3/0/0.000/0.000/0.000|—|2/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|
|zero-smolvlm2-domain-aware|All|10/13/0.308/0.400/0.348|5/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|6/12/0.167/0.333/0.222|
|zero-smolvlm2-domain-aware|R→H|4/12/0.333/1.000/0.500|2/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|—|4/0/0.000/0.000/0.000|
|zero-smolvlm2-domain-aware|H→R|6/1/0.000/0.000/0.000|3/0/0.000/0.000/0.000|—|2/0/0.000/0.000/0.000|2/12/0.167/1.000/0.286|
|zero-smolvlm2-observation-guided|All|10/25/0.400/1.000/0.571|5/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|6/0/0.000/0.000/0.000|
|zero-smolvlm2-observation-guided|R→H|4/12/0.333/1.000/0.500|2/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|—|4/0/0.000/0.000/0.000|
|zero-smolvlm2-observation-guided|H→R|6/13/0.462/1.000/0.632|3/0/0.000/0.000/0.000|—|2/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|
|zero-qwen3vl-minimal|All|10/25/0.400/1.000/0.571|5/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|6/0/0.000/0.000/0.000|
|zero-qwen3vl-minimal|R→H|4/12/0.333/1.000/0.500|2/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|—|4/0/0.000/0.000/0.000|
|zero-qwen3vl-minimal|H→R|6/13/0.462/1.000/0.632|3/0/0.000/0.000/0.000|—|2/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|
|zero-qwen3vl-domain-aware|All|10/25/0.400/1.000/0.571|5/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|6/0/0.000/0.000/0.000|
|zero-qwen3vl-domain-aware|R→H|4/12/0.333/1.000/0.500|2/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|—|4/0/0.000/0.000/0.000|
|zero-qwen3vl-domain-aware|H→R|6/13/0.462/1.000/0.632|3/0/0.000/0.000/0.000|—|2/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|
|zero-qwen3vl-observation-guided|All|10/23/0.391/0.900/0.545|5/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|2/2/0.000/0.000/0.000|6/0/0.000/0.000/0.000|
|zero-qwen3vl-observation-guided|R→H|4/12/0.333/1.000/0.500|2/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|—|4/0/0.000/0.000/0.000|
|zero-qwen3vl-observation-guided|H→R|6/11/0.455/0.833/0.588|3/0/0.000/0.000/0.000|—|2/2/0.000/0.000/0.000|2/0/0.000/0.000/0.000|
|zero-internvl3-minimal|All|10/25/0.400/1.000/0.571|5/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|6/0/0.000/0.000/0.000|
|zero-internvl3-minimal|R→H|4/12/0.333/1.000/0.500|2/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|—|4/0/0.000/0.000/0.000|
|zero-internvl3-minimal|H→R|6/13/0.462/1.000/0.632|3/0/0.000/0.000/0.000|—|2/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|
|zero-internvl3-domain-aware|All|10/25/0.400/1.000/0.571|5/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|6/0/0.000/0.000/0.000|
|zero-internvl3-domain-aware|R→H|4/12/0.333/1.000/0.500|2/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|—|4/0/0.000/0.000/0.000|
|zero-internvl3-domain-aware|H→R|6/13/0.462/1.000/0.632|3/0/0.000/0.000/0.000|—|2/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|
|zero-internvl3-observation-guided|All|10/25/0.400/1.000/0.571|5/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|6/0/0.000/0.000/0.000|
|zero-internvl3-observation-guided|R→H|4/12/0.333/1.000/0.500|2/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|—|4/0/0.000/0.000/0.000|
|zero-internvl3-observation-guided|H→R|6/13/0.462/1.000/0.632|3/0/0.000/0.000/0.000|—|2/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|
|LoRA-class|All|10/8/0.500/0.400/0.444|5/3/0.333/0.200/0.250|2/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|6/14/0.286/0.667/0.400|
|LoRA-class|R→H|4/5/0.600/0.750/0.667|2/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|—|4/7/0.429/0.750/0.545|
|LoRA-class|H→R|6/3/0.333/0.167/0.222|3/3/0.333/0.333/0.333|—|2/0/0.000/0.000/0.000|2/7/0.143/0.500/0.222|
|frames-8|All|10/23/0.391/0.900/0.545|5/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|6/2/0.000/0.000/0.000|
|frames-8|R→H|4/12/0.333/1.000/0.500|2/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|—|4/0/0.000/0.000/0.000|
|frames-8|H→R|6/11/0.455/0.833/0.588|3/0/0.000/0.000/0.000|—|2/0/0.000/0.000/0.000|2/2/0.000/0.000/0.000|
|frames-32|All|10/25/0.400/1.000/0.571|5/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|6/0/0.000/0.000/0.000|
|frames-32|R→H|4/12/0.333/1.000/0.500|2/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|—|4/0/0.000/0.000/0.000|
|frames-32|H→R|6/13/0.462/1.000/0.632|3/0/0.000/0.000/0.000|—|2/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|
|frames-64|All|10/25/0.400/1.000/0.571|5/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|6/0/0.000/0.000/0.000|
|frames-64|R→H|4/12/0.333/1.000/0.500|2/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|—|4/0/0.000/0.000/0.000|
|frames-64|H→R|6/13/0.462/1.000/0.632|3/0/0.000/0.000/0.000|—|2/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|
|reason-smolvlm2-minimal|All|10/25/0.400/1.000/0.571|5/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|6/0/0.000/0.000/0.000|
|reason-smolvlm2-minimal|R→H|4/12/0.333/1.000/0.500|2/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|—|4/0/0.000/0.000/0.000|
|reason-smolvlm2-minimal|H→R|6/13/0.462/1.000/0.632|3/0/0.000/0.000/0.000|—|2/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|
|reason-smolvlm2-reasoning|All|10/0/0.000/0.000/0.000|5/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|6/0/0.000/0.000/0.000|
|reason-smolvlm2-reasoning|R→H|4/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|—|4/0/0.000/0.000/0.000|
|reason-smolvlm2-reasoning|H→R|6/0/0.000/0.000/0.000|3/0/0.000/0.000/0.000|—|2/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|
|reason-smolvlm2-observation-guided|All|10/25/0.400/1.000/0.571|5/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|6/0/0.000/0.000/0.000|
|reason-smolvlm2-observation-guided|R→H|4/12/0.333/1.000/0.500|2/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|—|4/0/0.000/0.000/0.000|
|reason-smolvlm2-observation-guided|H→R|6/13/0.462/1.000/0.632|3/0/0.000/0.000/0.000|—|2/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|
|few-smolvlm2|All|10/0/0.000/0.000/0.000|5/0/0.000/0.000/0.000|2/12/0.167/1.000/0.286|2/0/0.000/0.000/0.000|6/13/0.154/0.333/0.211|
|few-smolvlm2|R→H|4/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|2/12/0.167/1.000/0.286|—|4/0/0.000/0.000/0.000|
|few-smolvlm2|H→R|6/0/0.000/0.000/0.000|3/0/0.000/0.000/0.000|—|2/0/0.000/0.000/0.000|2/13/0.154/1.000/0.267|
|few-qwen3vl|All|10/17/0.412/0.700/0.519|5/0/0.000/0.000/0.000|2/1/1.000/0.500/0.667|2/7/0.000/0.000/0.000|6/0/0.000/0.000/0.000|
|few-qwen3vl|R→H|4/11/0.364/1.000/0.533|2/0/0.000/0.000/0.000|2/1/1.000/0.500/0.667|—|4/0/0.000/0.000/0.000|
|few-qwen3vl|H→R|6/6/0.500/0.500/0.500|3/0/0.000/0.000/0.000|—|2/7/0.000/0.000/0.000|2/0/0.000/0.000/0.000|
|reason-internvl3-minimal|All|10/25/0.400/1.000/0.571|5/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|6/0/0.000/0.000/0.000|
|reason-internvl3-minimal|R→H|4/12/0.333/1.000/0.500|2/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|—|4/0/0.000/0.000/0.000|
|reason-internvl3-minimal|H→R|6/13/0.462/1.000/0.632|3/0/0.000/0.000/0.000|—|2/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|
|reason-internvl3-reasoning|All|10/25/0.400/1.000/0.571|5/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|6/0/0.000/0.000/0.000|
|reason-internvl3-reasoning|R→H|4/12/0.333/1.000/0.500|2/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|—|4/0/0.000/0.000/0.000|
|reason-internvl3-reasoning|H→R|6/13/0.462/1.000/0.632|3/0/0.000/0.000/0.000|—|2/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|
|reason-internvl3-observation-guided|All|10/25/0.400/1.000/0.571|5/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|6/0/0.000/0.000/0.000|
|reason-internvl3-observation-guided|R→H|4/12/0.333/1.000/0.500|2/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|—|4/0/0.000/0.000/0.000|
|reason-internvl3-observation-guided|H→R|6/13/0.462/1.000/0.632|3/0/0.000/0.000/0.000|—|2/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|
|reason-qwen3vl-minimal|All|10/25/0.400/1.000/0.571|5/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|6/0/0.000/0.000/0.000|
|reason-qwen3vl-minimal|R→H|4/12/0.333/1.000/0.500|2/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|—|4/0/0.000/0.000/0.000|
|reason-qwen3vl-minimal|H→R|6/13/0.462/1.000/0.632|3/0/0.000/0.000/0.000|—|2/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|
|reason-qwen3vl-reasoning|All|10/22/0.409/0.900/0.562|5/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|6/0/0.000/0.000/0.000|
|reason-qwen3vl-reasoning|R→H|4/9/0.333/0.750/0.462|2/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|—|4/0/0.000/0.000/0.000|
|reason-qwen3vl-reasoning|H→R|6/13/0.462/1.000/0.632|3/0/0.000/0.000/0.000|—|2/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|
|reason-qwen3vl-observation-guided|All|10/23/0.391/0.900/0.545|5/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|2/2/0.000/0.000/0.000|6/0/0.000/0.000/0.000|
|reason-qwen3vl-observation-guided|R→H|4/12/0.333/1.000/0.500|2/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|—|4/0/0.000/0.000/0.000|
|reason-qwen3vl-observation-guided|H→R|6/11/0.455/0.833/0.588|3/0/0.000/0.000/0.000|—|2/2/0.000/0.000/0.000|2/0/0.000/0.000/0.000|
|epoch-2|All|10/7/0.286/0.200/0.235|5/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|2/8/0.125/0.500/0.200|6/10/0.300/0.500/0.375|
|epoch-2|R→H|4/4/0.250/0.250/0.250|2/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|—|4/8/0.375/0.750/0.500|
|epoch-2|H→R|6/3/0.333/0.167/0.222|3/0/0.000/0.000/0.000|—|2/8/0.125/0.500/0.200|2/2/0.000/0.000/0.000|
|epoch-3|All|10/13/0.462/0.600/0.522|5/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|2/6/0.167/0.500/0.250|6/6/0.167/0.167/0.167|
|epoch-3|R→H|4/7/0.286/0.500/0.364|2/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|—|4/5/0.200/0.250/0.222|
|epoch-3|H→R|6/6/0.667/0.667/0.667|3/0/0.000/0.000/0.000|—|2/6/0.167/0.500/0.250|2/1/0.000/0.000/0.000|

### Confusion matrices

#### majority

|True ↓ / predicted →|S|A|G|R|D|I|
|---|---|---|---|---|---|---|
|S|6 (0,6)|0 (0,0)|4 (4,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|A|3 (0,3)|0 (0,0)|2 (2,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|G|0 (0,0)|0 (0,0)|2 (2,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|R|2 (0,2)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|D|2 (0,2)|0 (0,0)|4 (4,0)|0 (0,0)|0 (0,0)|0 (0,0)|

#### zero-smolvlm2-minimal

|True ↓ / predicted →|S|A|G|R|D|I|
|---|---|---|---|---|---|---|
|S|10 (4,6)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|A|5 (2,3)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|G|2 (2,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|R|2 (0,2)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|D|6 (4,2)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|

#### zero-smolvlm2-domain-aware

|True ↓ / predicted →|S|A|G|R|D|I|
|---|---|---|---|---|---|---|
|S|4 (4,0)|0 (0,0)|0 (0,0)|0 (0,0)|6 (0,6)|0 (0,0)|
|A|3 (2,1)|0 (0,0)|0 (0,0)|0 (0,0)|2 (0,2)|0 (0,0)|
|G|2 (2,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|R|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|2 (0,2)|0 (0,0)|
|D|4 (4,0)|0 (0,0)|0 (0,0)|0 (0,0)|2 (0,2)|0 (0,0)|

#### zero-smolvlm2-observation-guided

|True ↓ / predicted →|S|A|G|R|D|I|
|---|---|---|---|---|---|---|
|S|10 (4,6)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|A|5 (2,3)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|G|2 (2,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|R|2 (0,2)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|D|6 (4,2)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|

#### zero-qwen3vl-minimal

|True ↓ / predicted →|S|A|G|R|D|I|
|---|---|---|---|---|---|---|
|S|10 (4,6)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|A|5 (2,3)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|G|2 (2,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|R|2 (0,2)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|D|6 (4,2)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|

#### zero-qwen3vl-domain-aware

|True ↓ / predicted →|S|A|G|R|D|I|
|---|---|---|---|---|---|---|
|S|10 (4,6)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|A|5 (2,3)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|G|2 (2,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|R|2 (0,2)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|D|6 (4,2)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|

#### zero-qwen3vl-observation-guided

|True ↓ / predicted →|S|A|G|R|D|I|
|---|---|---|---|---|---|---|
|S|9 (4,5)|0 (0,0)|0 (0,0)|1 (0,1)|0 (0,0)|0 (0,0)|
|A|5 (2,3)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|G|2 (2,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|R|2 (0,2)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|D|5 (4,1)|0 (0,0)|0 (0,0)|1 (0,1)|0 (0,0)|0 (0,0)|

#### zero-internvl3-minimal

|True ↓ / predicted →|S|A|G|R|D|I|
|---|---|---|---|---|---|---|
|S|10 (4,6)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|A|5 (2,3)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|G|2 (2,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|R|2 (0,2)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|D|6 (4,2)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|

#### zero-internvl3-domain-aware

|True ↓ / predicted →|S|A|G|R|D|I|
|---|---|---|---|---|---|---|
|S|10 (4,6)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|A|5 (2,3)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|G|2 (2,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|R|2 (0,2)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|D|6 (4,2)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|

#### zero-internvl3-observation-guided

|True ↓ / predicted →|S|A|G|R|D|I|
|---|---|---|---|---|---|---|
|S|10 (4,6)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|A|5 (2,3)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|G|2 (2,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|R|2 (0,2)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|D|6 (4,2)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|

#### LoRA-class

|True ↓ / predicted →|S|A|G|R|D|I|
|---|---|---|---|---|---|---|
|S|4 (3,1)|2 (0,2)|0 (0,0)|0 (0,0)|4 (1,3)|0 (0,0)|
|A|1 (0,1)|1 (0,1)|0 (0,0)|0 (0,0)|3 (2,1)|0 (0,0)|
|G|1 (1,0)|0 (0,0)|0 (0,0)|0 (0,0)|1 (1,0)|0 (0,0)|
|R|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|2 (0,2)|0 (0,0)|
|D|2 (1,1)|0 (0,0)|0 (0,0)|0 (0,0)|4 (3,1)|0 (0,0)|

#### frames-8

|True ↓ / predicted →|S|A|G|R|D|I|
|---|---|---|---|---|---|---|
|S|9 (4,5)|0 (0,0)|0 (0,0)|0 (0,0)|1 (0,1)|0 (0,0)|
|A|5 (2,3)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|G|2 (2,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|R|1 (0,1)|0 (0,0)|0 (0,0)|0 (0,0)|1 (0,1)|0 (0,0)|
|D|6 (4,2)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|

#### frames-32

|True ↓ / predicted →|S|A|G|R|D|I|
|---|---|---|---|---|---|---|
|S|10 (4,6)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|A|5 (2,3)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|G|2 (2,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|R|2 (0,2)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|D|6 (4,2)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|

#### frames-64

|True ↓ / predicted →|S|A|G|R|D|I|
|---|---|---|---|---|---|---|
|S|10 (4,6)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|A|5 (2,3)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|G|2 (2,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|R|2 (0,2)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|D|6 (4,2)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|

#### reason-smolvlm2-minimal

|True ↓ / predicted →|S|A|G|R|D|I|
|---|---|---|---|---|---|---|
|S|10 (4,6)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|A|5 (2,3)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|G|2 (2,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|R|2 (0,2)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|D|6 (4,2)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|

#### reason-smolvlm2-reasoning

|True ↓ / predicted →|S|A|G|R|D|I|
|---|---|---|---|---|---|---|
|S|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|10 (4,6)|
|A|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|5 (2,3)|
|G|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|2 (2,0)|
|R|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|2 (0,2)|
|D|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|6 (4,2)|

#### reason-smolvlm2-observation-guided

|True ↓ / predicted →|S|A|G|R|D|I|
|---|---|---|---|---|---|---|
|S|10 (4,6)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|A|5 (2,3)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|G|2 (2,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|R|2 (0,2)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|D|6 (4,2)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|

#### few-smolvlm2

|True ↓ / predicted →|S|A|G|R|D|I|
|---|---|---|---|---|---|---|
|S|0 (0,0)|0 (0,0)|4 (4,0)|0 (0,0)|6 (0,6)|0 (0,0)|
|A|0 (0,0)|0 (0,0)|2 (2,0)|0 (0,0)|3 (0,3)|0 (0,0)|
|G|0 (0,0)|0 (0,0)|2 (2,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|R|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|2 (0,2)|0 (0,0)|
|D|0 (0,0)|0 (0,0)|4 (4,0)|0 (0,0)|2 (0,2)|0 (0,0)|

#### few-qwen3vl

|True ↓ / predicted →|S|A|G|R|D|I|
|---|---|---|---|---|---|---|
|S|7 (4,3)|0 (0,0)|0 (0,0)|3 (0,3)|0 (0,0)|0 (0,0)|
|A|3 (2,1)|0 (0,0)|0 (0,0)|2 (0,2)|0 (0,0)|0 (0,0)|
|G|1 (1,0)|0 (0,0)|1 (1,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|R|2 (0,2)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|D|4 (4,0)|0 (0,0)|0 (0,0)|2 (0,2)|0 (0,0)|0 (0,0)|

#### reason-internvl3-minimal

|True ↓ / predicted →|S|A|G|R|D|I|
|---|---|---|---|---|---|---|
|S|10 (4,6)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|A|5 (2,3)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|G|2 (2,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|R|2 (0,2)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|D|6 (4,2)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|

#### reason-internvl3-reasoning

|True ↓ / predicted →|S|A|G|R|D|I|
|---|---|---|---|---|---|---|
|S|10 (4,6)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|A|5 (2,3)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|G|2 (2,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|R|2 (0,2)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|D|6 (4,2)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|

#### reason-internvl3-observation-guided

|True ↓ / predicted →|S|A|G|R|D|I|
|---|---|---|---|---|---|---|
|S|10 (4,6)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|A|5 (2,3)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|G|2 (2,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|R|2 (0,2)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|D|6 (4,2)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|

#### reason-qwen3vl-minimal

|True ↓ / predicted →|S|A|G|R|D|I|
|---|---|---|---|---|---|---|
|S|10 (4,6)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|A|5 (2,3)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|G|2 (2,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|R|2 (0,2)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|D|6 (4,2)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|

#### reason-qwen3vl-reasoning

|True ↓ / predicted →|S|A|G|R|D|I|
|---|---|---|---|---|---|---|
|S|9 (3,6)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|1 (1,0)|
|A|5 (2,3)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|G|1 (1,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|1 (1,0)|
|R|2 (0,2)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|D|5 (3,2)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|1 (1,0)|

#### reason-qwen3vl-observation-guided

|True ↓ / predicted →|S|A|G|R|D|I|
|---|---|---|---|---|---|---|
|S|9 (4,5)|0 (0,0)|0 (0,0)|1 (0,1)|0 (0,0)|0 (0,0)|
|A|5 (2,3)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|G|2 (2,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|R|2 (0,2)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|D|5 (4,1)|0 (0,0)|0 (0,0)|1 (0,1)|0 (0,0)|0 (0,0)|

#### epoch-2

|True ↓ / predicted →|S|A|G|R|D|I|
|---|---|---|---|---|---|---|
|S|2 (1,1)|0 (0,0)|0 (0,0)|4 (0,4)|4 (3,1)|0 (0,0)|
|A|2 (1,1)|0 (0,0)|0 (0,0)|2 (0,2)|1 (1,0)|0 (0,0)|
|G|1 (1,0)|0 (0,0)|0 (0,0)|0 (0,0)|1 (1,0)|0 (0,0)|
|R|0 (0,0)|0 (0,0)|0 (0,0)|1 (0,1)|1 (0,1)|0 (0,0)|
|D|2 (1,1)|0 (0,0)|0 (0,0)|1 (0,1)|3 (3,0)|0 (0,0)|

#### epoch-3

|True ↓ / predicted →|S|A|G|R|D|I|
|---|---|---|---|---|---|---|
|S|6 (2,4)|0 (0,0)|0 (0,0)|2 (0,2)|2 (2,0)|0 (0,0)|
|A|2 (1,1)|0 (0,0)|0 (0,0)|2 (0,2)|1 (1,0)|0 (0,0)|
|G|1 (1,0)|0 (0,0)|0 (0,0)|0 (0,0)|1 (1,0)|0 (0,0)|
|R|0 (0,0)|0 (0,0)|0 (0,0)|1 (0,1)|1 (0,1)|0 (0,0)|
|D|4 (3,1)|0 (0,0)|0 (0,0)|1 (0,1)|1 (1,0)|0 (0,0)|

## Measured results — Test

### Classification overview

|Condition|Right/N (%)|Δ pp vs majority|Macro F1|Invalid|Success predictions|
|---|---|---|---|---|---|
|majority|6/25 (24.00)|+0.00|0.1377|0|14|
|zero-smolvlm2-minimal|6/25 (24.00)|+0.00|0.0774|0|24|
|zero-smolvlm2-domain-aware|8/25 (32.00)|+8.00|0.1619|0|11|
|zero-smolvlm2-observation-guided|8/25 (32.00)|+8.00|0.1628|0|22|
|zero-internvl3-minimal|7/25 (28.00)|+4.00|0.0875|0|25|
|zero-internvl3-domain-aware|7/25 (28.00)|+4.00|0.0875|0|25|
|zero-internvl3-observation-guided|7/25 (28.00)|+4.00|0.0875|0|25|
|zero-qwen3vl-minimal|7/25 (28.00)|+4.00|0.0875|0|25|
|zero-qwen3vl-domain-aware|7/25 (28.00)|+4.00|0.0875|0|25|
|zero-qwen3vl-observation-guided|8/25 (32.00)|+8.00|0.1903|0|24|
|lora-class|5/25 (20.00)|-4.00|0.1045|0|9|
|frames-8|9/25 (36.00)|+12.00|0.1846|0|19|
|frames-32|7/25 (28.00)|+4.00|0.0875|0|25|
|frames-64|7/25 (28.00)|+4.00|0.0875|0|25|
|reason-smolvlm2-minimal|6/25 (24.00)|+0.00|0.0774|0|24|
|reason-smolvlm2-reasoning|0/25 (0.00)|-24.00|0.0000|25|0|
|reason-smolvlm2-observation-guided|8/25 (32.00)|+8.00|0.1628|0|22|
|few-smolvlm2|7/25 (28.00)|+4.00|0.1568|0|0|
|few-qwen3vl|9/25 (36.00)|+12.00|0.2423|0|19|
|reason-internvl3-minimal|7/25 (28.00)|+4.00|0.0875|0|25|
|reason-internvl3-reasoning|7/25 (28.00)|+4.00|0.0875|0|25|
|reason-internvl3-observation-guided|7/25 (28.00)|+4.00|0.0875|0|25|
|reason-qwen3vl-minimal|7/25 (28.00)|+4.00|0.0875|0|25|
|reason-qwen3vl-reasoning|7/25 (28.00)|+4.00|0.0875|0|25|
|reason-qwen3vl-observation-guided|8/25 (32.00)|+8.00|0.1903|0|24|

### VQA overview

Scores show right/N (%). Invalid, uncertain and predicted N/A counts span all 175 responses. Question majority is derived from training annotations.

|Condition|Pooled|R→H|H→R|Δ pp vs question majority|Invalid|Uncertain|Pred N/A|
|---|---|---|---|---|---|---|---|
|Question majority|108/157 (68.79)|50/71 (70.42)|58/86 (67.44)|—|—|—|—|
|vqa-smolvlm2|86/157 (54.78)|38/71 (53.52)|48/86 (55.81)|-14.01|0|0|0|
|temporal-chronological|89/157 (56.69)|40/71 (56.34)|49/86 (56.98)|-12.10|0|0|0|
|temporal-reversed|88/157 (56.05)|39/71 (54.93)|49/86 (56.98)|-12.74|0|0|0|
|temporal-shuffled|87/157 (55.41)|39/71 (54.93)|48/86 (55.81)|-13.38|0|0|0|
|temporal-text-only|42/157 (26.75)|16/71 (22.54)|26/86 (30.23)|-42.04|111|0|0|
|lora-vqa|91/157 (57.96)|41/71 (57.75)|50/86 (58.14)|-10.83|0|0|0|
|vqa-internvl3|100/157 (63.69)|46/71 (64.79)|54/86 (62.79)|-5.10|0|0|0|
|vqa-qwen3vl|95/157 (60.51)|46/71 (64.79)|49/86 (56.98)|-8.28|0|0|0|

### Matched differences

Each row uses the same trial IDs and task on this split. Model comparisons use the same named condition but different checkpoints and processors. VQA N counts scored answers. Classification N counts recordings. Changed counts any label change, gains count previously incorrect answers now correct, and losses count the reverse. Paired change counts are supplied where verified; dashes mean unavailable. The three Qwen3-VL reasoning-runner prompts hold the 192-token budget fixed; zero-shot observation versus reasoning-runner observation holds wording fixed while comparing 16 versus 192 tokens. Two-shot versus zero-shot minimal adds demonstrations at a fixed generation budget.

|Contrast|Reference|Condition|N|Ref %|Cond %|Δ pp|Δ F1|Changed|Gains|Losses|
|---|---|---|---|---|---|---|---|---|---|---|
|Standard prompt|zero-smolvlm2-minimal|zero-smolvlm2-domain-aware|25|24.00|32.00|+8.00|+0.0845|—|—|—|
|Standard prompt|zero-smolvlm2-minimal|zero-smolvlm2-observation-guided|25|24.00|32.00|+8.00|+0.0853|—|—|—|
|Two-shot|zero-smolvlm2-minimal|few-smolvlm2|25|24.00|28.00|+4.00|+0.0794|—|—|—|
|Reasoning|reason-smolvlm2-minimal|reason-smolvlm2-observation-guided|25|24.00|32.00|+8.00|+0.0853|—|—|—|
|Reasoning|reason-smolvlm2-minimal|reason-smolvlm2-reasoning|25|24.00|0.00|-24.00|-0.0774|—|—|—|
|Standard prompt|zero-qwen3vl-minimal|zero-qwen3vl-domain-aware|25|28.00|28.00|+0.00|+0.0000|—|—|—|
|Standard prompt|zero-qwen3vl-minimal|zero-qwen3vl-observation-guided|25|28.00|32.00|+4.00|+0.1028|—|—|—|
|Reasoning|reason-qwen3vl-minimal|reason-qwen3vl-reasoning|25|28.00|28.00|+0.00|+0.0000|0|0|0|
|Standard prompt|zero-internvl3-minimal|zero-internvl3-domain-aware|25|28.00|28.00|+0.00|+0.0000|—|—|—|
|Standard prompt|zero-internvl3-minimal|zero-internvl3-observation-guided|25|28.00|28.00|+0.00|+0.0000|—|—|—|
|Reasoning|reason-internvl3-minimal|reason-internvl3-observation-guided|25|28.00|28.00|+0.00|+0.0000|—|—|—|
|Reasoning|reason-internvl3-minimal|reason-internvl3-reasoning|25|28.00|28.00|+0.00|+0.0000|—|—|—|
|LoRA|zero-smolvlm2-minimal|lora-class|25|24.00|20.00|-4.00|+0.0271|—|—|—|
|LoRA|vqa-smolvlm2|lora-vqa|157|54.78|57.96|+3.18|—|—|—|—|
|Frames|zero-smolvlm2-minimal|frames-8|25|24.00|36.00|+12.00|+0.1072|—|—|—|
|Frames|zero-smolvlm2-minimal|frames-32|25|24.00|28.00|+4.00|+0.0101|—|—|—|
|Frames|zero-smolvlm2-minimal|frames-64|25|24.00|28.00|+4.00|+0.0101|—|—|—|
|Temporal|temporal-chronological|temporal-reversed|157|56.69|56.05|-0.64|—|—|—|—|
|Temporal|temporal-chronological|temporal-shuffled|157|56.69|55.41|-1.27|—|—|—|—|
|Temporal|temporal-chronological|temporal-text-only|157|56.69|26.75|-29.94|—|—|—|—|
|Models|zero-smolvlm2-minimal|zero-qwen3vl-minimal|25|24.00|28.00|+4.00|+0.0101|—|—|—|
|Models|zero-smolvlm2-minimal|zero-internvl3-minimal|25|24.00|28.00|+4.00|+0.0101|—|—|—|
|Models|zero-qwen3vl-minimal|zero-internvl3-minimal|25|28.00|28.00|+0.00|+0.0000|—|—|—|
|Models|zero-smolvlm2-domain-aware|zero-qwen3vl-domain-aware|25|32.00|28.00|-4.00|-0.0744|—|—|—|
|Models|zero-smolvlm2-domain-aware|zero-internvl3-domain-aware|25|32.00|28.00|-4.00|-0.0744|—|—|—|
|Models|zero-qwen3vl-domain-aware|zero-internvl3-domain-aware|25|28.00|28.00|+0.00|+0.0000|—|—|—|
|Models|zero-smolvlm2-observation-guided|zero-qwen3vl-observation-guided|25|32.00|32.00|+0.00|+0.0276|—|—|—|
|Models|zero-smolvlm2-observation-guided|zero-internvl3-observation-guided|25|32.00|28.00|-4.00|-0.0753|—|—|—|
|Models|zero-qwen3vl-observation-guided|zero-internvl3-observation-guided|25|32.00|28.00|-4.00|-0.1028|—|—|—|
|Models|vqa-smolvlm2|vqa-qwen3vl|157|54.78|60.51|+5.73|—|—|—|—|
|Models|vqa-smolvlm2|vqa-internvl3|157|54.78|63.69|+8.92|—|—|—|—|
|Models|vqa-qwen3vl|vqa-internvl3|157|60.51|63.69|+3.18|—|—|—|—|
|Models|reason-smolvlm2-minimal|reason-qwen3vl-minimal|25|24.00|28.00|+4.00|+0.0101|—|—|—|
|Models|reason-smolvlm2-minimal|reason-internvl3-minimal|25|24.00|28.00|+4.00|+0.0101|—|—|—|
|Models|reason-qwen3vl-minimal|reason-internvl3-minimal|25|28.00|28.00|+0.00|+0.0000|—|—|—|
|Models|reason-smolvlm2-observation-guided|reason-internvl3-observation-guided|25|32.00|28.00|-4.00|-0.0753|—|—|—|
|Models|reason-smolvlm2-reasoning|reason-qwen3vl-reasoning|25|0.00|28.00|+28.00|+0.0875|25|7|0|
|Models|reason-smolvlm2-reasoning|reason-internvl3-reasoning|25|0.00|28.00|+28.00|+0.0875|—|—|—|
|Models|reason-qwen3vl-reasoning|reason-internvl3-reasoning|25|28.00|28.00|+0.00|+0.0000|0|0|0|
|Reasoning|reason-qwen3vl-minimal|reason-qwen3vl-observation-guided|25|28.00|32.00|+4.00|+0.1028|1|1|0|
|Reasoning|reason-qwen3vl-observation-guided|reason-qwen3vl-reasoning|25|32.00|28.00|-4.00|-0.1028|1|0|1|
|Token budget|zero-qwen3vl-observation-guided|reason-qwen3vl-observation-guided|25|32.00|32.00|+0.00|+0.0000|0|0|0|
|Two-shot|zero-qwen3vl-minimal|few-qwen3vl|25|28.00|36.00|+8.00|+0.1548|6|3|1|
|Two-shot|majority|few-qwen3vl|25|24.00|36.00|+12.00|+0.1046|15|6|3|
|Models|reason-smolvlm2-observation-guided|reason-qwen3vl-observation-guided|25|32.00|32.00|+0.00|+0.0276|4|2|2|
|Models|reason-internvl3-observation-guided|reason-qwen3vl-observation-guided|25|28.00|32.00|+4.00|+0.1028|1|1|0|
|Models|few-smolvlm2|few-qwen3vl|25|28.00|36.00|+8.00|+0.0855|24|9|7|

### Question results

All rows have 25 trials. Missing and inapplicable target counts appear in the annotation table. Δ pp uses chronological for temporal rows and pretrained SmolVLM2 VQA for other rows. Invalid, uncertain and predicted N/A cover all 25 responses.

|Condition|Q|Right/N (%)|R→H|H→R|Δ pp|Invalid|Uncertain|Pred N/A|
|---|---|---|---|---|---|---|---|---|
|vqa-smolvlm2|Q1|19/25 (76.00)|7/11 (63.64)|12/14 (85.71)|—|0|0|0|
|vqa-smolvlm2|Q2|21/25 (84.00)|11/11 (100.00)|10/14 (71.43)|—|0|0|0|
|vqa-smolvlm2|Q3|13/25 (52.00)|5/11 (45.45)|8/14 (57.14)|—|0|0|0|
|vqa-smolvlm2|Q4|12/24 (50.00)|5/11 (45.45)|7/13 (53.85)|—|0|0|0|
|vqa-smolvlm2|Q5|11/24 (45.83)|4/11 (36.36)|7/13 (53.85)|—|0|0|0|
|vqa-smolvlm2|Q6|10/25 (40.00)|6/11 (54.55)|4/14 (28.57)|—|0|0|0|
|vqa-smolvlm2|Q7|0/9 (0.00)|0/5 (0.00)|0/4 (0.00)|—|0|0|0|
|temporal-chronological|Q1|19/25 (76.00)|7/11 (63.64)|12/14 (85.71)|—|0|0|0|
|temporal-chronological|Q2|19/25 (76.00)|10/11 (90.91)|9/14 (64.29)|—|0|0|0|
|temporal-chronological|Q3|13/25 (52.00)|5/11 (45.45)|8/14 (57.14)|—|0|0|0|
|temporal-chronological|Q4|12/24 (50.00)|5/11 (45.45)|7/13 (53.85)|—|0|0|0|
|temporal-chronological|Q5|18/24 (75.00)|9/11 (81.82)|9/13 (69.23)|—|0|0|0|
|temporal-chronological|Q6|8/25 (32.00)|4/11 (36.36)|4/14 (28.57)|—|0|0|0|
|temporal-chronological|Q7|0/9 (0.00)|0/5 (0.00)|0/4 (0.00)|—|0|0|0|
|temporal-reversed|Q1|19/25 (76.00)|7/11 (63.64)|12/14 (85.71)|+0.00|0|0|0|
|temporal-reversed|Q2|17/25 (68.00)|9/11 (81.82)|8/14 (57.14)|-8.00|0|0|0|
|temporal-reversed|Q3|13/25 (52.00)|5/11 (45.45)|8/14 (57.14)|+0.00|0|0|0|
|temporal-reversed|Q4|12/24 (50.00)|5/11 (45.45)|7/13 (53.85)|+0.00|0|0|0|
|temporal-reversed|Q5|17/24 (70.83)|8/11 (72.73)|9/13 (69.23)|-4.17|0|0|0|
|temporal-reversed|Q6|10/25 (40.00)|5/11 (45.45)|5/14 (35.71)|+8.00|0|0|0|
|temporal-reversed|Q7|0/9 (0.00)|0/5 (0.00)|0/4 (0.00)|+0.00|0|0|0|
|temporal-shuffled|Q1|19/25 (76.00)|7/11 (63.64)|12/14 (85.71)|+0.00|0|0|0|
|temporal-shuffled|Q2|18/25 (72.00)|10/11 (90.91)|8/14 (57.14)|-4.00|0|0|0|
|temporal-shuffled|Q3|13/25 (52.00)|5/11 (45.45)|8/14 (57.14)|+0.00|0|0|0|
|temporal-shuffled|Q4|12/24 (50.00)|5/11 (45.45)|7/13 (53.85)|+0.00|0|0|0|
|temporal-shuffled|Q5|16/24 (66.67)|8/11 (72.73)|8/13 (61.54)|-8.33|0|0|0|
|temporal-shuffled|Q6|8/25 (32.00)|4/11 (36.36)|4/14 (28.57)|+0.00|0|0|0|
|temporal-shuffled|Q7|1/9 (11.11)|0/5 (0.00)|1/4 (25.00)|+11.11|0|0|0|
|temporal-text-only|Q1|12/25 (48.00)|0/11 (0.00)|12/14 (85.71)|-28.00|11|0|0|
|temporal-text-only|Q2|21/25 (84.00)|11/11 (100.00)|10/14 (71.43)|+8.00|0|0|0|
|temporal-text-only|Q3|0/25 (0.00)|0/11 (0.00)|0/14 (0.00)|-52.00|25|0|0|
|temporal-text-only|Q4|5/24 (20.83)|5/11 (45.45)|0/13 (0.00)|-29.17|14|0|0|
|temporal-text-only|Q5|4/24 (16.67)|0/11 (0.00)|4/13 (30.77)|-58.33|11|0|0|
|temporal-text-only|Q6|0/25 (0.00)|0/11 (0.00)|0/14 (0.00)|-32.00|25|0|0|
|temporal-text-only|Q7|0/9 (0.00)|0/5 (0.00)|0/4 (0.00)|+0.00|25|0|0|
|lora-vqa|Q1|19/25 (76.00)|7/11 (63.64)|12/14 (85.71)|+0.00|0|0|0|
|lora-vqa|Q2|21/25 (84.00)|11/11 (100.00)|10/14 (71.43)|+0.00|0|0|0|
|lora-vqa|Q3|13/25 (52.00)|5/11 (45.45)|8/14 (57.14)|+0.00|0|0|0|
|lora-vqa|Q4|12/24 (50.00)|5/11 (45.45)|7/13 (53.85)|+0.00|0|0|0|
|lora-vqa|Q5|8/24 (33.33)|4/11 (36.36)|4/13 (30.77)|-12.50|0|0|0|
|lora-vqa|Q6|9/25 (36.00)|4/11 (36.36)|5/14 (35.71)|-4.00|0|0|0|
|lora-vqa|Q7|9/9 (100.00)|5/5 (100.00)|4/4 (100.00)|+100.00|0|0|0|
|vqa-internvl3|Q1|19/25 (76.00)|7/11 (63.64)|12/14 (85.71)|+0.00|0|0|0|
|vqa-internvl3|Q2|21/25 (84.00)|11/11 (100.00)|10/14 (71.43)|+0.00|0|0|0|
|vqa-internvl3|Q3|12/25 (48.00)|5/11 (45.45)|7/14 (50.00)|-4.00|0|0|0|
|vqa-internvl3|Q4|12/24 (50.00)|5/11 (45.45)|7/13 (53.85)|+0.00|0|0|0|
|vqa-internvl3|Q5|18/24 (75.00)|9/11 (81.82)|9/13 (69.23)|+29.17|0|0|0|
|vqa-internvl3|Q6|9/25 (36.00)|4/11 (36.36)|5/14 (35.71)|-4.00|0|0|0|
|vqa-internvl3|Q7|9/9 (100.00)|5/5 (100.00)|4/4 (100.00)|+100.00|0|0|0|
|vqa-qwen3vl|Q1|14/25 (56.00)|6/11 (54.55)|8/14 (57.14)|-20.00|0|0|0|
|vqa-qwen3vl|Q2|21/25 (84.00)|11/11 (100.00)|10/14 (71.43)|+0.00|0|0|0|
|vqa-qwen3vl|Q3|14/25 (56.00)|6/11 (54.55)|8/14 (57.14)|+4.00|0|0|0|
|vqa-qwen3vl|Q4|12/24 (50.00)|5/11 (45.45)|7/13 (53.85)|+0.00|0|0|0|
|vqa-qwen3vl|Q5|16/24 (66.67)|9/11 (81.82)|7/13 (53.85)|+20.83|0|0|0|
|vqa-qwen3vl|Q6|9/25 (36.00)|4/11 (36.36)|5/14 (35.71)|-4.00|0|0|0|
|vqa-qwen3vl|Q7|9/9 (100.00)|5/5 (100.00)|4/4 (100.00)|+100.00|0|0|0|

### VQA confusion matrices on known targets

Each row gives counts for a single true answer, pooled across questions. U means uncertain and I means invalid. These counts exclude all missing and inapplicable targets.

|Condition|True|N|Pred yes|Pred no|U|Pred N/A|I|
|---|---|---|---|---|---|---|---|
|vqa-smolvlm2|yes|89|74|15|0|0|0|
|vqa-smolvlm2|no|68|56|12|0|0|0|
|temporal-chronological|yes|89|71|18|0|0|0|
|temporal-chronological|no|68|50|18|0|0|0|
|temporal-reversed|yes|89|71|18|0|0|0|
|temporal-reversed|no|68|51|17|0|0|0|
|temporal-shuffled|yes|89|71|18|0|0|0|
|temporal-shuffled|no|68|52|16|0|0|0|
|temporal-text-only|yes|89|42|0|0|0|47|
|temporal-text-only|no|68|21|0|0|0|47|
|lora-vqa|yes|89|88|1|0|0|0|
|lora-vqa|no|68|65|3|0|0|0|
|vqa-internvl3|yes|89|81|8|0|0|0|
|vqa-internvl3|no|68|49|19|0|0|0|
|vqa-qwen3vl|yes|89|78|11|0|0|0|
|vqa-qwen3vl|no|68|51|17|0|0|0|

### Computational performance

|Condition|Timed N|Prep mean s|Gen mean s|Total mean s|Median s|P95 s|GPU MiB|RSS MiB|Job s|
|---|---|---|---|---|---|---|---|---|---|
|majority|0|–|–|–|–|–|—|501.46|8.378|
|zero-smolvlm2-minimal|25|0.1822|0.9060|1.0884|1.0697|1.0933|4741.62|8788.33|41.975|
|zero-smolvlm2-domain-aware|25|0.1816|0.9089|1.0906|1.0810|1.0865|4761.29|8790.73|40.643|
|zero-smolvlm2-observation-guided|25|0.1765|0.9048|1.0814|1.0670|1.0867|4757.26|8791.91|40.424|
|zero-internvl3-minimal|25|0.0840|1.0288|1.1129|1.0957|1.0987|4441.80|4914.74|39.331|
|zero-internvl3-domain-aware|25|0.0879|1.0308|1.1188|1.1022|1.1054|4442.00|4920.91|39.369|
|zero-internvl3-observation-guided|25|0.0831|1.0311|1.1144|1.0976|1.0996|4441.96|4913.46|39.318|
|zero-qwen3vl-minimal|25|0.0775|37.3713|37.4489|37.4244|37.5937|4541.80|4989.53|947.324|
|zero-qwen3vl-domain-aware|25|0.0786|37.5414|37.6202|37.6046|37.6508|4550.78|4992.99|952.812|
|zero-qwen3vl-observation-guided|25|0.0784|37.2610|37.3395|37.2963|37.5869|4548.90|4993.41|945.730|
|vqa-smolvlm2|175|0.1817|0.9080|1.0898|1.0915|1.0960|4751.35|8753.48|205.596|
|temporal-chronological|175|0.1879|0.9117|1.0998|1.0987|1.1019|4751.20|8757.19|207.648|
|temporal-reversed|175|0.1872|0.9093|1.0967|1.0973|1.1009|4751.20|8760.05|206.943|
|temporal-shuffled|175|0.1805|0.9113|1.0920|1.0901|1.0960|4751.20|8760.00|206.243|
|temporal-text-only|175|0.0005|0.1068|0.1075|0.1391|0.1539|4325.22|8754.59|28.364|
|lora-class|25|0.1849|0.9264|1.1115|1.0963|1.1526|4747.62|8788.48|43.197|
|lora-vqa|175|0.1827|0.9145|1.0974|1.0956|1.0985|4757.35|8758.55|207.228|
|frames-8|25|0.0770|0.4881|0.5652|0.5494|0.5701|4571.09|8789.23|26.638|
|frames-32|25|0.3679|1.7829|2.1509|2.1388|2.1492|5154.79|8788.91|69.186|
|frames-64|25|0.7498|3.5515|4.3014|4.2852|4.3009|5980.35|8785.82|124.708|
|reason-smolvlm2-minimal|25|0.1828|0.8984|1.0813|1.0697|1.0878|4741.62|8787.85|40.102|
|reason-smolvlm2-reasoning|25|0.1846|1.3585|1.5432|1.5361|1.5451|4765.48|8787.59|51.766|
|reason-smolvlm2-observation-guided|25|0.1832|0.9083|1.0916|1.0754|1.0938|4757.26|8789.85|40.526|
|few-smolvlm2|25|0.3667|1.8067|2.1736|2.1420|2.2213|5204.28|8860.96|72.393|
|few-qwen3vl|25|0.169|74.619|74.789|74.774|74.878|5020.5|5065.0|1885.4|
|vqa-internvl3|175|0.0908|1.0302|1.1212|1.1195|1.1223|4441.86|4891.48|208.585|
|reason-internvl3-minimal|25|0.0835|1.0296|1.1132|1.0957|1.0995|4441.80|4914.01|39.144|
|reason-internvl3-reasoning|25|0.0893|1.4299|1.5193|1.4884|1.6998|4442.07|4922.70|49.350|
|reason-internvl3-observation-guided|25|0.0905|1.0314|1.1220|1.1044|1.1057|4441.96|4926.86|39.404|
|vqa-qwen3vl|175|0.0778|37.2605|37.3385|37.3125|37.4836|4544.64|4960.00|6545.877|
|reason-qwen3vl-minimal|25|0.0802|37.2348|37.3152|37.2358|37.7801|4541.80|4993.48|944.608|
|reason-qwen3vl-reasoning|25|0.0788|38.9286|39.0078|38.9419|39.8348|4554.54|4988.53|986.853|
|reason-qwen3vl-observation-guided|25|0.078|37.382|37.460|37.449|37.488|4548.9|4983.4|948.2|

#### Qwen3-VL inference cost contrasts

|Reference|Condition|Δ median s|Time ratio|Δ GPU MiB|
|---|---|---|---|---|
|reason-qwen3vl-minimal|reason-qwen3vl-observation-guided|+0.214|1.01×|+7.10|
|reason-qwen3vl-minimal|reason-qwen3vl-reasoning|+1.706|1.05×|+12.75|
|zero-qwen3vl-observation-guided|reason-qwen3vl-observation-guided|+0.153|1.00×|+0.00|
|zero-qwen3vl-minimal|few-qwen3vl|+37.350|2.00×|+478.73|

Time ratio is condition median divided by reference median. Two-shot changes both visual and textual context; timings cannot isolate their separate costs. New timing entries use the precision available in the final campaign export.

### Overall and directional scores

|Condition|Scope|N|Acc %|Macro P|Macro R|Macro F1|Invalid|Binary TP/FP/TN/FN|Binary P/R/F1|Binary acc %|Coverage %|
|---|---|---|---|---|---|---|---|---|---|---|---|
|majority|All|25|24.00|0.0935|0.3143|0.1377|0|8/3/4/10|0.7273/0.4444/0.5517|48.00|100.00|
|majority|R→H|11|18.18|0.0455|0.2500|0.0769|0|8/3/0/0|0.7273/1.0000/0.8421|72.73|100.00|
|majority|H→R|14|28.57|0.0714|0.2500|0.1111|0|0/0/4/10|0.0000/0.0000/0.0000|28.57|100.00|
|zero-smolvlm2-minimal|All|25|24.00|0.0500|0.1714|0.0774|0|0/1/6/18|0.0000/0.0000/0.0000|24.00|100.00|
|zero-smolvlm2-minimal|R→H|11|27.27|0.0682|0.2500|0.1071|0|0/0/3/8|0.0000/0.0000/0.0000|27.27|100.00|
|zero-smolvlm2-minimal|H→R|14|21.43|0.0577|0.1875|0.0882|0|0/1/3/10|0.0000/0.0000/0.0000|21.43|100.00|
|zero-smolvlm2-domain-aware|All|25|32.00|0.1260|0.2286|0.1619|0|10/4/3/8|0.7143/0.5556/0.6250|52.00|100.00|
|zero-smolvlm2-domain-aware|R→H|11|27.27|0.0682|0.2500|0.1071|0|0/0/3/8|0.0000/0.0000/0.0000|27.27|100.00|
|zero-smolvlm2-domain-aware|H→R|14|35.71|0.0893|0.2500|0.1316|0|10/4/0/0|0.7143/1.0000/0.8333|71.43|100.00|
|zero-smolvlm2-observation-guided|All|25|32.00|0.1879|0.2286|0.1628|0|2/1/6/16|0.6667/0.1111/0.1905|32.00|100.00|
|zero-smolvlm2-observation-guided|R→H|11|27.27|0.0682|0.2500|0.1071|0|0/0/3/8|0.0000/0.0000/0.0000|27.27|100.00|
|zero-smolvlm2-observation-guided|H→R|14|35.71|0.2348|0.2875|0.2250|0|2/1/3/8|0.6667/0.2000/0.3077|35.71|100.00|
|zero-internvl3-minimal|All|25|28.00|0.0560|0.2000|0.0875|0|0/0/7/18|0.0000/0.0000/0.0000|28.00|100.00|
|zero-internvl3-minimal|R→H|11|27.27|0.0682|0.2500|0.1071|0|0/0/3/8|0.0000/0.0000/0.0000|27.27|100.00|
|zero-internvl3-minimal|H→R|14|28.57|0.0714|0.2500|0.1111|0|0/0/4/10|0.0000/0.0000/0.0000|28.57|100.00|
|zero-internvl3-domain-aware|All|25|28.00|0.0560|0.2000|0.0875|0|0/0/7/18|0.0000/0.0000/0.0000|28.00|100.00|
|zero-internvl3-domain-aware|R→H|11|27.27|0.0682|0.2500|0.1071|0|0/0/3/8|0.0000/0.0000/0.0000|27.27|100.00|
|zero-internvl3-domain-aware|H→R|14|28.57|0.0714|0.2500|0.1111|0|0/0/4/10|0.0000/0.0000/0.0000|28.57|100.00|
|zero-internvl3-observation-guided|All|25|28.00|0.0560|0.2000|0.0875|0|0/0/7/18|0.0000/0.0000/0.0000|28.00|100.00|
|zero-internvl3-observation-guided|R→H|11|27.27|0.0682|0.2500|0.1071|0|0/0/3/8|0.0000/0.0000/0.0000|27.27|100.00|
|zero-internvl3-observation-guided|H→R|14|28.57|0.0714|0.2500|0.1111|0|0/0/4/10|0.0000/0.0000/0.0000|28.57|100.00|
|zero-qwen3vl-minimal|All|25|28.00|0.0560|0.2000|0.0875|0|0/0/7/18|0.0000/0.0000/0.0000|28.00|100.00|
|zero-qwen3vl-minimal|R→H|11|27.27|0.0682|0.2500|0.1071|0|0/0/3/8|0.0000/0.0000/0.0000|27.27|100.00|
|zero-qwen3vl-minimal|H→R|14|28.57|0.0714|0.2500|0.1111|0|0/0/4/10|0.0000/0.0000/0.0000|28.57|100.00|
|zero-qwen3vl-domain-aware|All|25|28.00|0.0560|0.2000|0.0875|0|0/0/7/18|0.0000/0.0000/0.0000|28.00|100.00|
|zero-qwen3vl-domain-aware|R→H|11|27.27|0.0682|0.2500|0.1071|0|0/0/3/8|0.0000/0.0000/0.0000|27.27|100.00|
|zero-qwen3vl-domain-aware|H→R|14|28.57|0.0714|0.2500|0.1111|0|0/0/4/10|0.0000/0.0000/0.0000|28.57|100.00|
|zero-qwen3vl-observation-guided|All|25|32.00|0.2583|0.2667|0.1903|0|1/0/7/17|1.0000/0.0556/0.1053|32.00|100.00|
|zero-qwen3vl-observation-guided|R→H|11|27.27|0.0682|0.2500|0.1071|0|0/0/3/8|0.0000/0.0000/0.0000|27.27|100.00|
|zero-qwen3vl-observation-guided|H→R|14|35.71|0.3269|0.3333|0.2426|0|1/0/4/9|1.0000/0.1000/0.1818|35.71|100.00|
|lora-class|All|25|20.00|0.0844|0.1429|0.1045|0|11/5/2/7|0.6875/0.6111/0.6471|52.00|100.00|
|lora-class|R→H|11|18.18|0.0714|0.1667|0.1000|0|3/1/2/5|0.7500/0.3750/0.5000|45.45|100.00|
|lora-class|H→R|14|21.43|0.0682|0.1500|0.0938|0|8/4/0/2|0.6667/0.8000/0.7273|57.14|100.00|
|frames-8|All|25|36.00|0.1632|0.2571|0.1846|0|5/1/6/13|0.8333/0.2778/0.4167|44.00|100.00|
|frames-8|R→H|11|27.27|0.0682|0.2500|0.1071|0|0/0/3/8|0.0000/0.0000/0.0000|27.27|100.00|
|frames-8|H→R|14|42.86|0.2188|0.3375|0.2614|0|5/1/3/5|0.8333/0.5000/0.6250|57.14|100.00|
|frames-32|All|25|28.00|0.0560|0.2000|0.0875|0|0/0/7/18|0.0000/0.0000/0.0000|28.00|100.00|
|frames-32|R→H|11|27.27|0.0682|0.2500|0.1071|0|0/0/3/8|0.0000/0.0000/0.0000|27.27|100.00|
|frames-32|H→R|14|28.57|0.0714|0.2500|0.1111|0|0/0/4/10|0.0000/0.0000/0.0000|28.57|100.00|
|frames-64|All|25|28.00|0.0560|0.2000|0.0875|0|0/0/7/18|0.0000/0.0000/0.0000|28.00|100.00|
|frames-64|R→H|11|27.27|0.0682|0.2500|0.1071|0|0/0/3/8|0.0000/0.0000/0.0000|27.27|100.00|
|frames-64|H→R|14|28.57|0.0714|0.2500|0.1111|0|0/0/4/10|0.0000/0.0000/0.0000|28.57|100.00|
|reason-smolvlm2-minimal|All|25|24.00|0.0500|0.1714|0.0774|0|0/1/6/18|0.0000/0.0000/0.0000|24.00|100.00|
|reason-smolvlm2-minimal|R→H|11|27.27|0.0682|0.2500|0.1071|0|0/0/3/8|0.0000/0.0000/0.0000|27.27|100.00|
|reason-smolvlm2-minimal|H→R|14|21.43|0.0577|0.1875|0.0882|0|0/1/3/10|0.0000/0.0000/0.0000|21.43|100.00|
|reason-smolvlm2-reasoning|All|25|0.00|0.0000|0.0000|0.0000|25|0/0/0/18|0.0000/0.0000/0.0000|0.00|0.00|
|reason-smolvlm2-reasoning|R→H|11|0.00|0.0000|0.0000|0.0000|11|0/0/0/8|0.0000/0.0000/0.0000|0.00|0.00|
|reason-smolvlm2-reasoning|H→R|14|0.00|0.0000|0.0000|0.0000|14|0/0/0/10|0.0000/0.0000/0.0000|0.00|0.00|
|reason-smolvlm2-observation-guided|All|25|32.00|0.1879|0.2286|0.1628|0|2/1/6/16|0.6667/0.1111/0.1905|32.00|100.00|
|reason-smolvlm2-observation-guided|R→H|11|27.27|0.0682|0.2500|0.1071|0|0/0/3/8|0.0000/0.0000/0.0000|27.27|100.00|
|reason-smolvlm2-observation-guided|H→R|14|35.71|0.2348|0.2875|0.2250|0|2/1/3/8|0.6667/0.2000/0.3077|35.71|100.00|
|few-smolvlm2|All|25|28.00|0.1078|0.3429|0.1568|0|18/7/0/0|0.7200/1.0000/0.8372|72.00|100.00|
|few-smolvlm2|R→H|11|18.18|0.0455|0.2500|0.0769|0|8/3/0/0|0.7273/1.0000/0.8421|72.73|100.00|
|few-smolvlm2|H→R|14|35.71|0.0893|0.2500|0.1316|0|10/4/0/0|0.7143/1.0000/0.8333|71.43|100.00|
|few-qwen3vl|All|25|36.00|0.1832|0.3714|0.2423|0|5/1/6/13|0.8333/0.2778/0.4167|44.00|100.00|
|few-qwen3vl|R→H|11|27.27|0.0750|0.2500|0.1154|0|1/0/3/7|1.0000/0.1250/0.2222|36.36|100.00|
|few-qwen3vl|H→R|14|42.86|0.2333|0.4375|0.3029|0|4/1/3/6|0.8000/0.4000/0.5333|50.00|100.00|
|reason-internvl3-minimal|All|25|28.00|0.0560|0.2000|0.0875|0|0/0/7/18|0.0000/0.0000/0.0000|28.00|100.00|
|reason-internvl3-minimal|R→H|11|27.27|0.0682|0.2500|0.1071|0|0/0/3/8|0.0000/0.0000/0.0000|27.27|100.00|
|reason-internvl3-minimal|H→R|14|28.57|0.0714|0.2500|0.1111|0|0/0/4/10|0.0000/0.0000/0.0000|28.57|100.00|
|reason-internvl3-reasoning|All|25|28.00|0.0560|0.2000|0.0875|0|0/0/7/18|0.0000/0.0000/0.0000|28.00|100.00|
|reason-internvl3-reasoning|R→H|11|27.27|0.0682|0.2500|0.1071|0|0/0/3/8|0.0000/0.0000/0.0000|27.27|100.00|
|reason-internvl3-reasoning|H→R|14|28.57|0.0714|0.2500|0.1111|0|0/0/4/10|0.0000/0.0000/0.0000|28.57|100.00|
|reason-internvl3-observation-guided|All|25|28.00|0.0560|0.2000|0.0875|0|0/0/7/18|0.0000/0.0000/0.0000|28.00|100.00|
|reason-internvl3-observation-guided|R→H|11|27.27|0.0682|0.2500|0.1071|0|0/0/3/8|0.0000/0.0000/0.0000|27.27|100.00|
|reason-internvl3-observation-guided|H→R|14|28.57|0.0714|0.2500|0.1111|0|0/0/4/10|0.0000/0.0000/0.0000|28.57|100.00|
|reason-qwen3vl-minimal|All|25|28.00|0.0560|0.2000|0.0875|0|0/0/7/18|0.0000/0.0000/0.0000|28.00|100.00|
|reason-qwen3vl-minimal|R→H|11|27.27|0.0682|0.2500|0.1071|0|0/0/3/8|0.0000/0.0000/0.0000|27.27|100.00|
|reason-qwen3vl-minimal|H→R|14|28.57|0.0714|0.2500|0.1111|0|0/0/4/10|0.0000/0.0000/0.0000|28.57|100.00|
|reason-qwen3vl-reasoning|All|25|28.00|0.0560|0.2000|0.0875|0|0/0/7/18|0.0000/0.0000/0.0000|28.00|100.00|
|reason-qwen3vl-reasoning|R→H|11|27.27|0.0682|0.2500|0.1071|0|0/0/3/8|0.0000/0.0000/0.0000|27.27|100.00|
|reason-qwen3vl-reasoning|H→R|14|28.57|0.0714|0.2500|0.1111|0|0/0/4/10|0.0000/0.0000/0.0000|28.57|100.00|
|reason-qwen3vl-observation-guided|All|25|32.00|0.2583|0.2667|0.1903|0|1/0/7/17|1.0000/0.0556/0.1053|32.00|100.00|
|reason-qwen3vl-observation-guided|R→H|11|27.27|0.0682|0.2500|0.1071|0|0/0/3/8|0.0000/0.0000/0.0000|27.27|100.00|
|reason-qwen3vl-observation-guided|H→R|14|35.71|0.3269|0.3333|0.2426|0|1/0/4/9|1.0000/0.1000/0.1818|35.71|100.00|

### Per-class scores

|Condition|Scope|S|A|G|R|D|
|---|---|---|---|---|---|---|
|majority|All|7/14/0.286/0.571/0.381|6/0/0.000/0.000/0.000|2/11/0.182/1.000/0.308|3/0/0.000/0.000/0.000|7/0/0.000/0.000/0.000|
|majority|R→H|3/0/0.000/0.000/0.000|4/0/0.000/0.000/0.000|2/11/0.182/1.000/0.308|—|2/0/0.000/0.000/0.000|
|majority|H→R|4/14/0.286/1.000/0.444|2/0/0.000/0.000/0.000|—|3/0/0.000/0.000/0.000|5/0/0.000/0.000/0.000|
|zero-smolvlm2-minimal|All|7/24/0.250/0.857/0.387|6/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|3/0/0.000/0.000/0.000|7/1/0.000/0.000/0.000|
|zero-smolvlm2-minimal|R→H|3/11/0.273/1.000/0.429|4/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|—|2/0/0.000/0.000/0.000|
|zero-smolvlm2-minimal|H→R|4/13/0.231/0.750/0.353|2/0/0.000/0.000/0.000|—|3/0/0.000/0.000/0.000|5/1/0.000/0.000/0.000|
|zero-smolvlm2-domain-aware|All|7/11/0.273/0.429/0.333|6/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|3/0/0.000/0.000/0.000|7/14/0.357/0.714/0.476|
|zero-smolvlm2-domain-aware|R→H|3/11/0.273/1.000/0.429|4/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|—|2/0/0.000/0.000/0.000|
|zero-smolvlm2-domain-aware|H→R|4/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|—|3/0/0.000/0.000/0.000|5/14/0.357/1.000/0.526|
|zero-smolvlm2-observation-guided|All|7/22/0.273/0.857/0.414|6/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|3/0/0.000/0.000/0.000|7/3/0.667/0.286/0.400|
|zero-smolvlm2-observation-guided|R→H|3/11/0.273/1.000/0.429|4/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|—|2/0/0.000/0.000/0.000|
|zero-smolvlm2-observation-guided|H→R|4/11/0.273/0.750/0.400|2/0/0.000/0.000/0.000|—|3/0/0.000/0.000/0.000|5/3/0.667/0.400/0.500|
|zero-internvl3-minimal|All|7/25/0.280/1.000/0.438|6/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|3/0/0.000/0.000/0.000|7/0/0.000/0.000/0.000|
|zero-internvl3-minimal|R→H|3/11/0.273/1.000/0.429|4/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|—|2/0/0.000/0.000/0.000|
|zero-internvl3-minimal|H→R|4/14/0.286/1.000/0.444|2/0/0.000/0.000/0.000|—|3/0/0.000/0.000/0.000|5/0/0.000/0.000/0.000|
|zero-internvl3-domain-aware|All|7/25/0.280/1.000/0.438|6/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|3/0/0.000/0.000/0.000|7/0/0.000/0.000/0.000|
|zero-internvl3-domain-aware|R→H|3/11/0.273/1.000/0.429|4/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|—|2/0/0.000/0.000/0.000|
|zero-internvl3-domain-aware|H→R|4/14/0.286/1.000/0.444|2/0/0.000/0.000/0.000|—|3/0/0.000/0.000/0.000|5/0/0.000/0.000/0.000|
|zero-internvl3-observation-guided|All|7/25/0.280/1.000/0.438|6/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|3/0/0.000/0.000/0.000|7/0/0.000/0.000/0.000|
|zero-internvl3-observation-guided|R→H|3/11/0.273/1.000/0.429|4/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|—|2/0/0.000/0.000/0.000|
|zero-internvl3-observation-guided|H→R|4/14/0.286/1.000/0.444|2/0/0.000/0.000/0.000|—|3/0/0.000/0.000/0.000|5/0/0.000/0.000/0.000|
|zero-qwen3vl-minimal|All|7/25/0.280/1.000/0.438|6/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|3/0/0.000/0.000/0.000|7/0/0.000/0.000/0.000|
|zero-qwen3vl-minimal|R→H|3/11/0.273/1.000/0.429|4/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|—|2/0/0.000/0.000/0.000|
|zero-qwen3vl-minimal|H→R|4/14/0.286/1.000/0.444|2/0/0.000/0.000/0.000|—|3/0/0.000/0.000/0.000|5/0/0.000/0.000/0.000|
|zero-qwen3vl-domain-aware|All|7/25/0.280/1.000/0.438|6/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|3/0/0.000/0.000/0.000|7/0/0.000/0.000/0.000|
|zero-qwen3vl-domain-aware|R→H|3/11/0.273/1.000/0.429|4/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|—|2/0/0.000/0.000/0.000|
|zero-qwen3vl-domain-aware|H→R|4/14/0.286/1.000/0.444|2/0/0.000/0.000/0.000|—|3/0/0.000/0.000/0.000|5/0/0.000/0.000/0.000|
|zero-qwen3vl-observation-guided|All|7/24/0.292/1.000/0.452|6/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|3/1/1.000/0.333/0.500|7/0/0.000/0.000/0.000|
|zero-qwen3vl-observation-guided|R→H|3/11/0.273/1.000/0.429|4/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|—|2/0/0.000/0.000/0.000|
|zero-qwen3vl-observation-guided|H→R|4/13/0.308/1.000/0.471|2/0/0.000/0.000/0.000|—|3/1/1.000/0.333/0.500|5/0/0.000/0.000/0.000|
|lora-class|All|7/9/0.222/0.286/0.250|6/1/0.000/0.000/0.000|2/0/0.000/0.000/0.000|3/0/0.000/0.000/0.000|7/15/0.200/0.429/0.273|
|lora-class|R→H|3/7/0.286/0.667/0.400|4/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|—|2/4/0.000/0.000/0.000|
|lora-class|H→R|4/2/0.000/0.000/0.000|2/1/0.000/0.000/0.000|—|3/0/0.000/0.000/0.000|5/11/0.273/0.600/0.375|
|frames-8|All|7/19/0.316/0.857/0.462|6/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|3/0/0.000/0.000/0.000|7/6/0.500/0.429/0.462|
|frames-8|R→H|3/11/0.273/1.000/0.429|4/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|—|2/0/0.000/0.000/0.000|
|frames-8|H→R|4/8/0.375/0.750/0.500|2/0/0.000/0.000/0.000|—|3/0/0.000/0.000/0.000|5/6/0.500/0.600/0.545|
|frames-32|All|7/25/0.280/1.000/0.438|6/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|3/0/0.000/0.000/0.000|7/0/0.000/0.000/0.000|
|frames-32|R→H|3/11/0.273/1.000/0.429|4/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|—|2/0/0.000/0.000/0.000|
|frames-32|H→R|4/14/0.286/1.000/0.444|2/0/0.000/0.000/0.000|—|3/0/0.000/0.000/0.000|5/0/0.000/0.000/0.000|
|frames-64|All|7/25/0.280/1.000/0.438|6/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|3/0/0.000/0.000/0.000|7/0/0.000/0.000/0.000|
|frames-64|R→H|3/11/0.273/1.000/0.429|4/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|—|2/0/0.000/0.000/0.000|
|frames-64|H→R|4/14/0.286/1.000/0.444|2/0/0.000/0.000/0.000|—|3/0/0.000/0.000/0.000|5/0/0.000/0.000/0.000|
|reason-smolvlm2-minimal|All|7/24/0.250/0.857/0.387|6/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|3/0/0.000/0.000/0.000|7/1/0.000/0.000/0.000|
|reason-smolvlm2-minimal|R→H|3/11/0.273/1.000/0.429|4/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|—|2/0/0.000/0.000/0.000|
|reason-smolvlm2-minimal|H→R|4/13/0.231/0.750/0.353|2/0/0.000/0.000/0.000|—|3/0/0.000/0.000/0.000|5/1/0.000/0.000/0.000|
|reason-smolvlm2-reasoning|All|7/0/0.000/0.000/0.000|6/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|3/0/0.000/0.000/0.000|7/0/0.000/0.000/0.000|
|reason-smolvlm2-reasoning|R→H|3/0/0.000/0.000/0.000|4/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|—|2/0/0.000/0.000/0.000|
|reason-smolvlm2-reasoning|H→R|4/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|—|3/0/0.000/0.000/0.000|5/0/0.000/0.000/0.000|
|reason-smolvlm2-observation-guided|All|7/22/0.273/0.857/0.414|6/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|3/0/0.000/0.000/0.000|7/3/0.667/0.286/0.400|
|reason-smolvlm2-observation-guided|R→H|3/11/0.273/1.000/0.429|4/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|—|2/0/0.000/0.000/0.000|
|reason-smolvlm2-observation-guided|H→R|4/11/0.273/0.750/0.400|2/0/0.000/0.000/0.000|—|3/0/0.000/0.000/0.000|5/3/0.667/0.400/0.500|
|few-smolvlm2|All|7/0/0.000/0.000/0.000|6/0/0.000/0.000/0.000|2/11/0.182/1.000/0.308|3/0/0.000/0.000/0.000|7/14/0.357/0.714/0.476|
|few-smolvlm2|R→H|3/0/0.000/0.000/0.000|4/0/0.000/0.000/0.000|2/11/0.182/1.000/0.308|—|2/0/0.000/0.000/0.000|
|few-smolvlm2|H→R|4/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|—|3/0/0.000/0.000/0.000|5/14/0.357/1.000/0.526|
|few-qwen3vl|All|7/19/0.316/0.857/0.462|6/0/0.000/0.000/0.000|2/1/0.000/0.000/0.000|3/5/0.600/1.000/0.750|7/0/0.000/0.000/0.000|
|few-qwen3vl|R→H|3/10/0.300/1.000/0.462|4/0/0.000/0.000/0.000|2/1/0.000/0.000/0.000|—|2/0/0.000/0.000/0.000|
|few-qwen3vl|H→R|4/9/0.333/0.750/0.462|2/0/0.000/0.000/0.000|—|3/5/0.600/1.000/0.750|5/0/0.000/0.000/0.000|
|reason-internvl3-minimal|All|7/25/0.280/1.000/0.438|6/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|3/0/0.000/0.000/0.000|7/0/0.000/0.000/0.000|
|reason-internvl3-minimal|R→H|3/11/0.273/1.000/0.429|4/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|—|2/0/0.000/0.000/0.000|
|reason-internvl3-minimal|H→R|4/14/0.286/1.000/0.444|2/0/0.000/0.000/0.000|—|3/0/0.000/0.000/0.000|5/0/0.000/0.000/0.000|
|reason-internvl3-reasoning|All|7/25/0.280/1.000/0.438|6/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|3/0/0.000/0.000/0.000|7/0/0.000/0.000/0.000|
|reason-internvl3-reasoning|R→H|3/11/0.273/1.000/0.429|4/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|—|2/0/0.000/0.000/0.000|
|reason-internvl3-reasoning|H→R|4/14/0.286/1.000/0.444|2/0/0.000/0.000/0.000|—|3/0/0.000/0.000/0.000|5/0/0.000/0.000/0.000|
|reason-internvl3-observation-guided|All|7/25/0.280/1.000/0.438|6/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|3/0/0.000/0.000/0.000|7/0/0.000/0.000/0.000|
|reason-internvl3-observation-guided|R→H|3/11/0.273/1.000/0.429|4/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|—|2/0/0.000/0.000/0.000|
|reason-internvl3-observation-guided|H→R|4/14/0.286/1.000/0.444|2/0/0.000/0.000/0.000|—|3/0/0.000/0.000/0.000|5/0/0.000/0.000/0.000|
|reason-qwen3vl-minimal|All|7/25/0.280/1.000/0.438|6/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|3/0/0.000/0.000/0.000|7/0/0.000/0.000/0.000|
|reason-qwen3vl-minimal|R→H|3/11/0.273/1.000/0.429|4/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|—|2/0/0.000/0.000/0.000|
|reason-qwen3vl-minimal|H→R|4/14/0.286/1.000/0.444|2/0/0.000/0.000/0.000|—|3/0/0.000/0.000/0.000|5/0/0.000/0.000/0.000|
|reason-qwen3vl-reasoning|All|7/25/0.280/1.000/0.438|6/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|3/0/0.000/0.000/0.000|7/0/0.000/0.000/0.000|
|reason-qwen3vl-reasoning|R→H|3/11/0.273/1.000/0.429|4/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|—|2/0/0.000/0.000/0.000|
|reason-qwen3vl-reasoning|H→R|4/14/0.286/1.000/0.444|2/0/0.000/0.000/0.000|—|3/0/0.000/0.000/0.000|5/0/0.000/0.000/0.000|
|reason-qwen3vl-observation-guided|All|7/24/0.292/1.000/0.452|6/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|3/1/1.000/0.333/0.500|7/0/0.000/0.000/0.000|
|reason-qwen3vl-observation-guided|R→H|3/11/0.273/1.000/0.429|4/0/0.000/0.000/0.000|2/0/0.000/0.000/0.000|—|2/0/0.000/0.000/0.000|
|reason-qwen3vl-observation-guided|H→R|4/13/0.308/1.000/0.471|2/0/0.000/0.000/0.000|—|3/1/1.000/0.333/0.500|5/0/0.000/0.000/0.000|

### Confusion matrices

#### majority

|True ↓ / predicted →|S|A|G|R|D|I|
|---|---|---|---|---|---|---|
|S|4 (0,4)|0 (0,0)|3 (3,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|A|2 (0,2)|0 (0,0)|4 (4,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|G|0 (0,0)|0 (0,0)|2 (2,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|R|3 (0,3)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|D|5 (0,5)|0 (0,0)|2 (2,0)|0 (0,0)|0 (0,0)|0 (0,0)|

#### zero-smolvlm2-minimal

|True ↓ / predicted →|S|A|G|R|D|I|
|---|---|---|---|---|---|---|
|S|6 (3,3)|0 (0,0)|0 (0,0)|0 (0,0)|1 (0,1)|0 (0,0)|
|A|6 (4,2)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|G|2 (2,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|R|3 (0,3)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|D|7 (2,5)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|

#### zero-smolvlm2-domain-aware

|True ↓ / predicted →|S|A|G|R|D|I|
|---|---|---|---|---|---|---|
|S|3 (3,0)|0 (0,0)|0 (0,0)|0 (0,0)|4 (0,4)|0 (0,0)|
|A|4 (4,0)|0 (0,0)|0 (0,0)|0 (0,0)|2 (0,2)|0 (0,0)|
|G|2 (2,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|R|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|3 (0,3)|0 (0,0)|
|D|2 (2,0)|0 (0,0)|0 (0,0)|0 (0,0)|5 (0,5)|0 (0,0)|

#### zero-smolvlm2-observation-guided

|True ↓ / predicted →|S|A|G|R|D|I|
|---|---|---|---|---|---|---|
|S|6 (3,3)|0 (0,0)|0 (0,0)|0 (0,0)|1 (0,1)|0 (0,0)|
|A|6 (4,2)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|G|2 (2,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|R|3 (0,3)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|D|5 (2,3)|0 (0,0)|0 (0,0)|0 (0,0)|2 (0,2)|0 (0,0)|

#### zero-internvl3-minimal

|True ↓ / predicted →|S|A|G|R|D|I|
|---|---|---|---|---|---|---|
|S|7 (3,4)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|A|6 (4,2)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|G|2 (2,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|R|3 (0,3)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|D|7 (2,5)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|

#### zero-internvl3-domain-aware

|True ↓ / predicted →|S|A|G|R|D|I|
|---|---|---|---|---|---|---|
|S|7 (3,4)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|A|6 (4,2)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|G|2 (2,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|R|3 (0,3)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|D|7 (2,5)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|

#### zero-internvl3-observation-guided

|True ↓ / predicted →|S|A|G|R|D|I|
|---|---|---|---|---|---|---|
|S|7 (3,4)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|A|6 (4,2)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|G|2 (2,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|R|3 (0,3)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|D|7 (2,5)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|

#### zero-qwen3vl-minimal

|True ↓ / predicted →|S|A|G|R|D|I|
|---|---|---|---|---|---|---|
|S|7 (3,4)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|A|6 (4,2)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|G|2 (2,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|R|3 (0,3)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|D|7 (2,5)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|

#### zero-qwen3vl-domain-aware

|True ↓ / predicted →|S|A|G|R|D|I|
|---|---|---|---|---|---|---|
|S|7 (3,4)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|A|6 (4,2)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|G|2 (2,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|R|3 (0,3)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|D|7 (2,5)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|

#### zero-qwen3vl-observation-guided

|True ↓ / predicted →|S|A|G|R|D|I|
|---|---|---|---|---|---|---|
|S|7 (3,4)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|A|6 (4,2)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|G|2 (2,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|R|2 (0,2)|0 (0,0)|0 (0,0)|1 (0,1)|0 (0,0)|0 (0,0)|
|D|7 (2,5)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|

#### lora-class

|True ↓ / predicted →|S|A|G|R|D|I|
|---|---|---|---|---|---|---|
|S|2 (2,0)|0 (0,0)|0 (0,0)|0 (0,0)|5 (1,4)|0 (0,0)|
|A|1 (1,0)|0 (0,0)|0 (0,0)|0 (0,0)|5 (3,2)|0 (0,0)|
|G|2 (2,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|R|1 (0,1)|0 (0,0)|0 (0,0)|0 (0,0)|2 (0,2)|0 (0,0)|
|D|3 (2,1)|1 (0,1)|0 (0,0)|0 (0,0)|3 (0,3)|0 (0,0)|

#### frames-8

|True ↓ / predicted →|S|A|G|R|D|I|
|---|---|---|---|---|---|---|
|S|6 (3,3)|0 (0,0)|0 (0,0)|0 (0,0)|1 (0,1)|0 (0,0)|
|A|5 (4,1)|0 (0,0)|0 (0,0)|0 (0,0)|1 (0,1)|0 (0,0)|
|G|2 (2,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|R|2 (0,2)|0 (0,0)|0 (0,0)|0 (0,0)|1 (0,1)|0 (0,0)|
|D|4 (2,2)|0 (0,0)|0 (0,0)|0 (0,0)|3 (0,3)|0 (0,0)|

#### frames-32

|True ↓ / predicted →|S|A|G|R|D|I|
|---|---|---|---|---|---|---|
|S|7 (3,4)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|A|6 (4,2)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|G|2 (2,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|R|3 (0,3)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|D|7 (2,5)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|

#### frames-64

|True ↓ / predicted →|S|A|G|R|D|I|
|---|---|---|---|---|---|---|
|S|7 (3,4)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|A|6 (4,2)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|G|2 (2,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|R|3 (0,3)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|D|7 (2,5)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|

#### reason-smolvlm2-minimal

|True ↓ / predicted →|S|A|G|R|D|I|
|---|---|---|---|---|---|---|
|S|6 (3,3)|0 (0,0)|0 (0,0)|0 (0,0)|1 (0,1)|0 (0,0)|
|A|6 (4,2)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|G|2 (2,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|R|3 (0,3)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|D|7 (2,5)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|

#### reason-smolvlm2-reasoning

|True ↓ / predicted →|S|A|G|R|D|I|
|---|---|---|---|---|---|---|
|S|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|7 (3,4)|
|A|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|6 (4,2)|
|G|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|2 (2,0)|
|R|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|3 (0,3)|
|D|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|7 (2,5)|

#### reason-smolvlm2-observation-guided

|True ↓ / predicted →|S|A|G|R|D|I|
|---|---|---|---|---|---|---|
|S|6 (3,3)|0 (0,0)|0 (0,0)|0 (0,0)|1 (0,1)|0 (0,0)|
|A|6 (4,2)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|G|2 (2,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|R|3 (0,3)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|D|5 (2,3)|0 (0,0)|0 (0,0)|0 (0,0)|2 (0,2)|0 (0,0)|

#### few-smolvlm2

|True ↓ / predicted →|S|A|G|R|D|I|
|---|---|---|---|---|---|---|
|S|0 (0,0)|0 (0,0)|3 (3,0)|0 (0,0)|4 (0,4)|0 (0,0)|
|A|0 (0,0)|0 (0,0)|4 (4,0)|0 (0,0)|2 (0,2)|0 (0,0)|
|G|0 (0,0)|0 (0,0)|2 (2,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|R|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|3 (0,3)|0 (0,0)|
|D|0 (0,0)|0 (0,0)|2 (2,0)|0 (0,0)|5 (0,5)|0 (0,0)|

#### few-qwen3vl

|True ↓ / predicted →|S|A|G|R|D|I|
|---|---|---|---|---|---|---|
|S|6 (3,3)|0 (0,0)|0 (0,0)|1 (0,1)|0 (0,0)|0 (0,0)|
|A|5 (3,2)|0 (0,0)|1 (1,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|G|2 (2,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|R|0 (0,0)|0 (0,0)|0 (0,0)|3 (0,3)|0 (0,0)|0 (0,0)|
|D|6 (2,4)|0 (0,0)|0 (0,0)|1 (0,1)|0 (0,0)|0 (0,0)|

#### reason-internvl3-minimal

|True ↓ / predicted →|S|A|G|R|D|I|
|---|---|---|---|---|---|---|
|S|7 (3,4)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|A|6 (4,2)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|G|2 (2,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|R|3 (0,3)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|D|7 (2,5)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|

#### reason-internvl3-reasoning

|True ↓ / predicted →|S|A|G|R|D|I|
|---|---|---|---|---|---|---|
|S|7 (3,4)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|A|6 (4,2)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|G|2 (2,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|R|3 (0,3)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|D|7 (2,5)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|

#### reason-internvl3-observation-guided

|True ↓ / predicted →|S|A|G|R|D|I|
|---|---|---|---|---|---|---|
|S|7 (3,4)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|A|6 (4,2)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|G|2 (2,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|R|3 (0,3)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|D|7 (2,5)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|

#### reason-qwen3vl-minimal

|True ↓ / predicted →|S|A|G|R|D|I|
|---|---|---|---|---|---|---|
|S|7 (3,4)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|A|6 (4,2)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|G|2 (2,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|R|3 (0,3)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|D|7 (2,5)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|

#### reason-qwen3vl-reasoning

|True ↓ / predicted →|S|A|G|R|D|I|
|---|---|---|---|---|---|---|
|S|7 (3,4)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|A|6 (4,2)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|G|2 (2,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|R|3 (0,3)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|D|7 (2,5)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|

#### reason-qwen3vl-observation-guided

|True ↓ / predicted →|S|A|G|R|D|I|
|---|---|---|---|---|---|---|
|S|7 (3,4)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|A|6 (4,2)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|G|2 (2,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|
|R|2 (0,2)|0 (0,0)|0 (0,0)|1 (0,1)|0 (0,0)|0 (0,0)|
|D|7 (2,5)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|0 (0,0)|

## Measured findings for chapter drafting

### Validation

- Zero-shot accuracy ranged from 24.00% to 40.00% against 32.00% for the outcome majority. 7/9 zero-shot conditions predicted a single class across all trials.
- InternVL3 had the highest standard model VQA accuracy, 115/164 (70.12%), versus 113/164 (68.90%) for the question majority (+1.22 pp). SmolVLM2 VQA with the classification adapter changed by +3.05 pp.
- SmolVLM2 minimal classification with LoRA changed by -4.00 pp and +0.1046 macro-F1. SmolVLM2 two-shot prompting changed accuracy by -24.00 pp. Qwen3-VL two-shot scored 8/25 (32.00%), -8 pp versus zero-shot minimal, while macro-F1 rose from 0.1143 to 0.2370. It returned 17 success, 1 no grasp and 7 no release predictions. Eight frames changed accuracy by -4.00 pp relative to 16.
- Chronological, reversed and shuffled controls yielded 105, 100 and 100 correct answers out of 164. Text-only returned 112/175 invalid responses across all targets.
- SmolVLM2 explicit reasoning completed with 25/25 invalid outcomes and zero correct. InternVL3 reasoning changed accuracy by +0.00 pp relative to its 192-token minimal control. Qwen3-VL observation guidance scored 9/25 (36.00%) in both the 16- and 192-token conditions with identical predictions (23 success, 2 no release). Explicit reasoning also scored 9/25 but produced three invalid answers.
- Median zero-shot minimal predictor time per trial was 1.070 s for SmolVLM2, 1.096 s for InternVL3 and 37.915 s for Qwen3-VL.

### Test

- Zero-shot accuracy ranged from 24.00% to 32.00% against 24.00% for the outcome majority. 5/9 zero-shot conditions predicted a single class across all trials.
- InternVL3 had the highest standard model VQA accuracy, 100/157 (63.69%), versus 108/157 (68.79%) for the question majority (-5.10 pp). SmolVLM2 VQA with the classification adapter changed by +3.18 pp.
- SmolVLM2 minimal classification with LoRA changed by -4.00 pp and +0.0271 macro-F1. SmolVLM2 two-shot prompting changed accuracy by +4.00 pp. Qwen3-VL two-shot scored 9/25 (36.00%), +8 pp versus zero-shot minimal, and macro-F1 rose from 0.0875 to 0.2423. It returned 19 success, 1 no grasp and 5 no release predictions; no approach and drop were never predicted. Eight frames changed accuracy by +12.00 pp relative to 16.
- Chronological, reversed and shuffled controls yielded 89, 88 and 87 correct answers out of 157. Text-only returned 111/175 invalid responses across all targets.
- SmolVLM2 explicit reasoning completed with 25/25 invalid outcomes and zero correct. InternVL3 reasoning changed accuracy by +0.00 pp relative to its 192-token minimal control. Qwen3-VL direct and explicit reasoning predicted success on all 25 trials (7/25, 28.00%); this equals success prevalence and detects no failures. Observation guidance in both token budgets returned 24 success and 1 no release, scoring 8/25 (32.00%).
- Median zero-shot minimal predictor time per trial was 1.070 s for SmolVLM2, 1.096 s for InternVL3 and 37.424 s for Qwen3-VL.

### Cross-split findings

- The direction of the Qwen3-VL two-shot accuracy change differs between splits; macro-F1 improves on both, but the single pair of demonstrations per direction and one seed cannot establish a general benefit. Two-shot inference took 1.96× and 2.00× the median time of zero-shot minimal on validation and test, respectively.
- The SmolVLM2 frame-count comparison below uses the original zero-shot minimal run for 16 frames. All-frame results are unavailable because the model context limit was exceeded before inference.

|Frames|Val. right|Val. %|Δ pp vs 16|Val. F1|Test right|Test %|Δ pp vs 16|Test F1|
|---|---|---|---|---|---|---|---|---|
|8|9|36.00|-4.00|0.109|9|36.00|+12.00|0.185|
|16|10|40.00|+0.00|0.114|6|24.00|+0.00|0.077|
|32|10|40.00|+0.00|0.114|7|28.00|+4.00|0.087|
|64|10|40.00|+0.00|0.114|7|28.00|+4.00|0.087|
|All|—|—|—|—|—|—|—|—|

## Interpretation and limits on claims

- **Sample size and dependence.** Each held-out split has 25 trials. One changed classification moves accuracy by 4 pp. Smaller direction and class denominators amplify this effect. The same clips recur across models. Seven answers on one clip share visual evidence. No independent replication across seeds, significance tests or confidence intervals are reported. Rankings across many conditions are descriptive.
- **Baseline and label balance.** A constant prediction can equal the highest validation accuracy. Compare class recall, failure metrics and confusion columns before describing recognition ability. Strong per-question training modes can score well without images. Pooled VQA weights clips with more applicable questions more heavily.
- **Provenance and generalization.** Participant separation cannot be established. Robot mix, source collection, camera view and motion may correlate with labels. Folder names alone establish neither leakage nor independence. The event conversion, limited static evidence and temporal discretization constrain what can be inferred. Annotation completion provides no inter-rater agreement estimate.
- **Prompt and parser effects.** Invalid responses conflate instruction following with recognition. The all-invalid reasoning results establish failure under this scoring protocol. They do not isolate visual reasoning ability. Differences between the 16- and 192-token runners can reflect budget. Two demonstrations change input length and cover only two of four outcomes per direction. No alternative demonstration seed was tested.
- **Temporal evidence.** Small pooled changes after reordering are compatible with several mechanisms, including use of unordered evidence or answer priors. They cannot demonstrate temporal understanding or its absence. Text-only changes response validity as well as image availability. Full-sequence answers do not measure early detection.
- **Adaptation and selection.** Validation loss fell through epoch 3 while the selection score peaked at epoch 1. The selection criterion differs from pooled accuracy. Validation served checkpoint selection. Report all frozen test contrasts without choosing a deployment configuration on test. The adapter was trained for classification only.
- **Compute.** Timings describe this software and hardware setup. Differences may reflect visual encoding, token counts, implementation or system load. The logs do not isolate a cause. Context exhaustion is a feasibility result, distinct from accuracy or GPU memory exhaustion.

## Audit trail

The campaign's source verification used plan.txt, status and return-code records, job logs, configs_run, split files, video metadata, outcome labels, event sidecars, prompts, model revisions, training-example membership and saved results. Prediction coverage, trial order, parsed labels and targets were checked; classification and VQA scores were recomputed and compared with saved metrics and campaign summaries. Training losses, validation epochs and reloaded predictions were checked against logs and predictions. The final source audit checked all 61 shared runs against the earlier PDF export. No inference, training or independent relabeling was repeated.

This final report consolidates the campaign's verified results; the existing test Qwen3-VL reasoning record is counted once. The companion PDF visualizes the final tables, including the completed Qwen3-VL conditions; figure numbering and layout differ from the earlier exports. Scores newly integrated from directional confusion matrices were calculated using the scoring conventions above. Timing precision follows the available export.
