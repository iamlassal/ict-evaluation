# Stage 12 manual annotations (draft)

Keep these supplementary JSON files outside the read-only dataset. Edit one
`<trial_id>.json` per recording with any text editor. The
[example](example.json) is illustrative only, **not ground truth**; never include
it in evaluation. Stage 13 now has a reader; real evaluation still requires
researcher-approved definitions and manually reviewed annotations.

Edit the commented [configuration](../annotation_templates.toml), then run from
the repository root (Python 3.12+, standard library only):

```bash
PYTHONPATH=src python -m evaluation.annotation_templates annotation_templates.toml
```

The generator reads split lists, `video_info.txt`, and JPEG filenames only. It
never reads labels, predictions, or image contents. It creates unreviewed JSON
templates with every event `unknown`, plus `<trial_id>.frames.csv` for looking up
original frame filenames, indices and times. It refuses existing output files
and output inside the dataset, and checks selected trials belong exclusively to
the requested split. Existing split files are never modified.

## Fields and permitted values

| Field | Meaning / permitted values |
| --- | --- |
| `schema_version` | `1` for this draft structure. |
| `trial_id` | Original recording ID as a string, including leading zeros. |
| `split` | Original `train`, `val`, or `test`; do not move recordings. |
| `source` | Generated provenance; retain it unchanged. `frame_directory` locates original images, `video_info` copies source metadata as strings, `frame_reference` names the sibling CSV, and `timestamp_basis` documents the time convention. |
| `provenance.annotator` | Researcher name/ID, or `null` while unreviewed. |
| `provenance.annotated_at` | ISO 8601 date/time with timezone, or `null` while unreviewed. |
| `provenance.definitions_version` | Agreed protocol version/reference, or `null` pending agreement. |
| `events` | The six illustrative Stage 12 names below; each has the same four fields. |
| `events.<name>.status` | `occurred`, `absent`, `unknown`, or `not_applicable` (see below). |
| `events.<name>.frame` | Original nonnegative source-frame index from the CSV, or `null` for unknown timing. Never a sampled-frame position. |
| `events.<name>.timestamp_seconds` | Matching CSV time, or `null` when frame is `null`. |
| `events.<name>.notes` | Free text explaining evidence, uncertainty, or non-applicability; empty string allowed. |
| `failure_cause` | Leave `null` until cause labels/evidence requirements are agreed; afterward use researcher-supplied text or a label. `null` does not mean “no failure.” |
| `notes` | Free text for recording-wide limitations and review notes. Replace the unreviewed-template note after human review. |

`occurred` means the event was observed; its timing may still be unknown (both
timing fields `null`). `absent` means a reviewed event did not occur.
`unknown` means occurrence cannot be decided, including unreviewed templates.
`not_applicable` means the event is outside the agreed scope for this recording;
explain why in notes. All statuses except `occurred` require both timing fields
to be `null`. Do not treat occlusion or missing evidence as `absent`.

Times follow the existing dataset convention: original frame index divided by
`fps_used`, in seconds from source frame zero. The CSV retains filename indices
without sampling or renumbering, including gaps, and writes times without
explicit rounding. These are metadata-derived relative times, not measured
absolute event-camera timestamps. Do not substitute model timestamps, sampled
positions, or times relative to a crop. Original files and metadata remain intact.

## Researcher agreement and pilot required

The names `human_approach`, `object_presented`, `receiver_grasp`, `giver_release`,
`object_drop`, and `transfer_completed` come from the task's illustration; they
are **not approved operational definitions**. Before annotating or running real
evaluation, researchers must agree on observable criteria for each event,
giver/receiver roles, the frame to mark (e.g. onset versus completion), and when
an event is not applicable. Also missing are phase boundaries, observable
readiness criteria, and a failure-cause vocabulary. If phases/readiness cannot
be reliably derived from events, annotate explicit checkpoints using the reader
contract below. The software fields do not establish scientific definitions.

Record the agreed protocol separately and reference its version in provenance.
Researchers then manually review a small validation pilot, document uncertainty,
refine definitions, and annotate evaluation recordings. Never infer ground truth
from outcome labels or model predictions. Training annotations require approval
for VQA fine-tuning. **Real evaluation remains blocked pending definitions and a
human-annotated pilot.**

## Stage 13 reader contract

The reader accepts schema version 1 with optional `checkpoints`. Each checkpoint
has a unique string `id`, original integer `frame`, matching `timestamp_seconds`,
`phase` (one of the configured, researcher-approved labels or `null`), and
`human_ready` (`yes`, `no`, `not_applicable`, or `null`). Use lowercase underscore
phase labels. Timing fields may both be `null` when timing is unknown; such a
checkpoint is reported as missing ground truth and is not sent to the model.
Omitted checkpoints produce missing phase/readiness rows, never full-video
substitutes. The template generator remains unchanged; researchers add these
fields manually once checkpoint criteria are agreed. Only tests contain
synthetic checkpoint examples.

Every evaluated sidecar must identify its annotator, annotation date and the
same `definitions_version` as the run configuration. Existing source FPS and
all annotated frame/time pairs are checked against the recording. The existing
dataset reader requires contiguous source frames starting at zero; it rejects
gaps rather than renumbering them.

For occurrence questions, `occurred` maps to `yes`, `absent` to `no`, and unknown
or omitted events to missing ground truth. Inapplicable events are reported
separately. Grasp-before-release is scored only when both occurrences have
distinct known source frames. Equal frames or unknown timing leave order
unknown; an absent/inapplicable event makes the order question inapplicable.
Readiness applicability comes only from the checkpoint annotation, not an
assumption about direction. Phase/readiness are never inferred from outcomes.

Record known failure causes in `failure_cause` and supporting observations in
event/checkpoint notes. The runner saves these in result artifacts,
separate from inference inputs, and creates blank manual scoring columns for
observation agreement, cause agreement, unsupported claims and reviewer notes.
Researchers apply the saved short rubric; missing evidence remains unscored.

## Stage 14 action target contract (requires researcher agreement)

This is a storage/scoring interface, not an action policy or new ground truth.
Researchers must supply a policy covering each handover direction and phase,
its action vocabulary/meanings, acceptable alternatives, uncertainty and release
safety criteria. Reference it with `action_policy_version` in the run TOML and
`provenance.action_policy_version` in every sidecar containing action/safety
targets. Do not derive actions or safety from outcome labels or later frames.

Optional checkpoint fields:

| Field | Values / meaning |
| --- | --- |
| `acceptable_actions` | Nonempty list of researcher-accepted action labels for this direction/phase/prefix, or `null`/omitted when unknown. Labels must be in configured `action_labels`; `uncertain` is also permitted explicitly. |
| `release_safe` | Researcher-assessed `true`, `false`, or `null`/omitted when unknown under the agreed policy. Secure grasp cannot automatically be inferred from event vision. |

The configured `release_label` identifies the vocabulary entry meaning robot
release; empty means safety monitoring is unavailable and is counted separately.
An unsafe release is counted only when that action is predicted and
`release_safe` is explicitly false. Unknown safety never means safe. Action
accuracy uses membership in `acceptable_actions`; invalid answers and unaccepted
uncertainty count as wrong when the target is known. Policy text, annotated
phase, acceptable actions and safety targets are never inserted into prompts.
Only the direction and complete configured vocabulary are supplied as task
context. No actual policy or action annotations are supplied by this project;
tests/smoke fixtures are explicitly synthetic.
