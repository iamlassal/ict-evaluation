# Handover Annotator (Go)

Temporary, local research tool for annotating the event-camera handover dataset.
Go 1.22+ and a modern browser. No third-party dependencies, Node.js, or database.

## Run

```sh
go run . -dataset /path/to/dataset
```

Open http://127.0.0.1:8765. Or build a standalone executable:

```sh
go build -o annotator .
./annotator -dataset /path/to/dataset
```

On a remote machine, forward TCP port 8765 over SSH (`ssh -L 8765:127.0.0.1:8765 ...`). The default listening address is loopback. `-addr` changes it if needed; there is no authentication, so do not expose it to untrusted networks.

## Dataset

```text
dataset/
  trials/
    000000/
      label.json
      video_info.txt
      events_visualization/
        frame_000000.jpg
        frame_000001.jpg
        ...
  annotations/
    000000.json
```

Trials are discovered directly, without split files. Assumes the documented zero-padded frame filenames and `fps_used` metadata. Task and robot are shown; outcome is never returned by the API. Original dataset files are not written to. One annotation JSON per trial; no user accounts or multi-annotator coordination. Do not concurrently edit the same trial from separate browser sessions. If you have annotations created with the earlier Python tool, back them up before opening them here: this version does not retain extra fields such as failure cause or annotator ID.

## Workflow

1. Open any trial (the first unfinished trial opens automatically).
2. Wait for the full JPEG sequence to load and decode.
3. Play, scrub or step through frames. Mark events in any order using the buttons or number keys. A new mark replaces the old mark, without changing playback state. Choose statuses with the dropdowns. Click a timeline marker or event's frame number to jump there.
4. Optionally add notes. Changes autosave. Check the save indicator; a failed write can be retried.
5. Complete & next. Confirm that remaining unreviewed events did not occur. Explicit uncertain or not-applicable statuses are preserved. Opens the next unfinished trial, wrapping around the list.

Completed trials can be reopened. Editing returns them to in-progress. Undo applies to the current session/trial. The browser retains the current trial's images, not a custom cache; the browser itself manages decoded image memory. Playback uses the recorded FPS with an adjustable interval; no frame skipping or precise wall-clock synchronization is implemented.

## Keyboard

- Space: play/pause
- Left/right: step 1 frame (Shift: step 10)
- Home/End: first/last frame
- 1–6: mark or replace event at the displayed original frame
- Ctrl+Z: undo
- Enter: complete and advance

Shortcuts are inactive while editing text or selecting dropdown options.

## Event definitions

Record the earliest frame at which the event can be confidently confirmed, not a guessed frame earlier in time.

| Key | Event | Definition |
| --- | --- | --- |
| 1 | human_approach | Human visibly initiates an approach towards the handover. |
| 2 | object_presented | Giver makes object accessible to receiver. |
| 3 | receiver_grasp | Receiver establishes a grasp, not merely contact. |
| 4 | giver_release | Giver relinquishes its grasp. |
| 5 | object_drop | Object undergoes an uncontrolled fall. |
| 6 | transfer_completed | Receiver establishes sole, stable control. |

Statuses: `occurred` (with original frame index), `not_occurred` (sufficient evidence of absence), `uncertain` (insufficient evidence), `not_applicable` (event does not apply), `unreviewed` (draft only). All but `occurred` have a null frame. No inferred outcomes or failure mechanism fields, no event ordering constraints. Notes can describe unusual observations. When deriving failure mechanisms later, temporal ordering alone is not proof of causation.

## Code map

- `main.go`: dataset discovery, metadata, HTTP endpoints and JSON persistence.
- `web/index.html`: layout.
- `web/style.css`: styling.
- `web/app.js`: event definitions, image loading, playback, annotations and autosave.

Frontend is embedded using `embed.FS`; restart `go run .` or rebuild after editing. The server deliberately assumes a well-formed dataset. Filesystem failures are reported, and annotation writes use a temporary file followed by rename. No schema enforcement, authentication, migrations or automatic repair.

API: GET `/api/trials`, GET `/api/trials/{id}`, GET `/api/trials/{id}/frames/{index}` (zero-based position), PUT `/api/trials/{id}` (annotation JSON).
