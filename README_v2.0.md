# CHAD Meta Audit Viewer v2.0

## 1. Project Purpose

CHAD Meta Audit Viewer v2.0 is a local browser-based audit tool for CHAD metadata. It does not need to decode the original videos. Instead, it reads each person's bounding boxes, 17-keypoint skeletons, frame-level anomaly labels, and video split information to present a synchronized skeleton-and-trajectory playback interface.

The reviewer uses the interface to decide whether a person is an abnormal subject, a bystander, ambiguous, or a normal control. Each reviewer has an independent saved record for each `(video_id, person_id)` pair.

The public backup contains the viewer, audit records, and generated runtime assets, but it does not redistribute `data/CHAD_Meta.zip` or the extracted CHAD metadata. Download the archive separately and place it at `data/CHAD_Meta.zip` in a local clone before extraction.

## 2. Directory Structure

```text
chad_meta_audit_v2.0/
├── README_v2.0.md
├── chad_meta_audit_viewer_v2.0.py
├── start_v2.0.sh
├── requirements_v2.0.txt
├── test_chad_meta_audit_viewer_v2.0.py
├── data/
│   ├── CHAD_Meta.zip             # Download locally; not tracked publicly
│   └── raw/
│       └── chad_meta/                 # Created after extracting CHAD_Meta.zip
│           ├── annotations/
│           ├── anomaly_labels/
│           └── splits/
└── runtime_v2.0/
    ├── index_v2.0.html
    ├── index_v2.0.json
    ├── items/
    ├── audit_sheet_v2.0.csv
    ├── audit_records_v2.0.json
    └── audit_records_v2.0.csv
```

### 2.1 Top-Level Files

| File | Purpose |
| --- | --- |
| `chad_meta_audit_viewer_v2.0.py` | Main program. It reads CHAD metadata, selects audit candidates, writes browser assets, starts the local HTTP service, receives audit decisions, and exports CSV records. |
| `start_v2.0.sh` | macOS/Linux convenience launcher. It extracts `CHAD_Meta.zip` when needed and starts the viewer. |
| `requirements_v2.0.txt` | Python dependency list. The platform itself uses the standard library and `numpy`. |
| `test_chad_meta_audit_viewer_v2.0.py` | Regression tests for record validation, candidate payload generation, selection rules, persistence, and the local audit API. |
| `README_v2.0.md` | This documentation. |

### 2.2 `data/`

| Path | Purpose |
| --- | --- |
| `data/CHAD_Meta.zip` | Local copy of the downloaded raw metadata archive. It is intentionally excluded from the public repository. |
| `chad_audit_records.csv` | Optional legacy audit export at the repository root, beside the launcher. On startup, missing decisions are imported into the v2 runtime records. The source CSV is kept unchanged. |
| `data/raw/chad_meta/` | Extraction target used by the launcher and the recommended command-line workflow. This directory is generated locally after unzipping the archive and does not need to be included twice in a release archive. |

### 2.3 `data/raw/chad_meta/` After Extraction

| Folder | Content and role |
| --- | --- |
| `annotations/` | One `.pkl` file per video. Each file provides per-frame person records containing bounding boxes and pose keypoints. The viewer converts CHAD keypoints from `[y, x, confidence]` to its internal `[x, y, confidence]` form. |
| `anomaly_labels/` | One `.npy` file per video with frame-level normal/anomalous labels. These labels define contextual anomaly intervals; they do not independently establish which PID is the abnormal subject. |
| `splits/` | Text files defining `train_split_1`, `train_split_2`, `test_split_1`, and `test_split_2`. The v2.0 default uses the two test splits. |

The archive may also contain `__MACOSX/` entries created on macOS. They are not used by the viewer and can be ignored.

Historical reviewer identifiers are matched after normalizing hyphens and
underscores, so `reviewer-a` and `reviewer_a` refer to the same reviewer when
restoring decisions in the browser. Existing v2 decisions take precedence
when the same video/PID/reviewer key is encountered during legacy import.

### 2.4 `runtime_v2.0/`

| Path | Purpose |
| --- | --- |
| `index_v2.0.html` | Browser page for the audit UI. It is generated from the Python script's embedded template. Edit the Python template first when changing UI behavior, then regenerate this file. |
| `index_v2.0.json` | Candidate queue index. Each row points to an item payload under `items/`. |
| `items/` | One versioned JSON payload per candidate trajectory. Each payload includes playback frames, all visible PIDs, boxes, skeletons, trajectory points, coordinate bounds, and anomaly intervals. |
| `audit_sheet_v2.0.csv` | Initial candidate worksheet written when candidate assets are generated. It is a review template, not the service's primary persistence file. |
| `audit_records_v2.0.json` | Primary persisted review decisions used by the local API. |
| `audit_records_v2.0.csv` | CSV projection of `audit_records_v2.0.json`. It is refreshed whenever a record is saved or exported. |

### 2.5 Optional Video Overlay

The viewer accepts a local video directory through `--video-dir`. Matching is deliberately exact: the metadata `video_id` must equal the video filename stem, such as `1_068_1` matching `1_068_1.mp4`. The video files are streamed locally through the audit server and are not copied into `runtime_v2.0/`.

```bash
python chad_meta_audit_viewer_v2.0.py \
  --data-dir data/raw/chad_meta \
  --out-dir runtime_v2.0 \
  --video-dir /path/to/videos \
  --video-fps 30
```

The `视频底图` switch becomes available only for matched videos. Overlay coordinates use the video's intrinsic width and height and follow the same proportional display rectangle as the video. The metadata `bounds` field describes observed annotation extent, not guaranteed full video resolution. If FPS is not supplied, the browser uses a visible 30 FPS fallback. Use `--video-frame-origin` when the first metadata frame is not video time zero.

## 3. Prerequisites

- Python 3.10 or newer.
- `numpy`.
- A modern web browser.
- macOS or Linux for `start_v2.0.sh`. On Windows, use the manual Python commands below.

Install the dependency from the project directory:

```bash
python -m pip install -r requirements_v2.0.txt
```

## 4. Quick Start

### macOS/Linux: One Command

From the project directory:

```bash
chmod +x start_v2.0.sh
./start_v2.0.sh
```

The launcher performs the following steps:

1. Checks whether `data/raw/chad_meta/annotations/`, `anomaly_labels/`, and `splits/` exist.
2. If they do not exist, extracts `data/CHAD_Meta.zip` to `data/raw/chad_meta/`.
3. Starts the local HTTP server and opens the viewer when browser launch is available.

Open the address printed by the program, normally:

```text
http://127.0.0.1:8765/index_v2.0.html
```

Press `Ctrl+C` in the terminal to stop the service.

### Manual Start on Any Operating System

First extract the metadata archive once:

```bash
mkdir -p data/raw/chad_meta
unzip data/CHAD_Meta.zip -d data/raw/chad_meta
```

Then start the viewer:

```bash
python chad_meta_audit_viewer_v2.0.py \
  --data-dir data/raw/chad_meta
```

The defaults process `test_split_1` and `test_split_2`, retain up to 500 audit candidates, include 30 normal controls, and save/generated assets to `runtime_v2.0/`.

## 5. Common Commands

### Start Without Opening a Browser Automatically

```bash
python chad_meta_audit_viewer_v2.0.py --no-browser
```

### Generate Assets Only

This updates `runtime_v2.0/` but does not start the service:

```bash
python chad_meta_audit_viewer_v2.0.py --no-serve
```

This command rewrites the generated candidate index, playback page, item payloads, and audit worksheet. Back up `runtime_v2.0/audit_records_v2.0.json` and `runtime_v2.0/audit_records_v2.0.csv` before regenerating if those decisions must be retained separately.

### Use a Different CHAD Metadata Directory

The alternative data directory must directly contain `annotations/`, `anomaly_labels/`, and `splits/`:

```bash
python chad_meta_audit_viewer_v2.0.py \
  --data-dir /absolute/path/to/chad_meta \
  --out-dir /absolute/path/to/runtime_v2.0
```

### Change Port or Candidate Count

```bash
python chad_meta_audit_viewer_v2.0.py \
  --port 8876 \
  --max-items 300 \
  --include-negatives 20
```

## 6. Audit Workflow

1. Enter a reviewer identifier in the upper-right corner of the page.
2. Select a candidate trajectory from the left queue.
3. Play, pause, drag the timeline, or step frame-by-frame through the skeleton/box/trajectory sequence.
4. The current candidate is blue by default. After saving it as an abnormal subject, its skeleton, bounding box, trajectory, and endpoint become red. Other people are gray. Trajectories only grow through the current playback frame.
5. Choose one conclusion for the selected PID: `abnormal_subject`, `bystander`, `ambiguous`, or `normal_control`.
6. An `ambiguous` result requires an ambiguity reason.
7. Save the conclusion. The local service writes both JSON and CSV records.
8. Use the top-right export control to download the current CSV.

Frame-level anomaly marks are context only. They indicate that the frame contains anomaly evidence; they do not prove that the selected PID is the anomalous subject.

## 7. Test

Run the regression suite from the project directory:

```bash
python test_chad_meta_audit_viewer_v2.0.py
```

The suite covers record validation, independent reviewer persistence, CSV writing, payload construction, candidate/control selection, and API save/read/export behavior.

## 8. Packaging Notes

The public repository contains the code, audit CSV, and `runtime_v2.0/` snapshot, but excludes `data/CHAD_Meta.zip` and `data/raw/chad_meta/`. Download the archive separately, place it at `data/CHAD_Meta.zip`, and extract it to `data/raw/chad_meta/`. Existing `runtime_v2.0/audit_records_v2.0.*` files preserve the current audit decisions.
