# CHAD Meta Audit Viewer v2.0

A local, browser-based audit tool for assigning frame-level anomaly evidence to individual person tracks in CHAD metadata.

## What This Tool Does

The viewer works without decoding the original videos. It reads local CHAD metadata and provides synchronized views of:

- person bounding boxes;
- 17-keypoint skeletons;
- person-centre trajectories;
- frame-level anomaly intervals; and
- all visible person IDs in the current playback window.

The reviewer can label each selected PID as `abnormal_subject`, `bystander`, `ambiguous`, or `normal_control`. Decisions are saved locally as JSON and CSV through a small localhost HTTP service.

Frame-level anomaly labels are contextual evidence only. They do not identify the abnormal person by themselves. The audit workflow is designed to make that person-level assignment explicit and reviewable.

## Privacy And Repository Scope

This repository contains the viewer code, tests, documentation, the current audit CSV, and the generated `runtime_v2.0/` snapshot. It deliberately does **not** contain:

- the CHAD archive;
- the extracted `data/raw/chad_meta/` dataset;
- video files; or
- machine-specific paths, credentials, or browser data.

The audit CSV and generated runtime are included as a research backup. Do not add raw dataset files or unrelated private annotations to a public fork.

## Requirements

- Python 3.10 or newer
- `numpy`
- A modern browser
- macOS or Linux for the convenience launcher

Install the Python dependency:

```bash
python -m pip install -r requirements_v2.0.txt
```

## Local Data Layout

Download `CHAD_Meta.zip` from the official CHAD distribution source. Do not commit the archive. Place it at this path inside a local clone:

```text
chad-meta-audit-viewer/
└── data/
    └── CHAD_Meta.zip
```

From the repository root, extract it to the following exact path:

```bash
mkdir -p data/raw/chad_meta
unzip -q data/CHAD_Meta.zip -d data/raw/chad_meta
```

After extraction, `data/raw/chad_meta/` must contain:

```text
chad_meta/
├── annotations/
├── anomaly_labels/
└── splits/
```

The viewer expects one annotation `.pkl` file and one anomaly-label `.npy` file per video, plus split text files such as `test_split_1.txt` and `test_split_2.txt`. The archive and extracted directory are ignored by Git and remain local.

## Start The Viewer

Use the extracted metadata directory:

```bash
python chad_meta_audit_viewer_v2.0.py \
  --data-dir data/raw/chad_meta \
  --out-dir runtime_v2.0
```

The default processing protocol uses `test_split_1` and `test_split_2`, keeps up to 500 candidate tracks, and adds 30 normal controls. The server prints a localhost URL, normally:

```text
http://127.0.0.1:8765/index_v2.0.html
```

The repository already contains a generated runtime snapshot and audit CSV. Running the command again regenerates playback assets from local metadata while preserving the v2 audit record store. Back up any new audit decisions before replacing the snapshot.

### Optional Video Overlay

The viewer can serve local videos without copying them into `runtime_v2.0/`. Pass a video directory whose filenames use the exact metadata video ID as their filename stem:

```text
videos/
├── 1_068_1.mp4
└── 3_089_1.mp4
```

Start the viewer with:

```bash
python chad_meta_audit_viewer_v2.0.py \
  --data-dir data/raw/chad_meta \
  --out-dir runtime_v2.0 \
  --video-dir /path/to/videos \
  --video-fps 30
```

The `视频底图` switch is enabled only when an exact filename match exists. The boxes, skeletons, and trajectories are drawn in the video element's intrinsic coordinate system and use the same `object-fit: contain` display rectangle. `--video-frame-origin` can be used when metadata frame 0 does not correspond to video time 0. If no video directory is provided, the original dark metadata view remains active.

The CHAD metadata payload contains pixel-coordinate observations, but its observed coordinate bounds should not be treated as the complete video resolution. When a video is available, the browser obtains the true width and height from the video metadata. FPS is supplied through `--video-fps`; if omitted, the viewer uses a 30 FPS fallback and marks that fallback in the interface.

### Alternative Split Or Port

```bash
python chad_meta_audit_viewer_v2.0.py \
  --data-dir data/raw/chad_meta \
  --out-dir runtime_v2.0 \
  --splits test_split_1 test_split_2 \
  --port 8876
```

The included `start_v2.0.sh` is a convenience launcher for a local copy that also contains a CHAD archive. For this public code-only repository, the explicit `--data-dir` command above is the recommended path.

## Audit Workflow

1. Enter a reviewer identifier.
2. Select a candidate track from the queue.
3. Play or step through the synchronized skeleton, box, trajectory, and anomaly timeline.
4. Compare the selected PID with all other visible PIDs.
5. Select one audit decision and, when needed, an ambiguity reason or attribute hint.
6. Save the decision to `runtime_v2.0/` and the root-level audit CSV.
7. Keep later audit exports under version control only when the annotations are intended to be public.

Historical reviewer spellings are compared robustly: `reviewer-a` and `reviewer_a` are treated as the same reviewer identity when records are restored. Existing v2 decisions take precedence over a legacy record with the same video/PID/reviewer key.

## Tests

Run the regression tests without any dataset:

```bash
python test_chad_meta_audit_viewer_v2.0.py
```

The tests cover record validation, reviewer alias handling, idempotent legacy CSV import, payload construction, candidate/control selection, persistence, and the local API.

## Design Notes

- The viewer does not infer an abnormal subject from a frame-level anomaly mark alone.
- A low-quality or missing observation should be recorded as ambiguous when the available metadata is insufficient.
- The tool is intended for local research auditing and dataset-protocol development, not for identity recognition or operational surveillance deployment.

## Citation And Data Access

Please cite the CHAD dataset according to its official release instructions and follow its license and access conditions. This repository is an independent audit utility and does not redistribute the dataset.

## License

No license is granted by this repository unless a separate license file is added. Dataset rights remain with the dataset authors and distributors.
