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

This public repository contains code, tests, and documentation only. It deliberately does **not** contain:

- CHAD or any other dataset;
- extracted metadata, video files, or archive files;
- audit decisions or reviewer records;
- generated playback JSON/HTML assets; or
- machine-specific paths, credentials, or browser data.

The `.gitignore` rules protect local datasets, `runtime_v2.0/`, `chad_audit_records.csv`, Python cache files, and common local configuration files. Keep audit outputs outside a public repository when working with real annotations.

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

Obtain CHAD metadata from its official distribution source and keep it outside this repository. The directory passed to `--data-dir` must contain:

```text
chad_meta/
├── annotations/
├── anomaly_labels/
└── splits/
```

The viewer expects one annotation `.pkl` file and one anomaly-label `.npy` file per video, plus split text files such as `test_split_1.txt` and `test_split_2.txt`.

## Start The Viewer

Use an absolute path to the local metadata directory:

```bash
python chad_meta_audit_viewer_v2.0.py \
  --data-dir /absolute/path/to/chad_meta \
  --out-dir /absolute/path/to/private_runtime_v2.0
```

The default processing protocol uses `test_split_1` and `test_split_2`, keeps up to 500 candidate tracks, and adds 30 normal controls. The server prints a localhost URL, normally:

```text
http://127.0.0.1:8765/index_v2.0.html
```

Use a private output directory for `--out-dir`. Generated playback assets and audit decisions are intentionally excluded from this repository.

### Alternative Split Or Port

```bash
python chad_meta_audit_viewer_v2.0.py \
  --data-dir /absolute/path/to/chad_meta \
  --out-dir /absolute/path/to/private_runtime_v2.0 \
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
6. Save the decision to the private runtime directory.
7. Export the local audit table only to a private location.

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
