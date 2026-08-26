#!/usr/bin/env python3
"""Build a CHAD_Meta audit viewer from bbox, skeleton, frame labels and optional videos."""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import mimetypes
import pickle
import random
import re
import threading
import webbrowser
from collections import defaultdict
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np

COCO_EDGES = [[0,1],[0,2],[1,3],[2,4],[5,6],[5,7],[7,9],[6,8],[8,10],[5,11],[6,12],[11,12],[11,13],[13,15],[12,14],[14,16]]
AUDIT_DECISIONS = {"abnormal_subject", "bystander", "ambiguous", "normal_control"}
AUDIT_FIELDS = [
    "item_id", "video_id", "person_id", "decision", "ambiguity_reason",
    "attribute_hint", "reviewer_id", "notes", "updated_at",
]

VERSION = "v2.0"
PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_CHAD_DIR = PROJECT_DIR / "data" / "raw" / "chad_meta"
DEFAULT_RUNTIME_DIR = PROJECT_DIR / f"runtime_{VERSION}"
ENTRY_FILE = f"index_{VERSION}.html"
INDEX_FILE = f"index_{VERSION}.json"
AUDIT_SHEET_FILE = f"audit_sheet_{VERSION}.csv"
AUDIT_RECORDS_FILE = f"audit_records_{VERSION}.json"
AUDIT_RECORDS_CSV_FILE = f"audit_records_{VERSION}.csv"
ITEMS_DIR_NAME = "items"
LEGACY_AUDIT_CSV_FILE = PROJECT_DIR / "chad_audit_records.csv"
VIDEO_EXTENSIONS = (".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm")


def match_video_file(
    video_dir: Path | None,
    video_id: str,
    extensions: tuple[str, ...] = VIDEO_EXTENSIONS,
) -> Path | None:
    """Match one video by exact filename stem.

    The metadata video id must match the video filename stem exactly, for
    example ``1_068_1`` matches ``1_068_1.mp4``.  No fuzzy matching is used;
    this keeps future video replacements auditable and prevents an unrelated
    scene from being attached to a label payload.
    """
    if video_dir is None:
        return None
    root = Path(video_dir)
    if not root.is_dir():
        return None
    video_id = str(video_id).strip()
    if not video_id:
        return None
    for extension in extensions:
        candidate = root / f"{video_id}{extension}"
        if candidate.is_file():
            return candidate
    matches = sorted(
        path for path in root.rglob("*")
        if path.is_file()
        and path.suffix.lower() in extensions
        and path.stem == video_id
    )
    return matches[0] if matches else None


def reviewer_identity_key(value: Any) -> str:
    """Return a stable comparison key for historical reviewer spellings."""
    normalized = str(value).strip().casefold()
    return re.sub(r"[-\s]+", "_", normalized)


def audit_record_key(record: dict[str, Any]) -> tuple[str, str, str]:
    return (
        str(record.get("video_id", "")).strip(),
        str(record.get("person_id", "")).strip(),
        reviewer_identity_key(record.get("reviewer_id", "")),
    )


def validate_audit_record(record: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize one independent reviewer decision."""
    if not isinstance(record, dict):
        raise ValueError("audit record must be a JSON object")
    decision = str(record.get("decision", "")).strip()
    if decision not in AUDIT_DECISIONS:
        raise ValueError("decision must be one of: " + ", ".join(sorted(AUDIT_DECISIONS)))
    reviewer_id = str(record.get("reviewer_id", "")).strip()
    if not reviewer_id:
        raise ValueError("reviewer_id is required")
    ambiguity_reason = str(record.get("ambiguity_reason", "")).strip()
    if decision == "ambiguous" and not ambiguity_reason:
        raise ValueError("ambiguity_reason is required for an ambiguous decision")
    try:
        item_id = int(record.get("item_id"))
    except (TypeError, ValueError) as exc:
        raise ValueError("item_id must be an integer") from exc
    if item_id < 1:
        raise ValueError("item_id must be positive")
    return {
        "item_id": item_id,
        "video_id": str(record.get("video_id", "")).strip(),
        "person_id": str(record.get("person_id", "")).strip(),
        "decision": decision,
        "ambiguity_reason": ambiguity_reason,
        "attribute_hint": str(record.get("attribute_hint", "")).strip(),
        "reviewer_id": reviewer_id,
        "notes": str(record.get("notes", "")).strip(),
        "updated_at": str(record.get("updated_at", "")).strip()
        or datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def load_audit_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(data, list):
        return []
    records = []
    for row in data:
        try:
            records.append(validate_audit_record(row))
        except ValueError:
            continue
    return records


def load_audit_csv(path: Path) -> list[dict[str, Any]]:
    """Read a legacy/exported audit CSV without changing the source file."""
    if not path.exists():
        return []
    records = []
    try:
        with path.open("r", newline="", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                try:
                    records.append(validate_audit_record(row))
                except ValueError:
                    continue
    except (OSError, csv.Error):
        return []
    return records


def import_legacy_audit_records(
    records_path: Path,
    csv_path: Path,
    legacy_path: Path = LEGACY_AUDIT_CSV_FILE,
) -> int:
    """Merge missing legacy decisions into the v2 JSON/CSV persistence pair.

    Existing v2 decisions win for the same video/PID/reviewer key, so rerunning
    the launcher cannot overwrite a newer decision made in the v2 interface.
    """
    legacy_records = load_audit_csv(legacy_path)
    if not legacy_records:
        return 0
    current_records = load_audit_records(records_path)
    existing_keys = {audit_record_key(row) for row in current_records}
    missing = [row for row in legacy_records if audit_record_key(row) not in existing_keys]
    if not missing:
        return 0
    merged = current_records + missing
    merged.sort(key=lambda row: (row["video_id"], row["person_id"], row["reviewer_id"]))
    records_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = records_path.with_suffix(records_path.suffix + ".tmp")
    temp_path.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
    temp_path.replace(records_path)
    write_audit_csv(csv_path, merged)
    return len(missing)


def write_audit_csv(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=AUDIT_FIELDS, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(sorted(records, key=lambda row: (row["video_id"], row["person_id"], row["reviewer_id"])))
    temp_path = path.with_suffix(path.suffix + ".tmp")
    temp_path.write_text(buffer.getvalue(), encoding="utf-8")
    temp_path.replace(path)


def persist_audit_record(records_path: Path, csv_path: Path, record: dict[str, Any]) -> dict[str, Any]:
    normalized = validate_audit_record(record)
    records = load_audit_records(records_path)
    key = audit_record_key(normalized)
    records = [row for row in records if audit_record_key(row) != key]
    records.append(normalized)
    records.sort(key=lambda row: (row["video_id"], row["person_id"], row["reviewer_id"]))
    records_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = records_path.with_suffix(records_path.suffix + ".tmp")
    temp_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    temp_path.replace(records_path)
    write_audit_csv(csv_path, records)
    return normalized


def read_split_names(split_dir: Path, split_names: list[str]) -> dict[str, list[str]]:
    memberships: dict[str, list[str]] = defaultdict(list)
    for split_name in split_names:
        p = split_dir / (split_name + '.txt')
        if not p.exists():
            raise FileNotFoundError(p)
        for line in p.read_text(encoding='utf-8', errors='ignore').splitlines():
            line = line.strip()
            if line:
                memberships[Path(line).stem].append(split_name)
    return dict(memberships)


def clean_float(x: Any) -> float | None:
    try:
        v = float(x)
    except Exception:
        return None
    if math.isnan(v) or math.isinf(v):
        return None
    return round(v, 3)


def person_record(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        return None
    bbox = np.asarray(value[0], dtype=np.float32).reshape(-1)
    kpts = np.asarray(value[1], dtype=np.float32)
    if bbox.size < 4 or kpts.ndim != 2 or kpts.shape[1] < 3:
        return None
    # CHAD_Meta stores bbox as [x, y, w, h], but keypoints are serialized as
    # [y, x, confidence]. Convert keypoints to the viewer convention [x, y, c]
    # so skeletons and boxes share the same image coordinate system.
    kpts_xyc = np.stack([kpts[:, 1], kpts[:, 0], kpts[:, 2]], axis=1)
    return {
        'bbox': [clean_float(v) for v in bbox[:4]],
        'kpts': [[clean_float(x), clean_float(y), clean_float(c)] for x, y, c in kpts_xyc[:, :3]],
    }


def load_chad_video(ann_path: Path, label_path: Path):
    with ann_path.open('rb') as f:
        raw = pickle.load(f)
    labels = np.load(label_path) if label_path.exists() else np.zeros(0, dtype=np.uint8)
    frames = {}
    for frame_key, persons in raw.items():
        try:
            frame = int(frame_key)
        except Exception:
            continue
        if not isinstance(persons, dict):
            continue
        out = {}
        for pid, value in persons.items():
            rec = person_record(value)
            if rec is not None:
                out[str(pid)] = rec
        if out:
            frames[frame] = out
    return frames, labels


def build_tracks(frames: dict[int, dict[str, dict[str, Any]]], labels: np.ndarray):
    by_pid = defaultdict(list)
    for frame, persons in frames.items():
        for pid in persons:
            by_pid[pid].append(frame)
    rows = []
    for pid, obs in by_pid.items():
        obs = sorted(obs)
        valid = [f for f in obs if 0 <= f < len(labels)]
        overlap = sum(1 for f in valid if labels[f] > 0)
        rows.append({
            'person_id': pid,
            'first_frame': obs[0],
            'last_frame': obs[-1],
            'num_observed_frames': len(obs),
            'track_span_frames': obs[-1] - obs[0] + 1,
            'num_anomaly_labeled_observed_frames': overlap,
            'anomaly_overlap_ratio_observed': overlap / len(obs) if obs else 0.0,
            'auto_candidate_label': int(overlap > 0),
        })
    return rows


def select_audit_rows(
    positive_rows: list[dict[str, Any]],
    control_rows: list[dict[str, Any]],
    max_items: int,
) -> list[dict[str, Any]]:
    """Reserve sampled controls, then group the resulting queue by video."""
    ranked_positive = sorted(
        positive_rows,
        key=lambda row: -float(row["anomaly_overlap_ratio_observed"]),
    )
    if max_items > 0:
        retained_controls = control_rows[:min(len(control_rows), max_items)]
        positive_limit = max(0, max_items - len(retained_controls))
        selected = ranked_positive[:positive_limit] + retained_controls
    else:
        selected = ranked_positive + control_rows

    def group_key(row: dict[str, Any]):
        pid = str(row["person_id"])
        pid_key: tuple[int, int | str] = (0, int(pid)) if pid.isdigit() else (1, pid)
        return str(row["video_id"]), pid_key

    return sorted(selected, key=group_key)


def focused_frame_range(obs_frames: list[int], labels: np.ndarray, pad: int, max_frames: int) -> list[int]:
    full_start, full_end = min(obs_frames), max(obs_frames)
    if full_end - full_start + 1 <= max_frames:
        return list(range(full_start, full_end + 1))
    overlap = [f for f in obs_frames if 0 <= f < len(labels) and labels[f] > 0] if labels.size else []
    if overlap:
        start = max(min(overlap) - pad, full_start)
        end = min(max(overlap) + pad, full_end)
    else:
        start, end = full_start, full_end
    chosen = list(range(start, end + 1))
    if len(chosen) <= max_frames:
        return chosen
    idx = np.linspace(0, len(chosen) - 1, max_frames).round().astype(int)
    return [chosen[i] for i in idx]


def make_item_payload(
    video_id: str,
    target_pid: str,
    frames,
    labels,
    pad: int,
    max_frames: int,
    video_path: Path | None = None,
    video_fps: float | None = None,
    video_frame_origin: int = 0,
):
    obs_frames = sorted(f for f, persons in frames.items() if target_pid in persons)
    chosen = focused_frame_range(obs_frames, labels, pad, max_frames)
    payload_frames = []
    trajectories: dict[str, list[list[float | int]]] = defaultdict(list)
    confidences: list[float] = []
    xs, ys = [], []
    for f in chosen:
        persons = frames.get(f, {})
        out_persons = {}
        for pid, rec in persons.items():
            out_persons[pid] = rec
            bbox = rec.get('bbox') or []
            if len(bbox) >= 4 and bbox[0] is not None and bbox[1] is not None:
                xs.extend([bbox[0], bbox[0] + (bbox[2] or 0)])
                ys.extend([bbox[1], bbox[1] + (bbox[3] or 0)])
                trajectories[pid].append([
                    f,
                    round(float(bbox[0] + (bbox[2] or 0) / 2), 3),
                    round(float(bbox[1] + (bbox[3] or 0) / 2), 3),
                ])
            for x, y, c in rec.get('kpts', []):
                if x is not None and y is not None and (c is None or c > 0.05):
                    xs.append(x); ys.append(y)
                    if pid == target_pid and c is not None:
                        confidences.append(float(c))
        payload_frames.append({'frame': f, 'anomaly': int(labels[f] > 0) if 0 <= f < len(labels) else 0, 'persons': out_persons})
    anomaly_intervals = []
    interval_start = None
    previous = None
    for row in payload_frames:
        if row['anomaly'] and interval_start is None:
            interval_start = row['frame']
        if interval_start is not None and (not row['anomaly'] or (previous is not None and row['frame'] > previous + 1)):
            anomaly_intervals.append([interval_start, previous])
            interval_start = row['frame'] if row['anomaly'] else None
        previous = row['frame']
    if interval_start is not None and previous is not None:
        anomaly_intervals.append([interval_start, previous])
    observed = sum(1 for row in payload_frames if target_pid in row['persons'])
    video_url = f"/api/video?video_id={video_id}" if video_path is not None else None
    return {
        'video_id': video_id,
        'target_pid': target_pid,
        'video': {
            'matched': video_path is not None,
            'filename': video_path.name if video_path is not None else None,
            'url': video_url,
            'fps': clean_float(video_fps),
            'frame_origin': int(video_frame_origin),
            # The browser fills these from HTMLVideoElement.videoWidth and
            # videoHeight after metadata loading.  They are not inferred from
            # the observed bbox extent.
            'width': None,
            'height': None,
        },
        'edges': COCO_EDGES,
        'bounds': {'min_x': min(xs) if xs else 0, 'max_x': max(xs) if xs else 1920, 'min_y': min(ys) if ys else 0, 'max_y': max(ys) if ys else 1080},
        'candidate_stats': {
            'observed_frames_in_window': observed,
            'window_frames': len(payload_frames),
            'observation_coverage': observed / len(payload_frames) if payload_frames else 0.0,
            'mean_keypoint_confidence': float(np.mean(confidences)) if confidences else None,
        },
        'anomaly_intervals': anomaly_intervals,
        'trajectories': dict(trajectories),
        'frames': payload_frames,
    }


def write_html(
    path: Path,
    index_file: str,
    post_label_tail_seconds: float = 1.0,
) -> None:
    html = r'''<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>CHAD 人员级异常主体审计</title>
<style>
:root{--ink:#17212b;--muted:#657383;--line:#d9e0e6;--paper:#f3f5f6;--panel:#fff;--nav:#18232d;--candidate:#0787a8;--subject:#d83b32;--anomaly:#e99b2f;--other:#8996a3;--ok:#237a57;--focus:#0a6380}
*{box-sizing:border-box}html,body{height:100%;margin:0}body{font-family:"Avenir Next","Noto Sans SC","PingFang SC",sans-serif;color:var(--ink);background:var(--paper);letter-spacing:0;overflow:hidden;display:flex;flex-direction:column}
button,input,select,textarea{font:inherit}button{cursor:pointer}.topbar{min-height:58px;flex:0 0 auto;background:var(--nav);color:#fff;display:flex;align-items:center;flex-wrap:wrap;gap:10px 18px;padding:8px 18px;border-bottom:3px solid var(--anomaly)}
.brand{font-size:17px;font-weight:700;white-space:nowrap;flex:0 0 auto}.purpose{font-size:12px;color:#c5d0d8;flex:1 1 220px;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.reviewer{display:flex;align-items:center;gap:7px;font-size:12px;flex:0 0 auto}.reviewer input{width:130px;min-width:0;background:#26343f;border:1px solid #536471;color:#fff;padding:7px 9px}.progress{min-width:118px;flex:0 0 auto;font-size:12px;color:#dfe7ec}.export{flex:0 0 auto;white-space:nowrap;border:1px solid #71808b;color:#fff;background:transparent;padding:7px 10px;text-decoration:none;font-size:12px}
.app{flex:1 1 auto;min-height:0;height:auto;display:grid;grid-template-columns:260px minmax(560px,1fr) 420px}.queue,.audit{background:var(--panel);min-width:0;min-height:0;overflow:auto}.queue{border-right:1px solid var(--line)}.audit{border-left:1px solid var(--line)}
.section-head{padding:14px;border-bottom:1px solid var(--line);position:sticky;top:0;background:#fff;z-index:3;box-shadow:0 1px 0 rgba(23,33,43,.04)}.section-head h1,.section-head h2{font-size:15px;margin:0 0 8px}.explain{font-size:12px;line-height:1.55;color:var(--muted)}
.filters{display:grid;grid-template-columns:1fr 110px;gap:7px;margin-top:10px}.filters input,.filters select,.field input,.field select,.field textarea{width:100%;border:1px solid #bcc7cf;background:#fff;padding:8px;color:var(--ink)}
.queue-list{padding:0 10px 16px}.video-group{font-size:11px;font-weight:700;color:#53616d;padding:13px 5px 5px;border-bottom:1px solid #edf0f2;text-transform:uppercase}.queue-item{width:100%;text-align:left;border:0;border-left:3px solid transparent;background:#fff;padding:9px 9px;margin:2px 0}.queue-item:hover{background:#f1f6f8}.queue-item.active{border-left-color:var(--candidate);background:#e9f5f7}.queue-item.done{border-left-color:var(--ok)}.queue-title{display:flex;justify-content:space-between;gap:8px;font-size:13px;font-weight:700}.queue-meta{font-size:11px;color:var(--muted);margin-top:4px;line-height:1.45}.decision-tag{font-size:10px;font-weight:600;color:var(--ok)}
.viewer{min-width:0;min-height:0;display:grid;grid-template-rows:auto minmax(320px,1fr) 120px auto;gap:0;padding:12px}.toolbar{display:flex;align-items:center;align-content:center;flex-wrap:wrap;gap:7px;border:1px solid var(--line);border-bottom:0;background:#fff;padding:7px;min-width:0;min-height:48px}.toolbar button{flex:0 0 auto;white-space:nowrap;border:1px solid #b8c3cb;background:#fff;padding:6px 10px}.toolbar button:hover{background:#eef3f5}.status{font-size:12px;color:#465561;min-width:120px;flex:1 1 180px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.frame-badge{flex:0 0 auto;font-size:11px;font-weight:700;padding:5px 8px;background:#edf1f3;white-space:nowrap}.frame-badge.anomaly{background:#fff0d9;color:#945c0a}
.video-layer-toggle{display:flex;align-items:center;gap:4px;flex:0 0 auto;font-size:11px;color:#40505c;white-space:nowrap;padding:4px 6px;border:1px solid #b8c3cb;background:#fff}.video-layer-toggle input{accent-color:var(--focus)}.video-layer-toggle input:disabled{cursor:not-allowed}.rate-control{display:flex;align-items:center;gap:4px;flex:0 0 auto;color:#40505c;font-size:11px;white-space:nowrap}.rate-control select{width:64px;border:1px solid #b8c3cb;background:#fff;color:var(--ink);padding:5px 3px}.video-status{font-size:10px;color:var(--muted);white-space:nowrap;min-width:0;max-width:150px;flex:0 1 150px;overflow:hidden;text-overflow:ellipsis}.canvas-wrap{position:relative;min-height:0;background:#101820;border:1px solid #263743;overflow:hidden}.canvas-wrap.video-mode{background:#000}.canvas-wrap canvas,.timeline-wrap canvas{display:block;width:100%;height:100%}.canvas-wrap .video-layer{display:none;position:absolute;inset:0;width:100%;height:100%;object-fit:contain;background:#000;z-index:1}.canvas-wrap.video-mode .video-layer{display:block}.canvas-wrap canvas{position:relative;z-index:2}.legend{position:absolute;left:13px;top:12px;max-width:calc(100% - 72px);background:rgba(12,20,27,.88);color:#e8eef2;padding:8px 10px;font-size:11px;line-height:1.7;border-left:3px solid var(--anomaly);z-index:3}.canvas-wrap.video-mode .legend{background:rgba(12,20,27,.78)}.compare-open{position:absolute;right:0;top:0;z-index:4;width:46px;height:46px;padding:0;border:0;background:transparent;color:#aebbc4;font-family:"Avenir Next","Noto Sans Symbols 2",sans-serif;font-size:22px;font-weight:700;line-height:1}.compare-open:hover{background:rgba(255,255,255,.08);color:#fff}.compare-open:focus-visible{outline:1px solid rgba(220,231,238,.72);outline-offset:-5px}.compare-open:disabled{opacity:.32;cursor:not-allowed}.dot{display:inline-block;width:9px;height:9px;margin:0 5px 0 10px}.dot:first-child{margin-left:0}.dot.candidate{background:var(--candidate)}.dot.subject{background:var(--subject)}.dot.other{background:var(--other)}
.timeline-wrap{background:#fff;border:1px solid var(--line);border-top:0;min-height:0}.scrubber{display:flex;align-items:center;gap:10px;background:#fff;border:1px solid var(--line);border-top:0;padding:7px 10px;font-size:11px;color:var(--muted)}.scrubber input{width:100%}
.audit-content{padding:14px;min-width:0}.context-warning{font-size:12px;line-height:1.55;background:#fff5e6;border-left:4px solid var(--anomaly);padding:10px;margin-bottom:14px;overflow-wrap:anywhere}.metrics{display:grid;grid-template-columns:1fr 1fr;border-top:1px solid var(--line);border-left:1px solid var(--line);margin-bottom:14px}.metric{min-width:0;padding:8px;border-right:1px solid var(--line);border-bottom:1px solid var(--line)}.metric small{display:block;color:var(--muted);font-size:10px}.metric strong{display:block;font-size:13px;margin-top:3px;overflow-wrap:anywhere}
.same-video{display:flex;flex-wrap:wrap;gap:5px;margin:8px 0 15px}.pid-button{border:1px solid #b9c5cd;background:#fff;padding:5px 8px;font-size:11px}.pid-button.active{border-color:var(--candidate);background:#e9f5f7;color:#075d72}.subhead{font-size:12px;font-weight:700;margin:15px 0 7px;color:#33414c}.decisions{display:grid;grid-template-columns:1fr 1fr;border:1px solid var(--line)}.decision{display:flex;align-items:center;gap:7px;padding:9px;border:0;border-right:1px solid var(--line);border-bottom:1px solid var(--line);background:#fff;text-align:left;font-size:12px}.decision:nth-child(2n){border-right:0}.decision:nth-last-child(-n+2){border-bottom:0}.decision.selected{background:#e9f5f7;box-shadow:inset 4px 0 var(--candidate)}.decision input{accent-color:var(--candidate)}
.field{margin-top:10px}.field label{display:block;font-size:11px;font-weight:700;margin-bottom:5px}.field textarea{height:74px;resize:vertical}.field-help{font-size:10px;color:var(--muted);margin-top:4px;line-height:1.4}.save-row{display:flex;gap:8px;margin-top:13px}.save{flex:1;border:0;background:var(--focus);color:#fff;padding:10px;font-weight:700}.next-pending{border:1px solid #aebbc4;background:#fff;padding:9px}.save-message{font-size:11px;min-height:18px;margin-top:7px}.save-message.error{color:#a62b25}.save-message.ok{color:var(--ok)}
.empty{padding:22px 12px;text-align:center;color:var(--muted);font-size:12px}
.compare-dialog{width:100vw;height:100vh;max-width:none;max-height:none;margin:0;padding:0;border:0;background:#0d161d;color:#f3f6f8}.compare-dialog::backdrop{background:rgba(4,9,13,.86)}.compare-shell{height:100%;display:grid;grid-template-rows:auto minmax(0,1fr) auto}.compare-bar,.compare-controls{display:flex;align-items:center;gap:10px;padding:12px 16px;background:#14212a}.compare-bar{border-bottom:1px solid #34434f}.compare-title{font-size:15px;font-weight:700;flex:1}.compare-meta{font-size:12px;color:#bdc9d1}.compare-close,.compare-controls button{border:1px solid #64737e;background:#1e303b;color:#fff;padding:7px 10px}.compare-close:hover,.compare-controls button:hover{background:#2d4553}.compare-grid{min-height:0;display:grid;grid-template-columns:1fr 1fr;gap:1px;background:#34434f}.compare-panel{min-width:0;min-height:0;display:grid;grid-template-rows:auto minmax(0,1fr);background:#090f14}.compare-panel h3{margin:0;padding:10px 14px;font-size:12px;font-weight:600;background:#101b22;color:#cfd9df}.compare-video-wrap,.compare-label-wrap{min-height:0;position:relative;overflow:hidden;background:#000}.compare-video-wrap video,.compare-label-wrap canvas{display:block;width:100%;height:100%;object-fit:contain}.compare-label-wrap canvas{background:#101820}.compare-controls{border-top:1px solid #34434f}.compare-controls input{flex:1;min-width:120px}.compare-frame{font-size:12px;color:#d6e1e7;white-space:nowrap}.compare-help{font-size:11px;color:#9aabb6}@media(max-width:760px){.compare-grid{grid-template-columns:1fr;grid-template-rows:1fr 1fr}.compare-bar,.compare-controls{padding:8px 10px}.compare-meta,.compare-help{display:none}}
@media(max-width:1250px){.topbar{gap:8px 12px;padding-left:12px;padding-right:12px}.purpose{display:none}.app{grid-template-columns:235px minmax(0,1fr) 320px}.viewer{padding:10px}}
@media(max-width:1050px){.app{grid-template-columns:230px minmax(0,1fr);grid-template-rows:minmax(0,1fr) auto}.queue{grid-column:1;grid-row:1 / span 2}.viewer{grid-column:2;grid-row:1}.audit{grid-column:2;grid-row:2;position:static;width:auto;max-height:52vh;overflow:auto;border-left:0;border-top:1px solid var(--line);box-shadow:none}.audit .section-head{position:static}.viewer{padding:9px}.toolbar{gap:6px}.status{flex-basis:160px}}
@media(max-width:820px){body{overflow:auto;display:block}.topbar{position:sticky;top:0;z-index:10;padding:8px 10px}.brand{font-size:15px}.reviewer input{width:118px}.progress{display:none}.app{display:block;height:auto;min-height:0}.queue{height:260px;max-height:34vh;border-right:0;border-bottom:1px solid var(--line)}.viewer{height:auto;min-height:680px;margin:0;padding:8px;grid-template-rows:auto minmax(320px,55vh) 110px auto}.audit{max-height:none;overflow:visible;border-top:0}.toolbar{gap:5px;padding:6px}.toolbar button{padding:6px 8px}.status{flex-basis:100%;order:10}.video-status{max-width:140px}.section-head{position:static}.filters{grid-template-columns:minmax(0,1fr) 110px}}
@media(max-width:560px){.topbar{gap:7px 9px}.reviewer{font-size:11px}.reviewer input{width:105px}.export{padding:7px 8px}.filters{grid-template-columns:1fr}.decisions{grid-template-columns:1fr}.decision,.decision:nth-child(2n),.decision:nth-last-child(-n+2){border-right:0;border-bottom:1px solid var(--line)}.decision:last-child{border-bottom:0}.save-row{flex-wrap:wrap}.save,.next-pending{flex:1 1 160px}}
</style>
</head>
<body>
<header class="topbar"><div class="brand">CHAD 人员级异常主体审计</div><div class="purpose">已知帧级异常区间，确认异常证据属于哪条人员轨迹</div><label class="reviewer">审计者 <input id="reviewer" placeholder="例如 reviewer_a"/></label><div class="progress" id="progress">0 / 0 已完成</div><a class="export" href="/api/export.csv" download>导出 CSV</a></header>
<div class="app">
<aside class="queue"><div class="section-head"><h1>候选轨迹</h1><div class="explain">PID 是当前视频片段内的局部轨迹编号，不是跨视频唯一身份。同一视频会列出多个 PID，需逐一判断。</div><div class="filters"><input id="filter" placeholder="搜索视频或 PID"/><select id="status-filter"><option value="all">全部状态</option><option value="pending">仅待审计</option><option value="done">仅已审计</option><option value="candidate">异常重叠候选</option><option value="control">正常对照</option></select></div></div><div class="queue-list" id="list"></div></aside>
<main class="viewer"><div class="toolbar"><button id="prev-item">上一轨迹</button><button id="play">播放</button><button id="skip-back" title="后退 5 秒">-5 秒</button><button id="skip-forward" title="前进 5 秒">+5 秒</button><label class="rate-control" title="调整视频和标签动画的播放速度">倍速 <select id="playback-rate"><option value="0.5">0.5×</option><option value="0.75">0.75×</option><option value="1" selected>1×</option><option value="1.25">1.25×</option><option value="1.5">1.5×</option><option value="2">2×</option></select></label><button id="next-item">下一轨迹</button><button id="prev-frame">上一帧</button><button id="next-frame">下一帧</button><label class="video-layer-toggle" title="按视频文件名与视频片段 ID 精确匹配"><input id="video-layer" type="checkbox" disabled/>视频底图</label><span class="video-status" id="video-status">未匹配视频</span><span class="status" id="status">正在载入</span><span class="frame-badge" id="frame-badge">未载入</span></div><div class="canvas-wrap" id="canvas-wrap"><video id="video-layer-element" class="video-layer" playsinline preload="metadata"></video><canvas id="scene"></canvas><div class="legend"><span class="dot candidate"></span>当前候选 <span class="dot subject"></span>已确认异常主体 <span class="dot other"></span>同帧其他人员<br/>视频图层开启后，标注坐标按视频原始像素比例叠加；轨迹线表示人员框中心路径</div><button class="compare-open" id="compare-open" title="全屏对比预览" aria-label="全屏对比预览" disabled>⛶</button></div><div class="timeline-wrap"><canvas id="timeline"></canvas></div><div class="scrubber"><span id="range-start">-</span><input id="slider" type="range" min="0" max="0" value="0"/><span id="range-end">-</span></div></main>
<aside class="audit"><div class="section-head"><h2>人员归属判定</h2><div class="explain">帧级橙色区间只说明画面存在异常，不代表当前 PID 是异常主体。</div></div><div class="audit-content"><div class="context-warning">没有原始视频时，骨架和轨迹可能不足以区分主体。证据不足必须选择无法判断，不要根据异常时间重叠强行标注。</div><div class="metrics" id="metrics"></div><div class="subhead">当前回放窗口全部 PID</div><div class="same-video" id="same-video"></div><div class="field-help">点击任一 PID 切换蓝色候选；每个人员的结论独立保存。</div><div class="subhead">审计结论（四选一）</div><div class="decisions" id="decisions"><label class="decision"><input type="radio" name="decision" value="abnormal_subject"/>异常主体</label><label class="decision"><input type="radio" name="decision" value="bystander"/>旁观者</label><label class="decision"><input type="radio" name="decision" value="ambiguous"/>无法判断 / Ignore</label><label class="decision"><input type="radio" name="decision" value="normal_control"/>正常对照</label></div><div class="field"><label for="ambiguity">无法判断原因</label><select id="ambiguity"><option value="">请选择</option><option value="insufficient_metadata">仅凭骨架轨迹证据不足</option><option value="track_too_short">轨迹过短</option><option value="identity_switch">疑似身份切换</option><option value="multiple_candidates">多名人员均可能异常</option><option value="pose_unreliable">关键点质量不足</option><option value="other">其他</option></select></div><div class="field"><label for="attribute">主要可见证据（可选，不作为行为类别）</label><select id="attribute"><option value="">未指定</option><option value="pose">局部姿态变化</option><option value="speed">速度变化</option><option value="direction">方向或折返</option><option value="dwell">停驻</option><option value="region">区域或路径</option><option value="interaction">人员交互</option><option value="mixed">多种证据</option></select></div><div class="field"><label for="notes">审计备注</label><textarea id="notes" placeholder="记录可见证据、冲突信息或需要仲裁的原因"></textarea><div class="field-help">结论按当前审计者独立保存；第二名审计者使用不同审计者编号。</div></div><div class="save-row"><button class="save" id="save">保存当前结论</button><button class="next-pending" id="next-pending">下一条待审计</button></div><div class="save-message" id="save-message"></div></div></aside>
</div>
<dialog class="compare-dialog" id="compare-dialog"><div class="compare-shell"><header class="compare-bar"><div class="compare-title">视频与标签同步对比</div><div class="compare-meta" id="compare-meta">未载入</div><button class="compare-close" id="compare-close" title="关闭全屏对比预览">关闭</button></header><div class="compare-grid"><section class="compare-panel"><h3>原始视频</h3><div class="compare-video-wrap"><video id="compare-video" playsinline preload="metadata"></video></div></section><section class="compare-panel"><h3>标签动画</h3><div class="compare-label-wrap"><canvas id="compare-canvas"></canvas></div></section></div><footer class="compare-controls"><button id="compare-prev" title="上一帧">上一帧</button><button id="compare-play" title="播放或暂停">播放</button><button id="compare-next" title="下一帧">下一帧</button><button id="compare-skip-back" title="后退 5 秒">-5 秒</button><button id="compare-skip-forward" title="前进 5 秒">+5 秒</button><label class="rate-control">倍速 <select id="compare-playback-rate"><option value="0.5">0.5×</option><option value="0.75">0.75×</option><option value="1" selected>1×</option><option value="1.25">1.25×</option><option value="1.5">1.5×</option><option value="2">2×</option></select></label><input id="compare-slider" type="range" min="0" max="0" value="0"/><span class="compare-frame" id="compare-frame">-</span><span class="compare-help">Esc 关闭</span></footer></div></dialog>
<script>
const COLORS={candidate:'#0787a8',subject:'#d83b32',other:'#8996a3',anomaly:'#e99b2f',grid:'#34434f',text:'#cbd5dc'};
const DEFAULT_POST_LABEL_TAIL_SECONDS=__POST_LABEL_TAIL_SECONDS__;
let indexData=[],records=[],current=null,currentIdx=0,frameIdx=0,timer=null,filteredIndices=[],activePid=null;
const scene=document.getElementById('scene'),timeline=document.getElementById('timeline'),canvasWrap=document.getElementById('canvas-wrap'),videoElement=document.getElementById('video-layer-element'),videoLayer=document.getElementById('video-layer'),compareDialog=document.getElementById('compare-dialog'),compareVideo=document.getElementById('compare-video'),compareCanvas=document.getElementById('compare-canvas'),compareOpen=document.getElementById('compare-open');
const sceneCtx=scene.getContext('2d'),timelineCtx=timeline.getContext('2d');
const compareCtx=compareCanvas.getContext('2d');
const reviewerInput=document.getElementById('reviewer');
const decisionLabels={abnormal_subject:'异常主体',bystander:'旁观者',ambiguous:'无法判断',normal_control:'正常对照'};
let videoAnimationFrame=null,compareAnimationFrame=null,videoFrameCallback=null,compareFrameCallback=null,mainVideoSeeking=false,compareVideoSeeking=false,mainOverlayFrameIdx=null,compareOverlayFrameIdx=null,mainPlaybackCapped=false,comparePlaybackCapped=false;
function escapeHtml(value){return String(value??'').replace(/[&<>'"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;',"'":'&#39;','"':'&quot;'}[c]));}
function reviewer(){return reviewerInput.value.trim();}
function reviewerKey(value){return String(value??'').trim().toLowerCase().replace(/[\-\s]+/g,'_');}
function recordForPerson(videoId,pid){return records.find(r=>r.video_id===String(videoId)&&r.person_id===String(pid)&&reviewerKey(r.reviewer_id)===reviewerKey(reviewer()));}
function recordFor(item){return recordForPerson(item.video_id,item.person_id);}
function setCanvasSize(canvas){const rect=canvas.getBoundingClientRect(),ratio=window.devicePixelRatio||1;const width=Math.max(1,Math.round(rect.width*ratio)),height=Math.max(1,Math.round(rect.height*ratio));if(canvas.width!==width||canvas.height!==height){canvas.width=width;canvas.height=height;}return ratio;}
async function fetchJson(url,options){const response=await fetch(url,options);const body=await response.json().catch(()=>({error:'服务器返回无效响应'}));if(!response.ok)throw new Error(body.error||`HTTP ${response.status}`);return body;}
function videoAvailable(){return Boolean(current?.video?.matched&&current.video.url);}
function videoIsActive(){return videoAvailable()&&videoLayer.checked;}
function videoFps(){const fps=Number(current?.video?.fps);return Number.isFinite(fps)&&fps>0?fps:30;}
function playbackRate(){const rate=Number(document.getElementById('playback-rate').value);return Number.isFinite(rate)&&rate>0?rate:1;}
function setPlaybackRate(value){const rate=Number(value),safe=Number.isFinite(rate)&&rate>0?rate:1;document.getElementById('playback-rate').value=String(safe);document.getElementById('compare-playback-rate').value=String(safe);videoElement.playbackRate=safe;compareVideo.playbackRate=safe;if(timer){clearInterval(timer);timer=null;startLabelPlayback();}}
function frameToVideoTime(frame){const origin=Number(current?.video?.frame_origin)||0;return Math.max(0,(Number(frame)-origin)/videoFps());}
function videoTimeToFrame(time){const origin=Number(current?.video?.frame_origin)||0;return origin+Number(time)*videoFps();}
function nearestFrameIndex(frameNumber){if(!current?.frames?.length)return 0;let best=0,bestDistance=Infinity;current.frames.forEach((row,index)=>{const distance=Math.abs(Number(row.frame)-frameNumber);if(distance<bestDistance){best=index;bestDistance=distance;}});return best;}
function labelWindow(){if(!current?.frames?.length)return {start:0,end:0,frameDuration:1/30};const frameDuration=1/videoFps();return {start:frameToVideoTime(current.frames[0].frame),end:frameToVideoTime(current.frames.at(-1).frame),frameDuration};}
function labelFrameIndexAtMediaTime(time){if(!current?.frames?.length||!Number.isFinite(Number(time)))return null;const sourceFrame=videoTimeToFrame(time),next=nearestFrameIndex(sourceFrame),row=current.frames[next],candidate=Number(row?.frame);if(!row||!Object.keys(row.persons||{}).length)return null;return Math.abs(candidate-sourceFrame)<=.55?next:null;}
function videoEndTime(video){if(Number.isFinite(video.duration)&&video.duration>0)return Math.max(0,video.duration-.001);return labelWindow().end;}
function auditPlaybackWindow(video){const label=labelWindow(),tail=Number(DEFAULT_POST_LABEL_TAIL_SECONDS),safeTail=Number.isFinite(tail)&&tail>=0?tail:1;return {start:label.start,end:Math.max(label.start,Math.min(videoEndTime(video),label.end+safeTail)),tail:safeTail,frameDuration:label.frameDuration};}
function clipAuditTime(time,video){const window=auditPlaybackWindow(video);return Math.max(window.start,Math.min(window.end,Number(time)));}
function setFrameFromMediaTime(time){const next=labelFrameIndexAtMediaTime(time);if(next===null)return null;frameIdx=next;return next;}
function sourceFrameNumber(video){return Math.max(0,Math.round(videoTimeToFrame(video.currentTime||0)));}
function cancelVideoFrameSync(video,kind){if(kind==='main'){if(videoAnimationFrame!==null){cancelAnimationFrame(videoAnimationFrame);videoAnimationFrame=null;}if(videoFrameCallback!==null&&video.cancelVideoFrameCallback){video.cancelVideoFrameCallback(videoFrameCallback);videoFrameCallback=null;}}else{if(compareAnimationFrame!==null){cancelAnimationFrame(compareAnimationFrame);compareAnimationFrame=null;}if(compareFrameCallback!==null&&video.cancelVideoFrameCallback){video.cancelVideoFrameCallback(compareFrameCallback);compareFrameCallback=null;}}}
function seekVideoToFrame(){if(!videoAvailable()||!Number.isFinite(videoElement.duration)||!current?.frames?.length)return false;const time=clipAuditTime(frameToVideoTime(current.frames[frameIdx].frame),videoElement);mainPlaybackCapped=false;if(Math.abs(videoElement.currentTime-time)<=.002){mainVideoSeeking=false;mainOverlayFrameIdx=setFrameFromMediaTime(videoElement.currentTime);return false;}mainVideoSeeking=true;mainOverlayFrameIdx=null;videoElement.currentTime=time;return true;}
function seekCompareToFrame(){if(!compareDialog.open||!Number.isFinite(compareVideo.duration)||!current?.frames?.length)return false;const time=clipAuditTime(frameToVideoTime(current.frames[frameIdx].frame),compareVideo);comparePlaybackCapped=false;if(Math.abs(compareVideo.currentTime-time)<=.002){compareVideoSeeking=false;compareOverlayFrameIdx=setFrameFromMediaTime(compareVideo.currentTime);return false;}compareVideoSeeking=true;compareOverlayFrameIdx=null;compareVideo.currentTime=time;return true;}
function stopVideoPlayback(){cancelVideoFrameSync(videoElement,'main');videoElement.pause();}
function stopComparePlayback(){cancelVideoFrameSync(compareVideo,'compare');compareVideo.pause();}
function updateMainFrame(mediaTime){mainVideoSeeking=false;const window=auditPlaybackWindow(videoElement);if(mediaTime>=window.end-window.frameDuration*.25){mainOverlayFrameIdx=null;mainPlaybackCapped=true;videoElement.pause();draw();return;}const previous=mainOverlayFrameIdx;mainOverlayFrameIdx=setFrameFromMediaTime(mediaTime);if(mainOverlayFrameIdx!==previous)draw();}
function updateCompareFrame(mediaTime){compareVideoSeeking=false;const window=auditPlaybackWindow(compareVideo);if(mediaTime>=window.end-window.frameDuration*.25){compareOverlayFrameIdx=null;comparePlaybackCapped=true;compareVideo.pause();draw();return;}const previous=compareOverlayFrameIdx;compareOverlayFrameIdx=setFrameFromMediaTime(mediaTime);if(compareOverlayFrameIdx!==previous)draw();}
function syncFrameFromVideo(){if(!videoIsActive()||videoElement.paused){cancelVideoFrameSync(videoElement,'main');return;}if(videoElement.requestVideoFrameCallback){videoFrameCallback=videoElement.requestVideoFrameCallback((_,metadata)=>{videoFrameCallback=null;updateMainFrame(metadata.mediaTime);syncFrameFromVideo();});return;}videoAnimationFrame=requestAnimationFrame(()=>{videoAnimationFrame=null;updateMainFrame(videoElement.currentTime);syncFrameFromVideo();});}
function updateCompareControls(){if(!current?.frames?.length)return;const frame=current.frames[frameIdx],hasLabel=compareOverlayFrameIdx!==null,tail=String(auditPlaybackWindow(compareVideo).tail);document.getElementById('compare-slider').value=frameIdx;document.getElementById('compare-frame').textContent=hasLabel?`第 ${frame.frame} 帧 · ${frameIdx+1}/${current.frames.length}`:(comparePlaybackCapped?`审计回放结束 · 标签后保留 ${tail} 秒`:`源视频第 ${sourceFrameNumber(compareVideo)} 帧 · 无标签`);document.getElementById('compare-meta').textContent=hasLabel?`视频 ${current.video_id} · PID ${activePid} · 第 ${frame.frame} 帧`:`视频 ${current.video_id} · 当前视频帧没有检测标签`;document.getElementById('compare-play').textContent=compareVideo.paused?'播放':'暂停';document.getElementById('compare-playback-rate').value=String(playbackRate());}
function drawCompare(){if(!compareDialog.open||!current?.frames?.length)return;setCanvasSize(compareCanvas);compareCtx.fillStyle='#101820';compareCtx.fillRect(0,0,compareCanvas.width,compareCanvas.height);const overlayIndex=compareVideoSeeking?null:compareOverlayFrameIdx,showAnnotations=overlayIndex!==null;if(showAnnotations){const map=videoTransform(compareCanvas),frame=current.frames[overlayIndex];Object.entries(current.trajectories||{}).forEach(([pid,points])=>drawTrajectory(pid,points,map,compareCtx,frame.frame));Object.entries(frame.persons||{}).forEach(([pid,rec])=>drawPerson(pid,rec,map,compareCtx));}compareCtx.fillStyle='rgba(12,20,27,.82)';compareCtx.fillRect(12,12,220,26);compareCtx.fillStyle='#e4edf2';compareCtx.font=`${Math.max(11,compareCanvas.width/130)}px Avenir Next`;compareCtx.textAlign='left';compareCtx.textBaseline='middle';compareCtx.fillText(showAnnotations?'框、骨架与轨迹标签':'当前视频帧无可用标签',22,25);updateCompareControls();}
function syncFrameFromCompare(){if(!compareDialog.open||compareVideo.paused){cancelVideoFrameSync(compareVideo,'compare');return;}if(compareVideo.requestVideoFrameCallback){compareFrameCallback=compareVideo.requestVideoFrameCallback((_,metadata)=>{compareFrameCallback=null;updateCompareFrame(metadata.mediaTime);syncFrameFromCompare();});return;}compareAnimationFrame=requestAnimationFrame(()=>{compareAnimationFrame=null;updateCompareFrame(compareVideo.currentTime);syncFrameFromCompare();});}
function startMainVideoPlayback(){const window=auditPlaybackWindow(videoElement),restart=mainPlaybackCapped||videoElement.currentTime>=window.end-.01;const play=()=>{mainPlaybackCapped=false;videoElement.playbackRate=playbackRate();videoElement.play().then(()=>{document.getElementById('play').textContent='暂停';syncFrameFromVideo();}).catch(error=>setSaveMessage(`视频播放失败：${error.message}`,'error'));};if(restart){mainVideoSeeking=true;mainOverlayFrameIdx=null;videoElement.addEventListener('seeked',()=>{mainVideoSeeking=false;play();},{once:true});videoElement.currentTime=window.start;}else play();}
function startComparePlayback(){const window=auditPlaybackWindow(compareVideo),restart=comparePlaybackCapped||compareVideo.currentTime>=window.end-.01;const play=()=>{comparePlaybackCapped=false;compareVideo.playbackRate=playbackRate();compareVideo.play().then(()=>{updateCompareControls();syncFrameFromCompare();}).catch(error=>setSaveMessage(`对比视频播放失败：${error.message}`,'error'));};if(restart){compareVideoSeeking=true;compareOverlayFrameIdx=null;compareVideo.addEventListener('seeked',()=>{compareVideoSeeking=false;play();},{once:true});compareVideo.currentTime=window.start;}else play();}
function openCompare(){if(!videoAvailable())return;stopPlayback();compareVideoSeeking=true;compareOverlayFrameIdx=null;comparePlaybackCapped=false;compareVideo.src=current.video.url;compareVideo.playbackRate=playbackRate();document.getElementById('compare-slider').max=Math.max(0,current.frames.length-1);if(!compareDialog.open)compareDialog.showModal();const ready=()=>{seekCompareToFrame();drawCompare();};if(compareVideo.readyState>=1)ready();else compareVideo.addEventListener('loadedmetadata',ready,{once:true});}
function handleMainVideoEnded(){cancelVideoFrameSync(videoElement,'main');mainVideoSeeking=false;mainOverlayFrameIdx=null;mainPlaybackCapped=false;document.getElementById('play').textContent='播放';draw();}
function handleCompareVideoEnded(){cancelVideoFrameSync(compareVideo,'compare');compareVideoSeeking=false;compareOverlayFrameIdx=null;comparePlaybackCapped=false;updateCompareControls();draw();}
function closeCompare(){if(!compareDialog.open)return;stopComparePlayback();compareVideoSeeking=false;compareOverlayFrameIdx=null;compareDialog.close();draw();}
function toggleComparePlayback(){if(compareVideo.paused)startComparePlayback();else{stopComparePlayback();updateCompareControls();}}
function moveCompareFrame(direction){stopComparePlayback();frameIdx=Math.max(0,Math.min(current.frames.length-1,frameIdx+direction));seekCompareToFrame();draw();}
function configureVideo(){
 const info=current?.video||{};
 stopVideoPlayback();
 mainVideoSeeking=false;
 mainOverlayFrameIdx=null;
 mainPlaybackCapped=false;
 videoLayer.checked=false;
 videoLayer.disabled=!videoAvailable();
 compareOpen.disabled=!videoAvailable();
 compareOpen.title=videoAvailable()?'全屏对比预览':'当前视频片段未匹配原始视频';
 closeCompare();
 canvasWrap.classList.remove('video-mode');
 videoElement.removeAttribute('src');
 videoElement.load();
 const status=document.getElementById('video-status');
 if(!videoAvailable()){
   status.textContent='未匹配视频';
   status.title='未找到与当前视频片段 ID 同名的视频文件';
   return;
 }
 status.textContent=`已匹配 ${info.filename||'视频'} · ${info.fps?`${info.fps} FPS`:'默认 30 FPS'}`;
 status.title=`按文件名精确匹配：${info.filename||''}`;
 videoElement.src=info.url;
 videoElement.playbackRate=playbackRate();
 videoElement.load();
}
function toggleVideoLayer(){
 if(!videoAvailable())return;
 canvasWrap.classList.toggle('video-mode',videoLayer.checked);
 if(videoLayer.checked){seekVideoToFrame();draw();}
 else{stopVideoPlayback();mainVideoSeeking=false;draw();}
}
function onVideoLoadedMetadata(){
 if(!videoAvailable())return;
 current.video.width=videoElement.videoWidth||null;
 current.video.height=videoElement.videoHeight||null;
 document.getElementById('video-status').textContent=`已匹配 ${current.video.filename||'视频'} · ${videoElement.videoWidth}×${videoElement.videoHeight} · ${current.video.fps?`${current.video.fps} FPS`:'默认 30 FPS'}`;
 videoElement.playbackRate=playbackRate();
 if(videoIsActive()){seekVideoToFrame();draw();}
}
function togglePlayback(){
 if(videoIsActive()){
   if(!videoElement.paused){stopVideoPlayback();document.getElementById('play').textContent='播放';return;}
   startMainVideoPlayback();
   return;
 }
 if(timer){stopPlayback();return;}
 startLabelPlayback();
}
function startLabelPlayback(){if(!current?.frames?.length)return;document.getElementById('play').textContent='暂停';const interval=Math.max(16,1000/(videoFps()*playbackRate()));timer=setInterval(()=>{frameIdx=(frameIdx+1)%current.frames.length;draw();},interval);}
function skipPlayback(seconds){if(!current?.frames?.length)return;stopPlayback();const base=videoIsActive()?videoElement.currentTime:frameToVideoTime(current.frames[frameIdx].frame);const target=clipAuditTime(base+seconds,videoElement);mainPlaybackCapped=false;if(videoIsActive()){mainOverlayFrameIdx=null;videoElement.currentTime=target;}else{frameIdx=nearestFrameIndex(videoTimeToFrame(target));}draw();}
function skipComparePlayback(seconds){if(!compareDialog.open||!current?.frames?.length)return;stopComparePlayback();const target=clipAuditTime(compareVideo.currentTime+seconds,compareVideo);comparePlaybackCapped=false;compareOverlayFrameIdx=null;compareVideo.currentTime=target;draw();}
function onMainVideoSeeked(){mainVideoSeeking=false;if(videoIsActive()){mainOverlayFrameIdx=setFrameFromMediaTime(videoElement.currentTime);draw();}}
function onCompareVideoSeeked(){compareVideoSeeking=false;if(compareDialog.open){compareOverlayFrameIdx=setFrameFromMediaTime(compareVideo.currentTime);draw();}}
async function init(){reviewerInput.value=localStorage.getItem('chadReviewerIdV2')||'';[indexData,records]=await Promise.all([fetchJson('__INDEX_FILE__'),fetchJson('/api/records')]);bindEvents();applyFilters();if(indexData.length)await loadItem(filteredIndices[0]??0);updateProgress();}
function applyFilters(){const q=document.getElementById('filter').value.trim().toLowerCase(),mode=document.getElementById('status-filter').value;filteredIndices=[];indexData.forEach((item,i)=>{const done=Boolean(recordFor(item));const text=`${item.video_id} ${item.person_id}`.toLowerCase();if(q&&!text.includes(q))return;if(mode==='pending'&&done)return;if(mode==='done'&&!done)return;if(mode==='candidate'&&!item.auto_candidate_label)return;if(mode==='control'&&item.auto_candidate_label)return;filteredIndices.push(i);});renderList();}
function renderList(){const list=document.getElementById('list');list.innerHTML='';let previousVideo=null;if(!filteredIndices.length){list.innerHTML='<div class="empty">没有符合当前筛选条件的轨迹</div>';return;}filteredIndices.forEach(i=>{const item=indexData[i],saved=recordFor(item);if(item.video_id!==previousVideo){const head=document.createElement('div');head.className='video-group';head.textContent=`视频 ${item.video_id}`;list.appendChild(head);previousVideo=item.video_id;}const button=document.createElement('button');button.className='queue-item'+(i===currentIdx?' active':'')+(saved?' done':'');button.innerHTML=`<div class="queue-title"><span>PID ${escapeHtml(item.person_id)}</span><span class="decision-tag">${saved?decisionLabels[saved.decision]:'待审计'}</span></div><div class="queue-meta">帧 ${item.first_frame}–${item.last_frame} · 观测 ${item.num_observed_frames} 帧<br/>异常区间重叠 ${Number(item.overlap_ratio*100).toFixed(1)}%</div>`;button.onclick=()=>loadItem(i);list.appendChild(button);});}
async function loadItem(index){stopPlayback();currentIdx=Math.max(0,Math.min(indexData.length-1,index));const item=indexData[currentIdx];current=await fetchJson(item.json_file);activePid=String(current.target_pid);const anomalyIndex=current.frames.findIndex(f=>f.anomaly&&f.persons[activePid]);const presenceIndex=current.frames.findIndex(f=>f.persons[activePid]);frameIdx=anomalyIndex>=0?anomalyIndex:Math.max(0,presenceIndex);const slider=document.getElementById('slider');slider.max=Math.max(0,current.frames.length-1);slider.value=frameIdx;document.getElementById('range-start').textContent=current.frames[0]?.frame??'-';document.getElementById('range-end').textContent=current.frames.at(-1)?.frame??'-';configureVideo();restoreForm();renderList();renderDetails();draw();}
function pidSort(a,b){const an=Number(a),bn=Number(b);return Number.isFinite(an)&&Number.isFinite(bn)?an-bn:String(a).localeCompare(String(b));}
function activeStats(){const observed=current.frames.filter(frame=>frame.persons[activePid]),trajectory=current.trajectories?.[activePid]||[],confidences=[];observed.forEach(frame=>(frame.persons[activePid]?.kpts||[]).forEach(point=>{if(point[2]!=null)confidences.push(Number(point[2]));}));const anomalyObserved=observed.filter(frame=>frame.anomaly).length;return {first:trajectory[0]?.[0]??'-',last:trajectory.at(-1)?.[0]??'-',observed:observed.length,overlap:observed.length?anomalyObserved/observed.length:0,coverage:current.frames.length?observed.length/current.frames.length:0,confidence:confidences.length?confidences.reduce((a,b)=>a+b,0)/confidences.length:null};}
function selectPerson(pid){activePid=String(pid);const anomalyIndex=current.frames.findIndex(frame=>frame.anomaly&&frame.persons[activePid]);const presenceIndex=current.frames.findIndex(frame=>frame.persons[activePid]);if(anomalyIndex>=0||presenceIndex>=0){frameIdx=anomalyIndex>=0?anomalyIndex:presenceIndex;}restoreForm();renderDetails();draw();}
function renderDetails(){if(!current)return;const stats=activeStats(),frame=current.frames[frameIdx],noVideoLabel=videoIsActive()&&mainOverlayFrameIdx===null,visiblePids=noVideoLabel?[]:Object.keys(frame?.persons||{}).sort(pidSort);const values=[['视频片段',current.video_id],['当前审计人员',`PID ${activePid}`],['窗口内帧段',`${stats.first}–${stats.last}`],['窗口内观测',`${stats.observed} 帧`],['异常重叠',`${(stats.overlap*100).toFixed(1)}%`],['窗口覆盖率',`${(stats.coverage*100).toFixed(1)}%`],['关键点均值',stats.confidence==null?'不可用':stats.confidence.toFixed(3)],['当前可见 PID',noVideoLabel?'当前视频帧无标签':(visiblePids.length?visiblePids.join(', '):'无')]];document.getElementById('metrics').innerHTML=values.map(([k,v])=>`<div class="metric"><small>${k}</small><strong>${escapeHtml(v)}</strong></div>`).join('');const allPids=Object.keys(current.trajectories||{}).sort(pidSort),container=document.getElementById('same-video');container.innerHTML='';allPids.forEach(pid=>{const saved=recordForPerson(current.video_id,pid),button=document.createElement('button');button.className='pid-button'+(pid===activePid?' active':'');button.textContent=`PID ${pid}${saved?' · '+decisionLabels[saved.decision]:''}`;button.title=saved?`已保存：${decisionLabels[saved.decision]}`:'待审计';button.onclick=()=>selectPerson(pid);container.appendChild(button);});}
function restoreForm(){const saved=recordForPerson(current.video_id,activePid);document.querySelectorAll('input[name="decision"]').forEach(input=>{input.checked=Boolean(saved&&saved.decision===input.value);});document.getElementById('ambiguity').value=saved?.ambiguity_reason||'';document.getElementById('attribute').value=saved?.attribute_hint||'';document.getElementById('notes').value=saved?.notes||'';styleDecisions();setSaveMessage(saved?'已载入该 PID 的已保存结论。':'',saved?'ok':'');}
function styleDecisions(){document.querySelectorAll('.decision').forEach(label=>label.classList.toggle('selected',label.querySelector('input').checked));const value=document.querySelector('input[name="decision"]:checked')?.value;document.getElementById('ambiguity').disabled=value!=='ambiguous';}
function currentColor(){const saved=recordForPerson(current.video_id,activePid);return saved?.decision==='abnormal_subject'?COLORS.subject:COLORS.candidate;}
function transform(){const b=current.bounds,pad=58;let minX=Number(b.min_x),maxX=Number(b.max_x),minY=Number(b.min_y),maxY=Number(b.max_y);const mx=Math.max(30,(maxX-minX)*.08),my=Math.max(30,(maxY-minY)*.08);minX=Math.max(0,minX-mx);maxX+=mx;minY=Math.max(0,minY-my);maxY+=my;const sx=(scene.width-2*pad)/Math.max(1,maxX-minX),sy=(scene.height-2*pad)/Math.max(1,maxY-minY),scale=Math.min(sx,sy);const ox=(scene.width-(maxX-minX)*scale)/2,oy=(scene.height-(maxY-minY)*scale)/2;return {minX,maxX,minY,maxY,scale,ox,oy,point:(x,y)=>[ox+(x-minX)*scale,oy+(y-minY)*scale]};}
function videoTransform(canvas=scene){const width=Number(current?.video?.width)||videoElement.videoWidth||compareVideo.videoWidth||Number(current.bounds.max_x)||1920,height=Number(current?.video?.height)||videoElement.videoHeight||compareVideo.videoHeight||Number(current.bounds.max_y)||1080;const scale=Math.min(canvas.width/Math.max(1,width),canvas.height/Math.max(1,height)),ox=(canvas.width-width*scale)/2,oy=(canvas.height-height*scale)/2;return {minX:0,maxX:width,minY:0,maxY:height,scale,ox,oy,point:(x,y)=>[ox+Number(x)*scale,oy+Number(y)*scale],isVideo:true};}
function drawAxes(map,ctx=sceneCtx,canvas=scene){ctx.strokeStyle=COLORS.grid;ctx.fillStyle=COLORS.text;ctx.lineWidth=1;ctx.font=`${Math.max(10,canvas.width/120)}px Avenir Next`;ctx.textAlign='center';ctx.textBaseline='top';for(let i=0;i<=5;i++){const x=map.minX+(map.maxX-map.minX)*i/5,p=map.point(x,map.minY);ctx.beginPath();ctx.moveTo(p[0],map.oy);ctx.lineTo(p[0],canvas.height-map.oy);ctx.stroke();ctx.fillText(Math.round(x),p[0],canvas.height-map.oy+7);}ctx.textAlign='right';ctx.textBaseline='middle';for(let i=0;i<=5;i++){const y=map.minY+(map.maxY-map.minY)*i/5,p=map.point(map.minX,y);ctx.beginPath();ctx.moveTo(map.ox,p[1]);ctx.lineTo(canvas.width-map.ox,p[1]);ctx.stroke();ctx.fillText(Math.round(y),map.ox-8,p[1]);}ctx.save();ctx.textAlign='center';ctx.fillText('x（像素）',canvas.width/2,canvas.height-18);ctx.translate(15,canvas.height/2);ctx.rotate(-Math.PI/2);ctx.fillText('y（像素）',0,0);ctx.restore();}
function drawTrajectory(pid,points,map,ctx=sceneCtx,frameNumber=null){const currentFrame=frameNumber??current?.frames[frameIdx]?.frame,visible=(points||[]).filter(row=>row[0]<=currentFrame);if(!visible.length)return;const target=pid===activePid,color=target?currentColor():COLORS.other;ctx.strokeStyle=color;ctx.globalAlpha=1;ctx.lineWidth=4;if(visible.length>1){ctx.beginPath();visible.forEach((row,i)=>{const p=map.point(row[1],row[2]);i?ctx.lineTo(...p):ctx.moveTo(...p);});ctx.stroke();}const last=map.point(visible.at(-1)[1],visible.at(-1)[2]);ctx.fillStyle=color;ctx.beginPath();ctx.arc(last[0],last[1],4.5,0,Math.PI*2);ctx.fill();}
function drawPerson(pid,rec,map,ctx=sceneCtx){const target=pid===activePid,color=target?currentColor():COLORS.other,bbox=rec.bbox||[];ctx.strokeStyle=color;ctx.lineWidth=target?3:1.4;if(bbox.length>=4&&bbox[0]!=null&&bbox[1]!=null){const p1=map.point(bbox[0],bbox[1]),p2=map.point(bbox[0]+bbox[2],bbox[1]+bbox[3]);ctx.strokeRect(p1[0],p1[1],p2[0]-p1[0],p2[1]-p1[1]);ctx.fillStyle=color;ctx.font=`700 ${Math.max(11,(ctx.canvas?.width||scene.width)/105)}px Avenir Next`;ctx.textAlign='left';ctx.textBaseline='bottom';ctx.fillText(`PID ${pid}`,p1[0],p1[1]-5);}const pts=rec.kpts||[];for(const [a,b] of current.edges){const A=pts[a],B=pts[b];if(!A||!B||A[0]==null||A[1]==null||B[0]==null||B[1]==null||A[2]<.05||B[2]<.05)continue;const q1=map.point(A[0],A[1]),q2=map.point(B[0],B[1]);ctx.beginPath();ctx.moveTo(...q1);ctx.lineTo(...q2);ctx.stroke();}ctx.fillStyle=color;for(const point of pts){if(point[0]==null||point[1]==null||point[2]<.05)continue;const p=map.point(point[0],point[1]);ctx.beginPath();ctx.arc(p[0],p[1],target?4:2.5,0,Math.PI*2);ctx.fill();}}
function drawTimeline(){const ratio=setCanvasSize(timeline),ctx=timelineCtx,w=timeline.width,h=timeline.height,pad=52,plotW=w-2*pad;ctx.fillStyle='#fff';ctx.fillRect(0,0,w,h);if(!current?.frames.length)return;const n=current.frames.length,x=i=>pad+i*plotW/Math.max(1,n-1),barH=14;ctx.font=`${11*ratio}px Avenir Next`;ctx.fillStyle='#657383';ctx.textAlign='right';ctx.fillText('帧级异常',pad-9,28*ratio);ctx.fillText('所选 PID 存在',pad-9,53*ratio);ctx.fillStyle='#e8edf0';ctx.fillRect(pad,17*ratio,plotW,barH*ratio);ctx.fillRect(pad,42*ratio,plotW,barH*ratio);current.frames.forEach((frame,i)=>{const width=Math.max(1.5*ratio,plotW/n+1);if(frame.anomaly){ctx.fillStyle=COLORS.anomaly;ctx.fillRect(x(i),17*ratio,width,barH*ratio);}if(frame.persons[activePid]){ctx.fillStyle=COLORS.candidate;ctx.fillRect(x(i),42*ratio,width,barH*ratio);}});ctx.strokeStyle='#8c9aa5';ctx.fillStyle='#657383';ctx.textAlign='center';ctx.textBaseline='top';for(let i=0;i<=5;i++){const index=Math.round((n-1)*i/5),px=x(index);ctx.beginPath();ctx.moveTo(px,65*ratio);ctx.lineTo(px,70*ratio);ctx.stroke();ctx.fillText(current.frames[index].frame,px,73*ratio);}ctx.strokeStyle='#d83b32';ctx.lineWidth=2*ratio;ctx.beginPath();ctx.moveTo(x(frameIdx),10*ratio);ctx.lineTo(x(frameIdx),64*ratio);ctx.stroke();}
function draw(){if(!current?.frames.length)return;setCanvasSize(scene);const ctx=sceneCtx,withVideo=videoIsActive()&&(videoElement.videoWidth||current.video?.width),showAnnotations=!withVideo||(!mainVideoSeeking&&mainOverlayFrameIdx!==null),tail=String(auditPlaybackWindow(videoElement).tail);ctx.clearRect(0,0,scene.width,scene.height);if(!withVideo){ctx.fillStyle='#101820';ctx.fillRect(0,0,scene.width,scene.height);}const map=withVideo?videoTransform():transform();if(!withVideo)drawAxes(map);if(showAnnotations){const overlayIndex=withVideo?mainOverlayFrameIdx:frameIdx;Object.entries(current.trajectories||{}).forEach(([pid,points])=>drawTrajectory(pid,points,map,ctx,current.frames[overlayIndex]?.frame));const activeFrame=current.frames[overlayIndex];Object.entries(activeFrame?.persons||{}).forEach(([pid,rec])=>drawPerson(pid,rec,map));}const frame=current.frames[frameIdx];drawTimeline();document.getElementById('slider').value=frameIdx;document.getElementById('status').textContent=withVideo&&mainOverlayFrameIdx===null?(mainPlaybackCapped?`视频 ${current.video_id} · 审计回放结束（标签后保留 ${tail} 秒）`:`视频 ${current.video_id} · 当前视频帧无可用标签`):`视频 ${current.video_id} · 当前 PID ${activePid} · 第 ${frame.frame} 帧 · ${frameIdx+1}/${current.frames.length}`;const badge=document.getElementById('frame-badge');badge.textContent=withVideo&&mainOverlayFrameIdx===null?(mainPlaybackCapped?'审计回放结束':'当前视频帧无标签'):(frame.anomaly?'帧级标签：异常':'帧级标签：正常');badge.classList.toggle('anomaly',Boolean(showAnnotations&&frame.anomaly));renderDetails();if(compareDialog.open)drawCompare();}
function stopPlayback(){if(timer){clearInterval(timer);timer=null;}stopVideoPlayback();document.getElementById('play').textContent='播放';}
function moveItem(direction){const pos=filteredIndices.indexOf(currentIdx),next=pos<0?0:Math.max(0,Math.min(filteredIndices.length-1,pos+direction));if(filteredIndices.length)loadItem(filteredIndices[next]);}
function moveFrame(direction){stopPlayback();frameIdx=Math.max(0,Math.min(current.frames.length-1,frameIdx+direction));seekVideoToFrame();draw();}
function setSaveMessage(text,kind=''){const element=document.getElementById('save-message');element.textContent=text;element.className='save-message '+kind;}
async function saveCurrent(){const decision=document.querySelector('input[name="decision"]:checked')?.value;if(!reviewer()){setSaveMessage('请先填写审计者编号。','error');reviewerInput.focus();return;}if(!decision){setSaveMessage('请选择一个审计结论。','error');return;}const payload={item_id:indexData[currentIdx].item_id,video_id:current.video_id,person_id:activePid,decision,ambiguity_reason:document.getElementById('ambiguity').value,attribute_hint:document.getElementById('attribute').value,reviewer_id:reviewer(),notes:document.getElementById('notes').value};if(decision==='ambiguous'&&!payload.ambiguity_reason){setSaveMessage('无法判断时必须选择原因。','error');return;}const backupKey=`chadAuditBackupV2:${payload.video_id}:${payload.person_id}:${reviewerKey(payload.reviewer_id)}`;localStorage.setItem('chadReviewerIdV2',reviewer());localStorage.setItem(backupKey,JSON.stringify(payload));try{const saved=await fetchJson('/api/records',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});records=records.filter(r=>!(r.video_id===saved.video_id&&r.person_id===saved.person_id&&reviewerKey(r.reviewer_id)===reviewerKey(saved.reviewer_id)));records.push(saved);localStorage.removeItem(backupKey);setSaveMessage(`PID ${activePid} 的结论已保存。`,'ok');applyFilters();updateProgress();draw();}catch(error){setSaveMessage(`服务器保存失败，已保留浏览器备份：${error.message}`,'error');}}
function nextPending(){const start=filteredIndices.indexOf(currentIdx);for(let offset=1;offset<=filteredIndices.length;offset++){const i=filteredIndices[(Math.max(0,start)+offset)%filteredIndices.length];if(!recordFor(indexData[i])){loadItem(i);return;}}setSaveMessage('当前筛选范围内没有待审计轨迹。','ok');}
function updateProgress(){const completed=indexData.filter(item=>recordFor(item)).length,personDecisions=records.filter(row=>reviewerKey(row.reviewer_id)===reviewerKey(reviewer())).length;document.getElementById('progress').textContent=`${completed}/${indexData.length} 主队列 · ${personDecisions} 人员判断`;}
function refreshReviewer(){localStorage.setItem('chadReviewerIdV2',reviewer());applyFilters();restoreForm();updateProgress();draw();}
function bindEvents(){
 document.getElementById('filter').oninput=applyFilters;
 document.getElementById('status-filter').onchange=applyFilters;
 reviewerInput.oninput=refreshReviewer;reviewerInput.onchange=refreshReviewer;
 document.getElementById('slider').oninput=e=>{stopPlayback();frameIdx=Number(e.target.value);seekVideoToFrame();draw();};
 document.getElementById('prev-item').onclick=()=>moveItem(-1);
 document.getElementById('next-item').onclick=()=>moveItem(1);
 document.getElementById('prev-frame').onclick=()=>moveFrame(-1);
 document.getElementById('next-frame').onclick=()=>moveFrame(1);
 document.getElementById('play').onclick=togglePlayback;
 document.getElementById('skip-back').onclick=()=>skipPlayback(-5);
 document.getElementById('skip-forward').onclick=()=>skipPlayback(5);
 document.getElementById('playback-rate').onchange=e=>setPlaybackRate(e.target.value);
 videoLayer.onchange=toggleVideoLayer;
 videoElement.onloadedmetadata=onVideoLoadedMetadata;
 videoElement.onseeked=onMainVideoSeeked;
 videoElement.onpause=()=>{if(videoIsActive())document.getElementById('play').textContent='播放';};
 videoElement.onended=handleMainVideoEnded;
 compareOpen.onclick=openCompare;
 document.getElementById('compare-close').onclick=closeCompare;
 document.getElementById('compare-prev').onclick=()=>moveCompareFrame(-1);
 document.getElementById('compare-next').onclick=()=>moveCompareFrame(1);
 document.getElementById('compare-play').onclick=toggleComparePlayback;
 document.getElementById('compare-skip-back').onclick=()=>skipComparePlayback(-5);
 document.getElementById('compare-skip-forward').onclick=()=>skipComparePlayback(5);
 document.getElementById('compare-playback-rate').onchange=e=>setPlaybackRate(e.target.value);
 document.getElementById('compare-slider').oninput=e=>{stopComparePlayback();frameIdx=Number(e.target.value);seekCompareToFrame();draw();};
 compareVideo.onseeked=onCompareVideoSeeked;
 compareVideo.onpause=updateCompareControls;compareVideo.onended=handleCompareVideoEnded;
 compareDialog.oncancel=event=>{event.preventDefault();closeCompare();};
 document.getElementById('save').onclick=saveCurrent;document.getElementById('next-pending').onclick=nextPending;
 document.querySelectorAll('input[name="decision"]').forEach(input=>input.onchange=styleDecisions);
 window.addEventListener('resize',()=>{draw();drawCompare();});
 window.addEventListener('keydown',event=>{if(['INPUT','TEXTAREA','SELECT'].includes(event.target.tagName))return;if(compareDialog.open){if(event.key==='ArrowRight')moveCompareFrame(1);if(event.key==='ArrowLeft')moveCompareFrame(-1);if(event.key===' ')toggleComparePlayback();return;}if(event.key==='ArrowRight')moveFrame(1);if(event.key==='ArrowLeft')moveFrame(-1);if(event.key===' ')togglePlayback();});
}
init().catch(error=>{document.getElementById('status').textContent=`载入失败：${error.message}`;});
</script>
</body></html>'''
    page = html.replace("__INDEX_FILE__", index_file)
    page = page.replace("__POST_LABEL_TAIL_SECONDS__", str(max(0.0, post_label_tail_seconds)))
    path.write_text(page, encoding='utf-8')


def make_audit_handler(
    out_dir: Path,
    records_path: Path,
    csv_path: Path,
    write_lock: threading.Lock,
    video_index: dict[str, Path] | None = None,
):
    """Create a static-file handler with a small same-origin audit API."""

    class AuditHandler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(out_dir), **kwargs)

        def handle(self) -> None:
            """Treat browser-cancelled local requests as a normal disconnect.

            Video elements frequently abandon speculative Range requests while
            seeking or replacing a source.  A disconnect can occur even while
            Python is flushing response headers for a 206 or 416 response, so
            protecting only the video-body write is not sufficient.
            """
            try:
                super().handle()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                self.close_connection = True
                return

        def send_json(self, payload: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def send_video(self, video_path: Path) -> None:
            """Serve a matched local video with HTTP range support for seeking."""
            try:
                file_size = video_path.stat().st_size
            except OSError:
                self.send_error(HTTPStatus.NOT_FOUND, "video file is unavailable")
                return

            start, end = 0, file_size - 1
            range_header = self.headers.get("Range", "")
            try:
                if range_header.startswith("bytes="):
                    requested = range_header.removeprefix("bytes=").split(",", 1)[0].strip()
                    start_text, _, end_text = requested.partition("-")
                    if start_text:
                        start = int(start_text)
                        end = int(end_text) if end_text else end
                    elif end_text:
                        length = int(end_text)
                        start = max(0, file_size - length)
                    if start < 0 or start >= file_size or end < start:
                        raise ValueError("invalid byte range")
                    end = min(end, file_size - 1)
                    status = HTTPStatus.PARTIAL_CONTENT
                else:
                    status = HTTPStatus.OK
            except ValueError:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{file_size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return

            length = end - start + 1
            content_type = mimetypes.guess_type(video_path.name)[0] or "application/octet-stream"
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(length))
            if status == HTTPStatus.PARTIAL_CONTENT:
                self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                with video_path.open("rb") as handle:
                    handle.seek(start)
                    remaining = length
                    while remaining:
                        chunk = handle.read(min(1024 * 1024, remaining))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        remaining -= len(chunk)
            except (BrokenPipeError, ConnectionResetError):
                # Browsers may cancel speculative range requests during seeking.
                return

        def do_GET(self):
            parsed = urlparse(self.path)
            route = parsed.path
            if route == "/api/video":
                video_id = parse_qs(parsed.query).get("video_id", [""])[0]
                video_path = (video_index or {}).get(video_id)
                if video_path is None:
                    self.send_json({"error": "video not found"}, HTTPStatus.NOT_FOUND)
                    return
                self.send_video(video_path)
                return
            if route == "/api/records":
                self.send_json(load_audit_records(records_path))
                return
            if route == "/api/health":
                self.send_json({"status": "ok", "records": len(load_audit_records(records_path))})
                return
            if route == "/api/export.csv":
                with write_lock:
                    write_audit_csv(csv_path, load_audit_records(records_path))
                    body = csv_path.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/csv; charset=utf-8")
                self.send_header(
                    "Content-Disposition",
                    f'attachment; filename="chad_audit_records_{VERSION}.csv"',
                )
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
                return
            super().do_GET()

        def end_headers(self):
            if urlparse(self.path).path in {f"/{ENTRY_FILE}", f"/{INDEX_FILE}"}:
                self.send_header("Cache-Control", "no-store, max-age=0")
            super().end_headers()

        def do_POST(self):
            if urlparse(self.path).path != "/api/records":
                self.send_json({"error": "unknown API route"}, HTTPStatus.NOT_FOUND)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 1_000_000:
                    raise ValueError("request body must contain one audit record")
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                with write_lock:
                    saved = persist_audit_record(records_path, csv_path, payload)
            except (ValueError, json.JSONDecodeError, UnicodeDecodeError) as exc:
                self.send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return
            self.send_json(saved)

        def log_message(self, format_string: str, *args) -> None:
            if urlparse(self.path).path.startswith("/api/"):
                super().log_message(format_string, *args)

    return AuditHandler


def serve_audit(
    out_dir: Path,
    host: str,
    port: int,
    open_browser: bool,
    video_index: dict[str, Path] | None = None,
) -> None:
    records_path = out_dir / AUDIT_RECORDS_FILE
    csv_path = out_dir / AUDIT_RECORDS_CSV_FILE
    if not csv_path.exists():
        write_audit_csv(csv_path, load_audit_records(records_path))
    handler = make_audit_handler(out_dir, records_path, csv_path, threading.Lock(), video_index)
    server = None
    selected_port = port
    for candidate_port in range(port, port + 20):
        try:
            server = ThreadingHTTPServer((host, candidate_port), handler)
            selected_port = candidate_port
            break
        except OSError:
            continue
    if server is None:
        raise OSError(f"no available port in range {port}-{port + 19}")
    url = f"http://{host}:{selected_port}/{ENTRY_FILE}"
    print(f"\nCHAD audit server: {url}")
    print("Audit records: " + str(csv_path))
    print("Press Ctrl+C to stop.\n")
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nAudit server stopped.")
    finally:
        server.server_close()


def main():
    parser = argparse.ArgumentParser(
        description="Build and serve the CHAD metadata audit viewer v2.0."
    )
    parser.add_argument(
        '--data-dir',
        default=str(DEFAULT_CHAD_DIR),
        help='Directory containing annotations/, anomaly_labels/, and splits/.',
    )
    parser.add_argument(
        '--out-dir',
        default=str(DEFAULT_RUNTIME_DIR),
        help='Directory for v2.0 runtime assets and audit records.',
    )
    parser.add_argument(
        '--video-dir',
        default=None,
        help='Optional directory of videos. A video is matched only when its filename stem equals video_id.',
    )
    parser.add_argument(
        '--video-fps',
        type=float,
        default=None,
        help='Optional FPS used to align metadata frame numbers with video time; browser fallback is 30 FPS.',
    )
    parser.add_argument(
        '--video-frame-origin',
        type=int,
        default=0,
        help='Frame number corresponding to video time 0. Default: 0.',
    )
    parser.add_argument(
        '--post-label-tail-seconds',
        type=float,
        default=1.0,
        help='Maximum original-video context retained after the final label frame. Default: 1.0 second.',
    )
    parser.add_argument('--splits', nargs='+', default=['test_split_1', 'test_split_2'])
    parser.add_argument('--include-negatives', type=int, default=30)
    parser.add_argument('--max-items', type=int, default=500)
    parser.add_argument('--pad', type=int, default=60)
    parser.add_argument('--max-frames-per-item', type=int, default=360)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--no-serve', action='store_true', help='Generate files without starting the browser server.')
    parser.add_argument('--no-browser', action='store_true', help='Start the server without opening the default browser.')
    args = parser.parse_args()
    if args.post_label_tail_seconds < 0:
        parser.error('--post-label-tail-seconds must be non-negative')

    chad_dir = Path(args.data_dir)
    ann_dir = chad_dir / 'annotations'
    label_dir = chad_dir / 'anomaly_labels'
    out_dir = Path(args.out_dir)
    item_dir = out_dir / ITEMS_DIR_NAME
    item_dir.mkdir(parents=True, exist_ok=True)
    video_dir = Path(args.video_dir) if args.video_dir else None

    selected_videos = read_split_names(chad_dir / 'splits', args.splits)
    video_index = {
        video_id: matched
        for video_id in selected_videos
        if (matched := match_video_file(video_dir, video_id)) is not None
    }
    index_rows = []
    negative_pool = []
    for video_id in sorted(selected_videos):
        ann_path = ann_dir / (video_id + '.pkl')
        if not ann_path.exists():
            continue
        frames, labels = load_chad_video(ann_path, label_dir / (video_id + '.npy'))
        for tr in build_tracks(frames, labels):
            if tr['auto_candidate_label']:
                row = {
                    'video_id': video_id,
                    **tr,
                    '_frames': frames,
                    '_labels': labels,
                    '_split_membership': selected_videos[video_id],
                }
                index_rows.append(row)
            else:
                negative_pool.append((video_id, tr, frames, labels, selected_videos[video_id]))

    control_rows = []
    if args.include_negatives > 0 and negative_pool:
        rng = random.Random(args.seed)
        for video_id, tr, frames, labels, memberships in rng.sample(
            negative_pool, min(args.include_negatives, len(negative_pool))
        ):
            control_rows.append({
                'video_id': video_id,
                **tr,
                '_frames': frames,
                '_labels': labels,
                '_split_membership': memberships,
            })

    index_rows = select_audit_rows(index_rows, control_rows, args.max_items)
    index_json = []
    audit_csv_rows = []
    for i, row in enumerate(index_rows, start=1):
        video_id = row['video_id']
        pid = str(row['person_id'])
        payload = make_item_payload(
            video_id,
            pid,
            row['_frames'],
            row['_labels'],
            args.pad,
            args.max_frames_per_item,
            video_path=video_index.get(video_id),
            video_fps=args.video_fps,
            video_frame_origin=args.video_frame_origin,
        )
        item_name = f'item_{i:04d}_{video_id}_pid{pid}_{VERSION}.json'
        (item_dir / item_name).write_text(json.dumps(payload, ensure_ascii=False), encoding='utf-8')
        public_row = {
            'item_id': i,
            'video_id': video_id,
            'person_id': pid,
            'split_membership': ';'.join(row['_split_membership']),
            'first_frame': row['first_frame'],
            'last_frame': row['last_frame'],
            'num_observed_frames': row['num_observed_frames'],
            'track_span_frames': row['track_span_frames'],
            'overlap_frames': row['num_anomaly_labeled_observed_frames'],
            'overlap_ratio': round(float(row['anomaly_overlap_ratio_observed']), 6),
            'auto_candidate_label': row['auto_candidate_label'],
            'json_file': f'{ITEMS_DIR_NAME}/' + item_name,
        }
        index_json.append(public_row)
        audit_csv_rows.append({**public_row, 'human_label_actual_abnormal_subject': '', 'human_label_bystander': '', 'human_label_ambiguous': '', 'dominant_attribute_hint': '', 'reviewer_id': '', 'review_notes': ''})

    (out_dir / INDEX_FILE).write_text(json.dumps(index_json, ensure_ascii=False, indent=2), encoding='utf-8')
    with (out_dir / AUDIT_SHEET_FILE).open('w', newline='', encoding='utf-8') as f:
        fieldnames = list(audit_csv_rows[0].keys()) if audit_csv_rows else ['item_id']
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader(); writer.writerows(audit_csv_rows)
    write_html(out_dir / ENTRY_FILE, INDEX_FILE, args.post_label_tail_seconds)
    imported_records = import_legacy_audit_records(
        out_dir / AUDIT_RECORDS_FILE,
        out_dir / AUDIT_RECORDS_CSV_FILE,
    )
    summary = {
        'out_dir': str(out_dir),
        'data_dir': str(chad_dir),
        'splits': args.splits,
        'items': len(index_json),
        'candidate_positive_items': sum(1 for r in index_json if r['auto_candidate_label']),
        'negative_review_items': sum(1 for r in index_json if not r['auto_candidate_label']),
        'matched_videos': len(video_index),
        'video_dir': str(video_dir) if video_dir else None,
        'records_file': str(out_dir / AUDIT_RECORDS_CSV_FILE),
        'legacy_records_imported': imported_records,
        'requested_port': args.port,
        'note': 'The exact URL is printed after the server binds an available port.',
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if not args.no_serve:
        serve_audit(out_dir, args.host, args.port, not args.no_browser, video_index)


if __name__ == '__main__':
    main()
