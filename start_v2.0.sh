#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ARCHIVE="$PROJECT_DIR/data/CHAD_Meta.zip"
DATA_DIR="$PROJECT_DIR/data/raw/chad_meta"

if [[ ! -f "$ARCHIVE" ]]; then
  printf 'Missing metadata archive: %s\n' "$ARCHIVE" >&2
  exit 1
fi

if [[ ! -d "$DATA_DIR/annotations" || ! -d "$DATA_DIR/anomaly_labels" || ! -d "$DATA_DIR/splits" ]]; then
  mkdir -p "$DATA_DIR"
  unzip -q "$ARCHIVE" -d "$DATA_DIR"
fi

exec python "$PROJECT_DIR/chad_meta_audit_viewer_v2.0.py" --data-dir "$DATA_DIR" "$@"
