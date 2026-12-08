#!/bin/sh
set -eu
if [ "$#" -ne 3 ]; then
  echo "Usage: $0 <register_a.csv> <register_b.csv> <matches.csv>" >&2
  exit 2
fi
SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
PYTHON_BIN="$(command -v python3 || command -v python || true)"
if [ -z "$PYTHON_BIN" ]; then
  echo "Error: python3/python not found in PATH" >&2
  exit 127
fi
PYTHONPATH="$SCRIPT_DIR" exec "$PYTHON_BIN" -B -m src.matcher "$1" "$2" "$3"
