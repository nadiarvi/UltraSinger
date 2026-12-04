#!/bin/bash
# Generate UltraStar files for one or more songs.
# Usage:
#   ./generate.sh "input/Artist - Title.mp3" https://www.youtube.com/watch?v=...
#   ./generate.sh                # processes every line of songs.txt (files or URLs; # = comment)
# Extra UltraSinger options can be passed via ULTRASINGER_ARGS, e.g.
#   ULTRASINGER_ARGS="--whisper small --language en" ./generate.sh song.mp3
set -u
ROOT="$(cd "$(dirname "$0")" && pwd)"
PY="$ROOT/.venv/bin/python"
OUT="$ROOT/output"

if [ $# -gt 0 ]; then
  songs=("$@")
else
  [ -f "$ROOT/songs.txt" ] || { echo "No arguments and no songs.txt found."; exit 1; }
  songs=()
  while IFS= read -r line || [ -n "$line" ]; do
    [[ -z "${line// }" || "$line" == \#* ]] && continue
    songs+=("$line")
  done < "$ROOT/songs.txt"
fi

for s in "${songs[@]}"; do
  # Resolve relative file paths against the repo root (UltraSinger runs from src/)
  if [[ "$s" != http* && "$s" != /* ]]; then s="$ROOT/$s"; fi
  echo "=== $s"
  (cd "$ROOT/src" && "$PY" UltraSinger.py -i "$s" -o "$OUT" ${ULTRASINGER_ARGS:-}) || echo "!!! Failed: $s"
done
