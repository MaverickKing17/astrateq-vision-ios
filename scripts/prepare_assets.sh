#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RESOURCE_DIR="$ROOT_DIR/Resources"
MODEL_PATH="$RESOURCE_DIR/face_landmarker.task"
TEMP_PATH="$MODEL_PATH.download"
MODEL_URL="https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
EXPECTED_SHA256="64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"

mkdir -p "$RESOURCE_DIR"

if [[ -f "$MODEL_PATH" ]] && echo "$EXPECTED_SHA256  $MODEL_PATH" | shasum -a 256 --check --status; then
  echo "Face Landmarker model already present and checksum verified."
  exit 0
fi

echo "Downloading the official MediaPipe Face Landmarker model..."
curl --fail --location --retry 3 --connect-timeout 20 "$MODEL_URL" --output "$TEMP_PATH"
echo "$EXPECTED_SHA256  $TEMP_PATH" | shasum -a 256 --check
mv "$TEMP_PATH" "$MODEL_PATH"
echo "Model downloaded and verified: $MODEL_PATH"
