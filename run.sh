#!/bin/bash
set -e

BASE_DIR=$(cd "$(dirname "$0")" && pwd)
cd "$BASE_DIR"

source ./env.sh

LOG_DIR=${ASCEND_AI_LOG_DIR:-"$BASE_DIR/logs"}
mkdir -p "$LOG_DIR"

echo "[RUN] Starting Ascend AI Service..."
exec uvicorn api_server:app \
    --host 0.0.0.0 \
    --port 18410 \
    --workers 1 \
    --timeout-keep-alive 120 \
    --log-level info \
    --proxy-headers \
    >> "$LOG_DIR/uvicorn.log" 2>&1
