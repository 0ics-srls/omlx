#!/bin/zsh
# Qwen4 test on oMLX 0.8.5 (0ics-srls/omlx qwen4-mac-m5ultra, venv of esegui omlx-qwen4 prove), LAN :8199 con chiave (stato/../chiave).
# The models are links in stato/models; the memory guard of the service watches this PID as for omlx073.
set -euo pipefail
P=$HOME/.prove/omlx-qwen4
export MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS=1000
$HOME/.mac/in-servizio/guardia-memoria.sh $$ $P/log/guardia.log &!
exec $P/venv/bin/omlx serve --model-dir /Volumes/MacII/local-ai.noindex/prova-qwen4-omlx/models --base-path $P/stato --host 0.0.0.0 --port 8199 \
  --max-concurrent-requests 1 --memory-guard-gb 232 --hot-cache-max-size 0 --no-hf-cache --headless --log-level info --api-key "$(cat $P/chiave)"
