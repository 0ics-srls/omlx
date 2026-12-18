#!/bin/zsh
# 0ics: NemoChonk trial on oMLX 0.8.7 (0ics-srls/omlx nemochonk-mac, the venv of `esegui omlx-nemochonk prove`), LAN :8199
# with the key in ~/.prove/omlx-nemochonk/chiave. Models are folders in /Volumes/MacII/local-ai.noindex/prova-nemochonk/models,
# where oQ also writes its builds. PARALLELO (default 1) = --max-concurrent-requests. The service's memory guard watches
# this PID as it watches omlx073.
set -euo pipefail
P=$HOME/.prove/omlx-nemochonk
export MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS=1000
export OMLX_MAX_IMAGE_UPLOAD_SIZE=200MB   # images: no count limit in oMLX, only bytes per image (default 50MB) and side
# Model settings (stato/model_settings.json, set with PUT /admin/api/models/<id>/settings): max_context_window 1048576,
# max_tokens 131072, enable_thinking true; the server's own defaults are 32768 and 32768. Sampling from the model card:
# temperature 1.0, top_p 1.0, min_p 0.005, top_k 0 (the server's defaults are top_p 0.95 and no min_p).
$HOME/.mac/in-servizio/guardia-memoria.sh $$ $P/log/guardia.log &!
exec $P/venv/bin/omlx serve --model-dir /Volumes/MacII/local-ai.noindex/prova-nemochonk/models --base-path $P/stato \
  --host 0.0.0.0 --port 8199 --max-concurrent-requests "${PARALLELO:-1}" --memory-guard-gb 232 --hot-cache-max-size 0 \
  --no-hf-cache --headless --log-level info --api-key "$(cat $P/chiave)"
