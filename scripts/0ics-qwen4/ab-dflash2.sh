#!/bin/bash
# ab-dflash2.sh — A/B su Qwen4-35B-A3B oQ8 (Mac Studio): Lightning MTP di oMLX contro DFlash2 (RadixArk) servito da Splash
# dentro oMLX. Un SECONDO server oMLX su 127.0.0.1:8198 con il suo --base-path (stato-dflash2/): il server della prova
# su :8199 (stato/) non riceve richieste e i suoi file non si toccano; :8000 (llama-swap), ~/.mac e ~/local-ai nemmeno
# (di ~/.mac si ESEGUE solo la guardia della memoria, come fa serve.sh, sul PID di questo server).
#
# LANCIARE SOLO A MAC LIBERO (nessun giro su :8199, niente prove su :8000) e dopo aver contato la memoria.
#
# Fasi (FASI="mtp dflash2", in quest'ordine, server riavviato fra le due):
#   mtp      oMLX in-process, VLMBatchedEngine + Lightning MTP: le stesse impostazioni di qwen4-35b-a3b-oQ8-mtp in stato/.
#   dflash2  external_engine "splash" + dflash_draft_model = la cartella del drafter: oMLX lancia `splash serve
#            --draft-model ...` e gli gira le richieste. Serve Splash >= 1.7.6 installato (NON lo installa lo script:
#            brew install incoai/tap/splash, oppure il tar.gz della release in ~/.local/bin). Il DFlash in-process di oMLX
#            (dflash_enabled) per qwen4_moe NON esiste in questo albero: vedi il rapporto.
# Misura: stesso prompt corto e lungo (~245k token di testo-codice.txt), temperatura 1.0, top_p 0.95, top_k 20 (dalle
# impostazioni del modello), presence_penalty 1.0, ragionamento low (forzato dalle impostazioni). Generazione = token
# dopo il primo / tempo dopo il primo. Accettazione: righe MTP[...] del log di oMLX; righe Done del log di Splash.
#
# Variabili: FASI, RIPETIZIONI (3), MAX_TOKENS (1024), LUNGO_CHARS (900000 ≈ 245k token; il conteggio vero esce nel
# risultato), GUARD_GB (100: tetto di memoria di QUESTO server), MIN_LIBERI_GB (110), SPLASH_KV (int8|bf16, int8).
set -euo pipefail

P=$HOME/.prove/omlx-qwen4
S=$P/stato-dflash2
PORT=8198
BASE=http://127.0.0.1:$PORT
MODELS=/Volumes/MacII/local-ai.noindex/prova-qwen4-omlx/models
MODEL=qwen4-35b-a3b-oQ8-mtp
DRAFT=/Volumes/MacII/local-ai.noindex/prova-qwen4-omlx/drafter/Qwen4-35B-A3B-Dflash2
DRAFT_SHA=50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d
TESTO=$P/testo-codice.txt
FASI=${FASI:-"mtp dflash2"}
RIPETIZIONI=${RIPETIZIONI:-3}
MAX_TOKENS=${MAX_TOKENS:-1024}
LUNGO_CHARS=${LUNGO_CHARS:-900000}
GUARD_GB=${GUARD_GB:-100}
MIN_LIBERI_GB=${MIN_LIBERI_GB:-110}
SPLASH_KV=${SPLASH_KV:-int8}
OUT=$S/risultati/$(date +%Y%m%d-%H%M%S)
PY=$P/venv/bin/python

muori() { echo "ab-dflash2: $*" >&2; exit 1; }

# --- controlli prima di partire -------------------------------------------------------------------------------------
[ -d "$MODELS/$MODEL" ] || muori "manca $MODELS/$MODEL (MacII montato?)"
[ -f "$TESTO" ] || muori "manca $TESTO"
if lsof -nP -iTCP:$PORT -sTCP:LISTEN >/dev/null 2>&1; then muori "la porta $PORT è già occupata"; fi

liberi_gb() {
  vm_stat | awk '/page size of/{ps=$8} /Pages free/{f=$3} /Pages inactive/{i=$3} /Pages speculative/{s=$3} /Pages purgeable/{p=$3}
    END{gsub("[.]","",f);gsub("[.]","",i);gsub("[.]","",s);gsub("[.]","",p); print int((f+i+s+p)*ps/1073741824)}'
}
L=$(liberi_gb)
echo "memoria disponibile (free+inactive+speculative+purgeable): ${L} GB; servono ${MIN_LIBERI_GB} GB"
[ "$L" -ge "$MIN_LIBERI_GB" ] || muori "memoria insufficiente: ${L} GB < ${MIN_LIBERI_GB} GB (conta :8199, :8000, whisper)"

SPLASH=""
case " $FASI " in
  *" dflash2 "*)
    for c in "$(command -v splash 2>/dev/null || true)" /opt/homebrew/bin/splash /usr/local/bin/splash "$HOME/.local/bin/splash"; do
      if [ -n "$c" ] && [ -x "$c" ]; then SPLASH=$c; break; fi
    done
    [ -n "$SPLASH" ] || muori "Splash non installato (serve >= 1.7.6): brew install incoai/tap/splash — da chiedere a ©User"
    V=$("$SPLASH" --version 2>&1 | grep -Eo '[0-9]+\.[0-9]+\.[0-9]+' | head -1)
    case "$V" in
      ''|0.*|1.[0-6].*|1.7.[0-5]) muori "Splash $V a $SPLASH: Qwen4-35B-A3B vuole 1.7.6 o più";;
    esac
    echo "Splash $V a $SPLASH"
    [ -f "$DRAFT/config.json" ] && [ -f "$DRAFT/model.safetensors" ] || muori "manca il drafter in $DRAFT"
    H=$(shasum -a 256 "$DRAFT/model.safetensors" | awk '{print $1}')
    [ "$H" = "$DRAFT_SHA" ] || muori "sha256 del drafter diverso: $H"
    ;;
esac

mkdir -p "$S/logs" "$S/cache" "$OUT"
echo "risultati in $OUT"

# --- impostazioni per fase (solo in stato-dflash2/) ----------------------------------------------------------------
# Le chiavi sono quelle di qwen4-35b-a3b-oQ8-mtp in stato/model_settings.json; cambiano solo i motori di decodifica.
scrivi_impostazioni() {
  local fase=$1 mtp=false extra=""
  if [ "$fase" = mtp ]; then
    mtp=true
  else
    extra="\"external_engine\": \"splash\", \"dflash_draft_model\": \"$DRAFT\","
  fi
  cat > "$S/model_settings.json" <<EOF
{
  "version": 3,
  "models": {
    "$MODEL": {
      $extra
      "max_context_window": 262144,
      "temperature": 1.0,
      "top_p": 0.95,
      "top_k": 20,
      "presence_penalty": 1.0,
      "force_sampling": false,
      "chat_template_kwargs": {"reasoning_effort": "low"},
      "forced_ct_kwargs": ["reasoning_effort"],
      "qwen4_ple_ssd_offload": false,
      "thinking_budget_enabled": true,
      "thinking_budget_tokens": 262144,
      "guided_grammar_enabled": false,
      "turboquant_kv_enabled": false,
      "specprefill_enabled": false,
      "moe_expert_offload_enabled": false,
      "dflash_enabled": false,
      "mtp_enabled": $mtp,
      "vlm_mtp_enabled": false,
      "trust_remote_code": false
    }
  }
}
EOF
}
# Splash: formato della cache KV (int8 è il default di oMLX per Splash; bf16 per confrontare a pari cache). Scritto una
# volta, prima del primo avvio: oMLX completa da solo le altre sezioni.
[ -f "$S/settings.json" ] || printf '{"integrations": {"splash_kv_format": "%s"}}\n' "$SPLASH_KV" > "$S/settings.json"

PID=""; GPID=""
ferma() {
  [ -n "$PID" ] || return 0
  kill -TERM "$PID" 2>/dev/null || true
  for _ in $(seq 60); do kill -0 "$PID" 2>/dev/null || break; sleep 1; done
  kill -0 "$PID" 2>/dev/null && kill -9 "$PID" 2>/dev/null || true
  # Uno Splash rimasto orfano di QUESTO server ha la cache sotto $S/cache.
  for s in $(pgrep -f "splash serve.*$S/cache" || true); do kill -TERM "$s" 2>/dev/null || true; done
  PID=""
}
trap ferma EXIT

avvia() {
  local fase=$1
  export MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS=1000
  nohup "$P/venv/bin/omlx" serve --model-dir "$MODELS" --base-path "$S" --host 127.0.0.1 --port $PORT \
    --max-concurrent-requests 1 --memory-guard-gb "$GUARD_GB" --hot-cache-max-size 0 \
    --paged-ssd-cache-dir "$S/cache" --paged-ssd-cache-max-size 40GB --no-hf-cache --headless --log-level info \
    --api-key "$(cat "$P/chiave")" > "$S/logs/serve-$fase.log" 2>&1 &
  PID=$!
  "$HOME/.mac/in-servizio/guardia-memoria.sh" "$PID" "$S/logs/guardia.log" &
  GPID=$!
  for _ in $(seq 300); do
    # Qualunque risposta HTTP (anche 401 senza chiave) = server in ascolto; 000 = non ancora.
    c=$(curl -s -o /dev/null -w '%{http_code}' "$BASE/health" 2>/dev/null || true)
    [ -n "$c" ] && [ "$c" != 000 ] && return 0
    kill -0 "$PID" 2>/dev/null || muori "il server della fase $fase è uscito: $S/logs/serve-$fase.log"
    sleep 1
  done
  muori "il server della fase $fase non risponde dopo 300 s"
}

# --- cliente: una richiesta in streaming, una riga JSON di risultato ---------------------------------------------
richiesta() {  # fase tipo giro max_tokens
  "$PY" -I - "$BASE" "$MODEL" "$P/chiave" "$TESTO" "$LUNGO_CHARS" "$1" "$2" "$3" "$4" <<'PY'
import json, sys, time, urllib.request
base, model, keyfile, testo, chars, fase, tipo, giro, max_tokens = sys.argv[1:10]
if tipo == "corto":
    msg = "Scrivi in Python una cache LRU con TTL per voce, thread-safe, con i test pytest. Spiega le scelte."
else:
    src = open(testo, encoding="utf-8", errors="ignore").read()[: int(chars)]
    msg = "Here is some source code:\n\n" + src + "\n\nDescribe the architecture of this code: modules, responsibilities, data flow."
body = {"model": model, "messages": [{"role": "user", "content": msg}], "max_tokens": int(max_tokens),
        "temperature": 1.0, "top_p": 0.95, "presence_penalty": 1.0, "stream": True,
        "stream_options": {"include_usage": True}}
key = open(keyfile).read().strip()
req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(),
                             {"Content-Type": "application/json", "Authorization": "Bearer " + key})
t0 = time.time(); primo = None; usage = {}; pezzi = 0
with urllib.request.urlopen(req, timeout=7200) as r:
    for riga in r:
        riga = riga.decode().strip()
        if not riga.startswith("data: ") or riga == "data: [DONE]":
            continue
        d = json.loads(riga[6:])
        if d.get("usage"):
            usage = d["usage"]
        for c in d.get("choices", []):
            delta = c.get("delta") or {}
            if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"):
                pezzi += 1
                if primo is None:
                    primo = time.time()
fine = time.time()
pt, ct = usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
gen = (ct - 1) / (fine - primo) if primo and ct > 1 and fine > primo else 0.0
print(json.dumps({"fase": fase, "tipo": tipo, "giro": int(giro), "prompt_tokens": pt, "completion_tokens": ct,
                  "primo_token_s": round((primo or fine) - t0, 2), "gen_tps": round(gen, 2), "pezzi": pezzi}), flush=True)
PY
}

for fase in $FASI; do
  echo "=== fase $fase ==="
  scrivi_impostazioni "$fase"
  avvia "$fase"
  da=$(date '+%Y-%m-%d %H:%M:%S')
  # Riscaldamento (carica il modello; per dflash2 avvia Splash: la prima volta legge e hashi i pesi, fino a 600 s).
  richiesta "$fase" corto 0 16 > /dev/null
  for tipo in corto lungo; do
    for i in $(seq "$RIPETIZIONI"); do
      richiesta "$fase" "$tipo" "$i" "$MAX_TOKENS" | tee -a "$OUT/misure.jsonl"
    done
  done
  if [ "$fase" = mtp ]; then
    awk -v da="$da" 'substr($0,1,19) >= da && /MTP\[[0-9]+\] finish=/' "$S/logs/server.log" > "$OUT/accettazione-mtp.log" || true
  else
    grep -h -i "done" "$S"/logs/splash/*.log > "$OUT/accettazione-dflash2.log" 2>/dev/null || true
    cp "$S"/logs/splash/*.log "$OUT/" 2>/dev/null || true
  fi
  ferma
done

# --- riassunto ------------------------------------------------------------------------------------------------------
"$PY" -I - "$OUT" <<'PY'
import json, re, statistics, sys
from pathlib import Path
out = Path(sys.argv[1])
righe = [json.loads(r) for r in (out / "misure.jsonl").read_text().splitlines() if r.strip()]
for fase in ("mtp", "dflash2"):
    for tipo in ("corto", "lungo"):
        g = [r["gen_tps"] for r in righe if r["fase"] == fase and r["tipo"] == tipo]
        p = [r["prompt_tokens"] for r in righe if r["fase"] == fase and r["tipo"] == tipo]
        if g:
            print(f"{fase:8s} {tipo:6s} prompt {max(p):>7d} tok  gen mediana {statistics.median(g):6.1f} t/s  ({', '.join(f'{x:.1f}' for x in g)})")
f = out / "accettazione-mtp.log"
if f.exists():
    tc = [float(m[1]) for m in re.finditer(r"tok/cycle=([\d.]+)", f.read_text())]
    ac = [(int(a), int(b)) for a, b in re.findall(r"accept=(\d+)/(\d+)", f.read_text())]
    if tc:
        print(f"MTP: tok/ciclo mediana {statistics.median(tc):.2f}; accettate {sum(a for a, _ in ac)}/{sum(b for _, b in ac)}")
f = out / "accettazione-dflash2.log"
if f.exists():
    print("DFlash2 (Splash, righe Done = 1 + accettati/cicli):")
    print("\n".join(f.read_text().splitlines()[-8:]))
PY
echo "fatto: $OUT"
