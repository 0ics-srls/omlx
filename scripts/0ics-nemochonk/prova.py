"""0ics: NemoChonk on the trial server (:8199 loopback, key in ~/.prove/omlx-nemochonk/chiave), streamed requests.

    prova.py velocita <model> <source dir> <sizes in chars...>   reading and generation by prompt size (SFORZO, default low)
    prova.py sforzo <model> <efforts...>                         the same question at each effort: reasoning and answer
    prova.py strumento <model>                                   a tool call, then the answer from the tool's result
    prova.py immagine <model>                                    a drawn number read back from an image
    prova.py parallelo <model> <source dir> <n> <chars>          n requests at once: each and the total generation

Reading = time to the first token; generation = completion tokens after it over their time (reasoning included).
PROVA_URL and PROVA_CHIAVE (a key file) point it at another server, e.g. the Mac's llama-swap, to measure the same way.
"""

import base64
import io
import json
import os
import sys
import threading
import time
import urllib.request
from pathlib import Path

URL = os.environ.get("PROVA_URL", "http://127.0.0.1:8199/v1/chat/completions")
CHIAVE = Path(os.environ.get("PROVA_CHIAVE", Path.home() / ".prove/omlx-nemochonk/chiave")).read_text().strip()


def chiama(body: dict) -> dict:
    """One streamed request; returns text, reasoning, tool calls, usage, time to first token and total time."""
    body = {**body, "stream": True, "stream_options": {"include_usage": True}}
    req = urllib.request.Request(URL, json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "Authorization": "Bearer " + CHIAVE})
    t0 = time.time()
    primo = None
    testo, ragionamento, chiamate, usage, fine = [], [], {}, {}, None
    with urllib.request.urlopen(req, timeout=7200) as r:
        for riga in r:
            riga = riga.decode().strip()
            if not riga.startswith("data: ") or riga == "data: [DONE]":
                continue
            d = json.loads(riga[6:])
            if d.get("usage"):
                usage = d["usage"]
            for c in d.get("choices", []):
                delta = c.get("delta", {})
                pezzo = (delta.get("content") or "") + (delta.get("reasoning_content") or delta.get("reasoning") or "")
                if (pezzo or delta.get("tool_calls")) and primo is None:
                    primo = time.time()
                testo.append(delta.get("content") or "")
                ragionamento.append(delta.get("reasoning_content") or delta.get("reasoning") or "")
                for tc in delta.get("tool_calls") or []:
                    voce = chiamate.setdefault(tc.get("index", 0), {"name": "", "arguments": ""})
                    f = tc.get("function", {})
                    voce["name"] += f.get("name") or ""
                    voce["arguments"] += f.get("arguments") or ""
                fine = c.get("finish_reason") or fine
    t1 = time.time()
    return {"testo": "".join(testo), "ragionamento": "".join(ragionamento), "chiamate": list(chiamate.values()),
            "usage": usage, "ttft": (primo or t1) - t0, "totale": t1 - t0, "fine": fine}


def riga(r: dict) -> str:
    u = r["usage"]
    gen = u.get("completion_tokens", 0)
    durata = max(r["totale"] - r["ttft"], 1e-6)
    return (f"prompt {u.get('prompt_tokens', 0):>7} | primo token {r['ttft']:7.2f} s | {gen:>5} token a {gen / durata:6.1f} t/s"
            f" | lettura {u.get('prompt_tokens', 0) / max(r['ttft'], 1e-6):7.0f} t/s | fine {r['fine']}")


def sorgente(cartella: str) -> str:
    return "".join(p.read_text(errors="ignore") for p in sorted(Path(cartella).rglob("*.py")))


def domanda_codice(testo: str, chars: int) -> list:
    return [{"role": "user", "content": "Here is some source code:\n\n" + testo[:chars]
             + "\n\nIn two sentences, what does this code do?"}]


def velocita(modello: str, cartella: str, *misure: str) -> None:
    testo = sorgente(cartella)
    for chars in (int(m) for m in misure):
        r = chiama({"model": modello, "messages": domanda_codice(testo, chars), "max_tokens": 400,
                    "reasoning_effort": os.environ.get("SFORZO", "low")})
        print(riga(r), flush=True)


def sforzo(modello: str, *sforzi: str) -> None:
    domanda = ("A train leaves at 09:47 and arrives at 14:12 the same day, with two stops of 7 and 11 minutes. "
               "How many minutes is it actually moving? Answer with the number only.")
    for s in sforzi:
        r = chiama({"model": modello, "messages": [{"role": "user", "content": domanda}], "max_tokens": 32000,
                    "reasoning_effort": s})
        print(f"sforzo {s:>4}: ragionamento {len(r['ragionamento']):>6} caratteri | risposta {r['testo'].strip()[:60]!r} | "
              + riga(r), flush=True)


STRUMENTI = [{"type": "function", "function": {
    "name": "read_file", "description": "Read a text file from the project",
    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]


def strumento(modello: str) -> None:
    messaggi = [{"role": "user", "content": "Which version is written in /etc/progetto/VERSIONE? Read the file."}]
    r = chiama({"model": modello, "messages": messaggi, "tools": STRUMENTI, "max_tokens": 4000, "reasoning_effort": "low"})
    print(f"turno 1: fine {r['fine']} chiamate {r['chiamate']}", flush=True)
    if not r["chiamate"]:
        return
    c = r["chiamate"][0]
    messaggi += [{"role": "assistant", "content": r["testo"] or None,
                  "tool_calls": [{"id": "call_1", "type": "function", "function": c}]},
                 {"role": "tool", "tool_call_id": "call_1", "content": "versione=7.3.1-beta\n"}]
    r = chiama({"model": modello, "messages": messaggi, "tools": STRUMENTI, "max_tokens": 4000, "reasoning_effort": "low"})
    print(f"turno 2: {r['testo'].strip()[:200]!r}", flush=True)


def immagine(modello: str) -> None:
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (640, 360), "white")
    disegno = ImageDraw.Draw(img)
    disegno.rectangle((40, 40, 260, 300), outline="red", width=8)
    disegno.ellipse((360, 80, 580, 300), fill="blue")
    disegno.text((90, 140), "4271", fill="black", font=ImageFont.load_default(size=72))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    r = chiama({"model": modello, "max_tokens": 2000, "reasoning_effort": "low", "messages": [{"role": "user", "content": [
        {"type": "text", "text": "What number is written in the image, and what shapes and colours do you see? Be brief."},
        {"type": "image_url", "image_url": {"url": url}}]}]})
    print(f"immagine: {r['testo'].strip()[:300]!r} | " + riga(r), flush=True)


def parallelo(modello: str, cartella: str, n: str, chars: str) -> None:
    testo = sorgente(cartella)
    risultati: list = [None] * int(n)

    def una(i: int) -> None:
        risultati[i] = chiama({"model": modello, "messages": domanda_codice(testo[i * 997:], int(chars)), "max_tokens": 600,
                               "reasoning_effort": os.environ.get("SFORZO", "low")})

    t0 = time.time()
    fili = [threading.Thread(target=una, args=(i,)) for i in range(int(n))]
    for f in fili:
        f.start()
    for f in fili:
        f.join()
    for r in risultati:
        print(riga(r), flush=True)
    gen = sum(r["usage"].get("completion_tokens", 0) for r in risultati)
    print(f"{n} insieme: {gen} token in {time.time() - t0:.1f} s, in tutto {gen / (time.time() - t0):.1f} t/s", flush=True)


if __name__ == "__main__":
    {"velocita": velocita, "sforzo": sforzo, "strumento": strumento, "immagine": immagine,
     "parallelo": parallelo}[sys.argv[1]](*sys.argv[2:])
