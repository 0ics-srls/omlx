"""Qwen4 on oMLX (:8199 loopback): prompts of growing size from a source text, streamed.
Reading = time to the first token; generation = tokens after it over their time. Arguments: model, text file, sizes in chars."""
import json
import sys
import time
import urllib.request

modello, testo_file = sys.argv[1], sys.argv[2]
testo = open(testo_file, encoding="utf-8", errors="ignore").read()
for chars in [int(a) for a in sys.argv[3:]]:
    if chars == 0:
        msg = "Scrivi in italiano, in tre frasi, cos'è una cache LRU."
    else:
        msg = "Here is some source code:\n\n" + testo[int(__import__("os").environ.get("OFFSET", "0")):][:chars] + "\n\nIn one sentence, what does this code do?"
    body = {"model": modello, "messages": [{"role": "user", "content": msg}], "max_tokens": 200, "stream": True,
            "stream_options": {"include_usage": True}, "chat_template_kwargs": {"reasoning_effort": "off"}}
    req = urllib.request.Request("http://127.0.0.1:8199/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "Authorization": "Bearer " + open(__import__("os").path.expanduser("~/.prove/omlx-qwen4/chiave")).read().strip()})
    t0 = time.time()
    primo = None
    pezzi = []
    usage = {}
    with urllib.request.urlopen(req, timeout=3600) as r:
        for riga in r:
            riga = riga.decode().strip()
            if not riga.startswith("data: ") or riga == "data: [DONE]":
                continue
            d = json.loads(riga[6:])
            if d.get("usage"):
                usage = d["usage"]
            for c in d.get("choices", []):
                t = (c.get("delta") or {}).get("content") or ""
                if t:
                    if primo is None:
                        primo = time.time()
                    pezzi.append(t)
    fine = time.time()
    pt, ct = usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
    lettura = pt / (primo - t0) if primo and pt else 0
    gen = (ct - 1) / (fine - primo) if primo and ct > 1 and fine > primo else 0
    print(f"{chars} chars = {pt} tok: lettura {lettura:.0f} t/s ({(primo or fine) - t0:.1f} s), gen {gen:.0f} t/s ({ct} tok) | "
          f"{''.join(pezzi)[:150]!r}", flush=True)
