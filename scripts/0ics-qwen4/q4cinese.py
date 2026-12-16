"""How often Qwen4 slips into CJK characters in Italian answers, per sampling setting.
Arguments: url (…/v1/chat/completions), model, repetitions. Prints, per setting, answers with CJK and an example."""
import json
import re
import sys
import urllib.request

url, modello, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
domande = [
    "Scrivi in italiano, in tre frasi, cos'è una cache LRU.",
    "Spiega in italiano, in un paragrafo, la differenza tra un processo e un thread.",
    "In italiano: quali sono i vantaggi di un database relazionale rispetto a uno a documenti? Cinque righe.",
]
impostazioni = {
    "greedy (T=0)": {"temperature": 0.0},
    "Qwen senza ragionamento (0.7/0.8/20, presence 1.5)": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5},
    "predefinito del modello (1.0/0.95/20)": {"temperature": 1.0, "top_p": 0.95, "top_k": 20},
}
cjk = re.compile(r"[぀-ヿ㐀-䶿一-鿿가-힯]")
for nome, camp in impostazioni.items():
    con, tot, esempio = 0, 0, ""
    for d in domande:
        for _ in range(n if camp["temperature"] > 0 else 1):
            body = {"model": modello, "messages": [{"role": "user", "content": d}], "max_tokens": 300,
                    "chat_template_kwargs": {"reasoning_effort": "off"}, **camp}
            req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": "Bearer " + open(__import__("os").path.expanduser("~/.prove/omlx-qwen4/chiave")).read().strip()})
            testo = json.load(urllib.request.urlopen(req, timeout=600))["choices"][0]["message"]["content"] or ""
            tot += 1
            trovati = cjk.findall(testo)
            if trovati:
                con += 1
                i = cjk.search(testo).start()
                esempio = esempio or testo[max(0, i - 60):i + 20].replace("\n", " ")
    print(f"{nome}: {con}/{tot} risposte con caratteri CJK" + (f" | es.: …{esempio}…" if esempio else ""), flush=True)
