"""Generation speed of an oMLX round from its log: per request tokens / (time - first token), summed.
Arguments: log file, model name, from time (YYYY-MM-DD HH:MM)."""
import re
import sys

log, modello, da = sys.argv[1], sys.argv[2], sys.argv[3]
fasce = {"<100k": [0, 0.0], "100-160k": [0, 0.0], ">160k": [0, 0.0]}
n = tt = 0
pmax = 0
for riga in open(log, errors="ignore"):
    if riga[:16] < da or f"model={modello}," not in riga:
        continue
    m = re.search(r"(\d+) tokens in ([\d.]+)s.*prompt: (\d+).*stream_model_ttft=([\d.]+)s", riga)
    if not m:
        continue
    t, tempo, p, f = int(m[1]), float(m[2]), int(m[3]), float(m[4])
    k = "<100k" if p < 100_000 else "100-160k" if p < 160_000 else ">160k"
    fasce[k][0] += t
    fasce[k][1] += max(tempo - f, 1e-3)
    n += 1
    tt += f
    pmax = max(pmax, p)
print(f"{n} richieste, prompt max {pmax}, primo token medio {tt / max(n, 1):.2f} s")
for k, (t, s) in fasce.items():
    if t:
        print(f"  {k}: {t} token, {t / s:.0f} t/s")
