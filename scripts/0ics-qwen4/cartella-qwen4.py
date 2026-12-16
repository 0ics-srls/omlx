"""A model folder for oMLX from a Qwen4 HF checkpoint, without its Python code:
weights and configs linked, the tokenizer from tokenizer-compat/, the processor configs copied without auto_map.
Arguments: <checkpoint dir> <new folder>."""
import json
import os
import sys

src, dst = sys.argv[1], sys.argv[2]
os.makedirs(dst, exist_ok=True)
compat = os.path.join(src, "tokenizer-compat")
dal_compat = set(os.listdir(compat)) if os.path.isdir(compat) else set()
senza_auto_map = {"processor_config.json", "preprocessor_config.json", "video_preprocessor_config.json"}
for nome in sorted(os.listdir(src)):
    p = os.path.join(src, nome)
    if nome.endswith(".py") or nome in ("tiktoken.model", "tokenizer-compat") or nome in dal_compat or os.path.isdir(p):
        continue
    q = os.path.join(dst, nome)
    if os.path.lexists(q):
        os.remove(q)
    if nome in senza_auto_map:
        c = json.load(open(p))
        c.pop("auto_map", None)
        json.dump(c, open(q, "w"), indent=2)
    else:
        os.symlink(p, q)
for nome in sorted(dal_compat):
    q = os.path.join(dst, nome)
    if os.path.lexists(q):
        os.remove(q)
    os.symlink(os.path.join(compat, nome), q)
print(sorted(n for n in os.listdir(dst) if not n.endswith(".safetensors")))
