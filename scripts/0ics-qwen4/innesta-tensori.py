"""Graft tensors (by name prefix) from a base checkpoint into a model link folder: an extra safetensors shard with their
raw bytes, and the folder's index (a link) replaced by a real file that maps them to that shard.
Arguments: <base checkpoint dir> <name prefix> <link folder> <shard file name>."""
import json
import os
import struct
import sys

base, prefisso, cartella, nome_shard = sys.argv[1:5]


def intestazione(percorso):
    with open(percorso, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return n, json.loads(f.read(n))


mappa = json.load(open(os.path.join(base, "model.safetensors.index.json")))["weight_map"]
nomi = sorted(k for k in mappa if k.startswith(prefisso))
teste, pezzi, testa_nuova, pos = {}, [], {"__metadata__": {"format": "pt"}}, 0
for nome in nomi:
    f = os.path.join(base, mappa[nome])
    if f not in teste:
        teste[f] = intestazione(f)
    n, t = teste[f]
    a, b = t[nome]["data_offsets"]
    testa_nuova[nome] = {"dtype": t[nome]["dtype"], "shape": t[nome]["shape"], "data_offsets": [pos, pos + b - a]}
    pezzi.append((f, 8 + n + a, b - a))
    pos += b - a
grezzo = json.dumps(testa_nuova, separators=(",", ":")).encode()
grezzo += b" " * (-len(grezzo) % 8)
with open(os.path.join(cartella, nome_shard), "wb") as out:
    out.write(struct.pack("<Q", len(grezzo)) + grezzo)
    for f, inizio, lung in pezzi:
        with open(f, "rb") as fb:
            fb.seek(inizio)
            out.write(fb.read(lung))
indice_path = os.path.join(cartella, "model.safetensors.index.json")
indice = json.load(open(indice_path))
for nome in nomi:
    indice["weight_map"][nome] = nome_shard
indice["metadata"]["total_size"] = indice["metadata"].get("total_size", 0) + pos
os.remove(indice_path)  # it is a link to the download: the download stays as it is
json.dump(indice, open(indice_path, "w"), indent=2)
print(len(nomi), "tensori,", pos, "byte, in", nome_shard)
