"""Rebuild a safetensors shard of a derived checkpoint from the tensors of its base, when those tensors are untouched.
The header comes from the partial download (its first bytes); each tensor's bytes from the base checkpoint's files.
Arguments: <partial shard> <base checkpoint dir> <output file>. Checks the downloaded prefix byte by byte, prints the sha256."""
import hashlib
import json
import os
import struct
import sys

parziale, base, uscita = sys.argv[1], sys.argv[2], sys.argv[3]


def intestazione(percorso):
    with open(percorso, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return n, json.loads(f.read(n))


n, testa = intestazione(parziale)
mappa = json.load(open(os.path.join(base, "model.safetensors.index.json")))["weight_map"]
teste_base = {}
sha = hashlib.sha256()
with open(parziale, "rb") as fp:
    prefisso = os.path.getsize(parziale)
    grezzo = fp.read(8 + n)
    with open(uscita, "wb") as out:
        out.write(grezzo)
        sha.update(grezzo)
        scritti = 8 + n
        for nome, info in sorted(((k, v) for k, v in testa.items() if k != "__metadata__"), key=lambda kv: kv[1]["data_offsets"][0]):
            a, b = info["data_offsets"]
            assert 8 + n + a == scritti, f"buco prima di {nome}"
            file_base = os.path.join(base, mappa[nome])
            if file_base not in teste_base:
                teste_base[file_base] = intestazione(file_base)
            nb, tb = teste_base[file_base]
            ib = tb[nome]
            assert ib["dtype"] == info["dtype"] and ib["shape"] == info["shape"], f"forma diversa: {nome}"
            ba, bb = ib["data_offsets"]
            with open(file_base, "rb") as fb:
                fb.seek(8 + nb + ba)
                dati = fb.read(bb - ba)
            if scritti < prefisso:  # this part was downloaded: it must be identical
                fp.seek(scritti)
                scaricati = fp.read(min(len(dati), prefisso - scritti))
                assert scaricati == dati[:len(scaricati)], f"DIVERSO dal download: {nome}"
            out.write(dati)
            sha.update(dati)
            scritti += len(dati)
print("byte", scritti, "confrontati col download", min(prefisso, scritti), "sha256", sha.hexdigest())
