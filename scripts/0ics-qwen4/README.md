# 0ics: Qwen4-35B-A3B and its Heretic variant, from the published weights to oQ8

The scripts that made `Qwen4-35B-A3B-Heretic-oQ8-mtp`, the weights in service on the Mac Studio, on 2026-12-04 with this
branch. Until 2026-12-16 they lived only in `~/.prove/omlx-qwen4` on the Mac.

## Sources

| repository | revision |
|---|---|
| `Qwen/Qwen4-35B-A3B` (the base) | `849378c8db0d4537b7c6731738147378729d8920` |
| `synthetic0x/Qwen4-35B-A3B-Heretic` | `cfb948646495d7aed684bca251a46add75099baa` |

## Steps

1. **The 41 GB shard, without downloading it.** Heretic's second shard is only the n-gram (PLE) table, untouched from the
   base. `ricostruisci-shard.py <partial shard> <base checkpoint> <output>` takes the header from the first bytes of the
   download and the tensors from the base, checks whatever was already downloaded byte by byte, and prints the sha256 to
   compare with the one published on Hugging Face. It was
   `93a5e3251b48bf075192ebda11c71691428454c9db4026406b15fe43083156fc`.
2. **A model folder oMLX accepts.** `cartella-qwen4.py <checkpoint> <new folder>` links weights and configs, leaves out the
   checkpoint's Python code, takes the tokenizer from `tokenizer-compat/` and drops `auto_map` from the processor configs.
3. **Heretic only: the base's configs.** Heretic's `config.json` was saved by transformers 5.27 (`indexed_attention` instead of
   `full_attention`, `num_mtp_layers`) and oMLX refuses it. Put the base's `config.json` and `processor_config.json` in the
   new folder.
4. **Heretic only: the MTP head.** Heretic is published without it. `innesta-tensori.py <base checkpoint> <name prefix>
   <folder> model-mtp-ufficiale.safetensors` copies the base's BF16 MTP tensors into an extra shard and points the folder's
   index to it.
5. **oQ8**, through the admin API of a running oMLX: `POST /admin/api/oq/start` with the folder as `model_path`,
   `oq_level` 8, `preserve_mtp` true, `enhanced` false. Unload the base model first: with it in memory the quantizer takes the
   4-bit proxy and fails. The result is 57.8 GB with 76 MTP tensors.

## Checks used then

`serve.sh` starts the trial server on :8199. Against it: `q4mac.py` (reading and generation by prompt size), `q4immagine.py`
(images), `q4cinese.py` (Chinese characters in Italian answers), `q4rifiuti.py` (refusals of harmless borderline requests),
`velocita-giro.py` (speed of a run from the log). `ab-dflash2.sh` compares oMLX's MTP with DFlash2 on Splash.

They are kept as they were: their paths point to trial folders that were deleted on 2026-12-16, and they read the server's key
from `~/.prove/omlx-qwen4/chiave`, which is not in the repository.
