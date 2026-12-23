# NemoSand extension

Opt-in Engram/PLE sidecar for the NemoChonk engine. It grafts DeepSeek-V4.1's
n-gram embedding table into the recipient model's residual stream at `blk.1`:
each window's tokens are retokenized into the donor vocabulary by a Python
bridge, hashed into table rows, projected through a trained KV adapter, and
injected through a per-stream gate *before* block 1 reads the residual.

The extension is discovered at startup by self-registration (`bnk_extensions`,
see `../extension_cli.h`) and is **off by default**. Without it the engine runs
its plain paths unchanged; `runtime.enabled=false` or `runtime.alpha=0` in the
manifest is an exact no-op (no artifact is opened).

## What to download

Three artifacts (plus your NemoChonk model GGUF, passed as usual with
`--model`; its tokenizer metadata must match `tokenizer.recipient_gguf` in the
manifest):

| Artifact | Size | Source |
| --- | --- | --- |
| PLE table shard `DeepSeek-V4.1-Flash-1214-MXFP4-00009-of-00012.gguf` (tensor `blk.1.engram_embed.weight`) | 52,224,839,040 B | <https://huggingface.co/mxxm-t/DeepSeek-V4.1-Flash-1214-GGUF> (only shard `00009` is needed; keep the file complete — rows are read at hashed positions) |
| Adapter bundle `nemosand-m4-sparse-adapter-v0.1.0.tar.gz` (sha256 `db99b7a94f09687c2f3c0e9f8da56fc1c5d070f1219690b7249ee62328998ff5`) | 139,643,490 B | <https://github.com/RNA4219/NemoSand/releases/download/v0.1.0/nemosand-m4-sparse-adapter-v0.1.0.tar.gz> |
| Donor tokenizer metadata: first 64 MiB of shard `00001` | 67,108,864 B | bounded range fetch from the same Hugging Face repo — only the GGUF header/tokenizer metadata is read, the full 38.5 GB shard is **not** needed |

The extracted bundle contains:

- `adapter_m4mx_slot0_kv_f16.bin` — folded KV projection `[12288, 6144]` f16
- `adapter_m4mx_slot0_gate_f32.bin` — gate weights `[3, 3072]` f32
- `ds41_token_map.bin` — 129,280-entry int32 recipient→donor token map
- `ds41_engram_meta.json` — donor hash metadata (multipliers, head offsets/primes)

Donor-head fetch example:

```sh
curl -L -r 0-67108863 -o donor-00001-head.gguf \
  https://huggingface.co/mxxm-t/DeepSeek-V4.1-Flash-1214-GGUF/resolve/main/DeepSeek-V4.1-Flash-1214-MXFP4-00001-of-00012.gguf
```

The bridge also needs a Python with the `regex` module — the repo `.venv`
works (`/path/to/bnk/.venv/bin/python`).

## Manifest

One JSON file names every artifact and runtime knob (relative paths resolve
against the manifest's directory). Runnable example:

```json
{
  "version": 1,
  "layer": 1,
  "table": {
    "path": "/path/to/DeepSeek-V4.1-Flash-1214-MXFP4-00009-of-00012.gguf",
    "tensor": "blk.1.engram_embed.weight",
    "row_base": 0,
    "format": "auto"
  },
  "hash": {
    "metadata": "nemosand-m4-sparse-adapter-v0.1.0/ds41_engram_meta.json",
    "metadata_layer": 1,
    "slot": 0,
    "ngram": 4,
    "heads": 8,
    "head_dim": 256,
    "pad_id": 2,
    "pad_mapped": 2,
    "window": 8,
    "mode": "true",
    "shuffle_seed": 42
  },
  "tokenizer": {
    "recipient_gguf": "/path/to/NemoChonk-Nano-95B-A7B-Preview-MXFP4-Q8_0.gguf",
    "donor_gguf": "donor-00001-head.gguf",
    "token_map": "nemosand-m4-sparse-adapter-v0.1.0/ds41_token_map.bin",
    "token_map_size": 129280,
    "token_map_endian": "little",
    "bridge": ["/path/to/bnk/.venv/bin/python", "/path/to/bnk/serve/nemosand_bridge.py"]
  },
  "adapter": {
    "kv": "nemosand-m4-sparse-adapter-v0.1.0/adapter_m4mx_slot0_kv_f16.bin",
    "kv_format": "f16",
    "kv_rows": 12288,
    "kv_cols": 6144,
    "gate": "nemosand-m4-sparse-adapter-v0.1.0/adapter_m4mx_slot0_gate_f32.bin",
    "gate_format": "f32",
    "gate_rows": 3,
    "gate_cols": 3072,
    "endian": "little"
  },
  "runtime": {
    "enabled": true,
    "alpha": 0.8,
    "tau": 0.05,
    "smooth_temp": 0.0,
    "keep": 1.0,
    "rms_eps": 1e-05,
    "stream_mask": [0, 0, 1],
    "kv_precision": "q8_0"
  }
}
```

Notes:

- `hash.mode` is `"true"` for the real hash or `"shuffled"` as an A/B control
  (same rows, shuffled buckets — must behave like no graft if the graft is real).
- `runtime.kv_precision` selects KV-adapter storage: `q8_0` (~76 MiB,
  quantized GEMV, default; use this on 16 GiB cards), `f16` (~151 MiB) or
  `f32` (~302 MiB, exact). `BNK_NEMOSAND_KV_PRECISION` overrides it per profile.
- 64-bit hash values above 2^53−1 must be written as decimal strings in JSON
  (the parser stores numbers as `double`); the donor meta file already uses
  the string form where needed.
- The manifest layer must lie inside the loaded blocks, and
  `recipient_gguf` must be the `--model` file (or carry identical tokenizer
  metadata); both are validated at load.

## Enable

Directly with the engine binary:

```sh
build/bnk serve --enable-extensions nemosand \
  --nemosand-manifest /path/to/manifest.json --model /path/to/recipient.gguf ...
```

or via the environment instead of the flag: `BNK_NEMOSAND_MANIFEST=/path/to/manifest.json`
(the CLI flag wins). `--enable-extensions` takes a comma-separated,
repeatable list; an unknown name is an error, and `--nemosand-*` options given
without enabling the extension are ignored with a warning.

Through the HTTP server (`serve/server.py`) just pass its own
`--nemosand-manifest PATH` (or set `BNK_NEMOSAND_MANIFEST` in the serve
profile's env): the server forwards both `--nemosand-manifest` and
`--enable-extensions nemosand` to the engine.

Confirm activation in the engine log:

```text
bnk: nemochonk: nemosand sidecar active at blk.1
```

## Behavior notes

- Works in the full serving profile — multiple slots/stages, CUDA graphs,
  built-in MTP + partial commits/speculation, pipelined prefill/batched
  decode, vision (image placeholders are suffix breaks), expert offload, and
  parking/checkpoint/rollback/fork. The bridge is stateless; contexts are
  rebuilt from slot history + the current window on every run, so there is no
  per-conversation sidecar state to save or restore.
- The 52 GB table is memory-mapped and read on demand (batched
  `MADV_WILLNEED` + parallel copies per window). It is **not** prefetched or
  locked at startup; cold rows fault from the page cache.
- Tests: `build/test_nemosand` (all modes) exercises manifest parsing, the
  hasher, the bridge, the sidecar kernels, and the engine seam.
  `tools/nemosand_check.py` drives `test_chonk` (direct-driver mode) for
  real-artifact checks including the true-vs-shuffled hash comparison.

### Second adapter profile: `cleanroom_v3`

An alternative graft adapter (xtlvltech B-Line V3, Apache-2.0, a clean-room
re-trained adapter) can replace the legacy RNA4219 bundle. It ships as one
72 MiB safetensors file
([nxtlvltech/NemoChonk-Nano-95B-A7B-Engram-L1-Graft-V3](https://huggingface.co/nxtlvltech/NemoChonk-Nano-95B-A7B-Engram-L1-Graft-V3/resolve/main/nemochonk95b_engram_l1_graft_v3.safetensors)):
`W_key`/`W_val` BF16 `[3072, 6144]`, RMSNorm gains for the engram row, the
residual stream 2 and the key, plus `gate_bias`/`gamma` scalars and
`calibrated_tau=0.705` in the safetensors metadata. The forward is
`k = W_key · RMSNorm_e(e)`, `v = W_val · RMSNorm_e(e)`, then on stream 2 only
`g = sigmoid(dot(RMSNorm_h(S₂), RMSNorm_k(k))/sqrt(3072) + gate_bias)`
(hard-thresholded at tau, scaled by `alpha · gamma`), `S₂ += g · v`.
Donor rows still come from the same GGUF table shard as the legacy profile
(quantization differs from their FP8 training shard); bridge, hash and
gather are unchanged. The legacy profile remains the default
(no `adapter.kind`).

```json
"adapter": {
  "kind": "cleanroom_v3",
  "kv": "nemochonk95b_engram_l1_graft_v3.safetensors"
},
"runtime": { "alpha": 1.0, "...": "..." }
```

`kv` resolves against the manifest directory like every other artifact;
the legacy `kv_format`/`kv_rows`/`gate_*` fields are not required (and are
ignored if present) under this kind.

## Measured results (2026-12-23, 2xV100, MXFP4-Q8_0 recipient)

Wiring verified (`nemosand_check.py hash-ab`): true vs shuffled stream dumps
are identical before `blk.1` and differ after it (stream 2 only).

Performance, extension on vs off (64K Wikipedia prefill, cold/warm cache;
decode over 5 long-generation tasks):

| | prefill tok/s | decode tok/s |
| --- | --- | --- |
| off | 4939 | ~150 |
| on (RNA4219, after fixes) | 3946 cold / 4535 warm | ~125-146 |

Remaining cost is cold table faults plus bridge latency in decode; prefill
preparation overlaps one chunk ahead.

Quality (off / RNA4219 / cleanroom_v3; adapter Q8 vs F16 makes no difference):

| Suite | off | RNA4219 (F16) | cleanroom_v3 |
| --- | --- | --- | --- |
| WikiText-2 NLL (PPL) | 1.8482 (6.349) | 1.8479 (6.346) | 1.8441 (6.322) |
| Python code NLL (PPL) | 1.0074 (2.738) | 1.0074 (2.738) | 1.0072 (2.738) |
| C++ code NLL (PPL) | 0.8503 (2.340) | 0.8501 (2.340) | 0.8441 (2.326) |
| AA-Omniscience-100 correct | 7/100 | 7/100 | 7/100 |
| MMLU-Pro 224 correct (long thinking) | 179/224 | - | 178/224 |

RNA4219 has no measurable effect (as in upstream's MXFP4 wt2); cleanroom_v3
gives small NLL gains on wt2/C++ and nothing on generation suites. Its
injection scale is calibrated: alpha sweep on wt2 peaks at alpha=0.5
(dNLL -0.0051) and degrades by alpha=2 (+0.0099).
