# qwen4exp KV-cache modes: test suite + fixes (2026-12-28)

## Intent and why

The engine offers nine K/V cell formats (`--kv-type f16|q8|fp8|nvfp4|bnkv|bnkv3|bnko|bnkv6|bnkv5`), but for
the qwen4exp engine (Qwen3.8-Flash-Next, the live IQ3_S serve on 2xV100) nothing in `tests/` exercises the
engine's actual KV paths at the engine's real shapes. Live evidence from 2026-12-26:

- `f16` and `q8` work correctly (6/6 smoke questions, needle exact at 43k tokens, ~96-110 tok/s).
- `bnkv` silently corrupts generation despite `docs/BNKV.md` claiming Qwen4-family verification:
  "2+2" -> "2", counting prompts collapse into digit loops, MTP acceptance fell from ~55% to 21-38%,
  KV measured 5.30 KiB/token (2.69x, not the documented 3.88-3.94x — expected here because the QSA
  indexer key cache stays f16, but the corruption is real).
- `fp8`, `nvfp4` and the rest of the bnkv family (`bnkv3`, `bnko`, `bnkv5`, `bnkv6`) are untested on this model.

KV compression matters on this box: the pool at 262k ctx costs 3.56 GiB/card at f16 (8.62 KiB/token incl.
indexer keys); bnkv-class compression returns ~2 GiB/card to the expert cache and shrinks parked
conversations 3x (easing the 24 GiB `--park-gib` ceiling).

Goal: a permanent test that proves which modes work for qwen4exp, find the root cause of what fails, and
fix it — or document the mode as unsupported for this engine with evidence.

## Flash-Next geometry (GGUF metadata of the live IQ3_S shards)

`general.architecture = qwen4exp`; 48 layers, `full_attention_interval = 4` (12 QSA full-attention layers),
H=24, Hkv=2 (GQA ratio **12**), head_dim D=256, **partial RoPE `dimension_count = 64`**, rope base 1e7,
rope dimension_sections [11,11,10,0] (M-RoPE), QSA `compress_ratios` = 4 on attention layers, indexer
head_count 4 / key_length 128 / top_k 2048, hyper-connection count 4, MTP draft layer active, decode
window up to T=8 (`kMaxWindow`), slots 4, ctx 262144.

The verified-in-docs Qwen4-35B-A3B differs exactly where kernels branch: GQA ratio 8 (there is a dedicated
`qsa_attn_partial_gqa_k` dispatch for ratio == 8) vs 12 here. bnkv.h advertises "D=128 or D=256, any GQA
ratio, decode T=1..16" — so on paper the Flash-Next shape is supported; on the machine it is not.

## Current test coverage (what exists)

- `tests/test_bnkv.cu`: WHT orthogonality; `bnkv_attn_decode` (dense) vs an fp16 reference on real
  Muse-Glimmer dumps at H=16, Hkv=1, D=128; latency scaling bench. Never touches `bnkv_sparse_decode`
  (what qwen4exp actually calls) or D=256 decode accuracy.
- `tests/test_kvq.cu`: cell round-trips for f16/q8/fp8/nvfp4 at D=256 rows (no attention semantics).
- `bench/kv/kv_long.sh` + `bnk nll`: E2E quality harness that exists for Qwen4 cell formats only
  (`KV_TYPES="f16 f16r q8 fp8 nvfp4"`), driven by pre-tokenized `NAME-DEPTH.txt` files, KL against a
  dumped f16 top-64 reference.

Nothing tests: the bnkv family through the engine call sequence (`bnkv_store_kv` -> `bnkv_sparse_decode`,
prefill `bnkv_freeze_from_f32` / staged dequant), at Flash-Next shapes, or with T>1 decode windows.

## Goals

1. `tests/test_qwen4_kv.cu` (new, linked against `bnk_core`, patterned on `test_bnkv.cu`):
   - Drive the exact call sequence the engine uses for one attention layer, synthetic tensors:
     `attn_prep_bnkv`-equivalent normalized/rotated keys -> `bnkv_freeze_from_f32` /
     `bnkv_freeze_mean_and_repack` / `bnkv_store_kv` (prefill + decode store) -> `bnkv_sparse_decode`
     with a deterministic QSA `sel`/`nsel` block set (compress_ratio r=4) and `bnkv_attn_decode`
     (dense) as control; for kvq formats, store via `kv_store<M>` and read through a reference sparse
     attention using `kv_load8<M>` (mirrors `qsa_attn_partial_k`).
   - Shape matrix: D=256, H=24, Hkv=2, n_rot=64, r=4, T in {1, 5, 8}, context sizes {1K, 8K, 64K}
     (plus 256K for the latency-tolerant subset). Bisection variants when a case fails: n_rot 64 vs 256,
     Hkv 2 vs 3 (ratio 12 vs 8), r 4 vs 64, T 1 vs 8 — one dimension at a time.
   - Modes: all five bnkv formats + f16/q8/fp8/nvfp4, f16 as exact reference computed at FP32 in-kernel.
   - Metrics: rel L2 and cosine vs the fp32 reference attention output; for kvq formats additionally
     NLL/KL not at kernel level (E2E owns quality). PASS thresholds: f16 rel-L2 < 1e-3 (control),
     q8 < 0.05, fp8 < 0.10, nvfp4 < 0.20 (calibrate after first run against test_kvq cell errors),
     bnkv family: rel L2 < 0.003 and cos > 0.999 per docs/BNKV.md claims. Exit code non-zero on FAIL.
   - Runs with the live server up (few hundred MiB VRAM); prints a mode x shape table.
2. Root-cause and fix what fails: kernel-level bisection first (the variant matrix above), then a single
   fix in `src/kernels/bnkv.*` (or the engine call sites in `src/engine/engine.cpp` if the engine feeds
   wrong arguments, e.g. `qsh_.ratio`/`top_blocks`/`n_rot` mismatches). One hypothesis at a time; the
   failing test case is committed before the fix. Re-run f16/q8 controls with every change.
3. E2E verification on the full model, per mode that passes stage 1: extend the kv_long pattern to a
   Flash-Next run: `kv_long.sh` with `KV_TYPES` covering all nine modes (it already passes
   `BNK_KV_TYPE` through), tokenized corpora `NAME-{8192,32768}-DEPTH.txt` built once (reuse the texts
   bench/kv used: bnk docs prose + CUDA source, newer than training), KL/top-1 gate vs f16 reference
   dump: mean KL <= ~0.02 and same-top1 >= 96% for "works"; record results in a small table under
   `bench/kv/`.
4. `~/models/tools/bnk_kv_smoke.py`: the serve.sh-level battery already used by hand (6 short questions,
   43k-token exact needle, acceptance-rate sanity from server timings) so a future engine bump can
   re-verify whatever mode the live conf uses in one minute.
5. Documentation: results table appended to this spec; `docs/BNKV.md` gains a "qwen4exp/Flash-Next"
   status line; the live conf comment in `~/models/bnk-qwen38-flash-next-gsqiq3s-262k.conf` updated to
   the verified mode.

## Non-goals

- No upstream PR to christ-pher/bnk (work stays on a local branch `kv-modes-qwen4exp` of `~/projects/bnk`).
- No performance tuning of KV kernels (today: correctness + gates only).
- No changes to muse / inkling / chonk / deepseek / dense engines; their kv-mode menus stay as-is.
- Vision M-RoPE position math is not a separate axis (text positions exercise the same `mrope_pos`
   path with section scaling; revisit only if root cause lands there).

## Anti-goals

- Shipping a mode as "fixed" without an E2E KL/top-1 table on the real IQ3_S model.
- Regressing f16/q8 (they are the live daily modes) — controls run on every engine rebuild.
- Turning the unit test into a huge matrix; it must stay a single binary that finishes in minutes.

## Constraints

- Hardware: 2x V100-32GB (sm_70). Unit tests must fit ~1 GiB VRAM and run while the serve.sh config runs.
- The live serve.sh config hosts the operator's session; every full-model run stops it (~2.5 min reload).
  Batch all E2E arms into one engine-down window per build (kv_long.sh style loop, one process per mode,
  sequential, GPU free only while the server is stopped).
- Build: existing cmake tree (`cmake --build build`), new target in top-level `CMakeLists.txt` next to
  `test_bnkv`.
- Never scan weight dirs; read only GGUF headers. Warm the GPU before comparing latencies; correctness
  gates are not latency-sensitive.

## Approaches considered

- **A. Kernel unit tests + E2E gates (chosen).** Fast, server-safe iteration at kernel level to find root
  cause; one batched engine-down window for E2E proof per build. Chosen by the user ("everything").
- B. E2E battery only — would not localize the bug, each iteration costs a full model reload; rejected.
- C. Kernel unit only — leaves "works" unproven on the real model, which is the whole point; rejected.

## Open calls left to the plan/builder

- Exact `sel`/`nsel` synthetic construction (deterministic top-block choice from hashed pooled scores).
- Final numeric thresholds for kvq rel-L2 after the first calibration run.
- If a mode fails only on quality (format-intrinsic, e.g. nvfp4 on this model), record it as unsupported
  for qwen4exp in docs rather than force a code fix — the E2E table is the evidence either way.
- Whether `bnk nll` arms also run with `--mtp` off (acceptance noise-free NLL) — default: with the same
  MTP settings the server uses, since that is the serving path.
