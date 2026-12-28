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
   - **Speculative-window sequence arm (prime suspect, not optional):** store T=8 rows at speculative
     positions, rewind the position, re-store different tokens over the same positions, then decode —
     compare vs a no-speculation run. Live evidence implicates exactly this path: MTP acceptance
     collapsed 55%->21-38% under bnkv, `bnkv_cache_invalidate_from` (bnkv.cu:3457) has **no call site**
     in src/ (rejected rows' LRU cache entries/stamps survive), and the pre-warmup running mean
     (`kBnkvMeanWarmup = 512`) integrates speculative rows that a later commit rejects, freezing a
     wrong mu for the whole rest of the sequence.
   - **Prefill-path arm:** bnkv prefill attention does not use `bnkv_*_decode` — it reads the pinned
     host archive / staged VRAM dequant through `qsa_attention_prefill_staged` (qsa.cu:1545,
     prefill.cpp:361-373). Test one ~40K-token synthetic staged-prefill arm crossing
     `kQsaBnkvStageToks = 32768` (single-stage vs tiled-stage paths).
   - Shape matrix: D=256, H=24, Hkv=2, n_rot=64, r=4, T in {1, 5, 8}, context sizes {1K, 8K, 64K}
     (plus 256K for the latency-tolerant subset). Bisection variants when a case fails: n_rot 64 vs 256,
     Hkv 2 vs 3 (ratio 12 vs 8), r 4 vs 64, T 1 vs 8, spec-rewind on/off — one dimension at a time.
   - Modes: all five bnkv formats + f16/q8/fp8/nvfp4, f16 as exact reference computed at FP32 in-kernel.
     For bnkv5 also verify both qh plane sizes (`bnkv_mode_kqh_row_bytes` gives 7*D/32,
     `bnkv_mode_vqh_row_bytes` maps v through the 324 pseudo-mode to 5*D/32 while the BnkvLayerBuf
     comment claims 7*D/32 — an undersized v_qh allocation is itself a corruption candidate).
   - Metrics: rel L2 and cosine vs the fp32 reference attention output; for kvq formats additionally
     NLL/KL not at kernel level (E2E owns quality). PASS thresholds: f16 rel-L2 < 1e-3 (control),
     q8 < 0.05, fp8 < 0.10, nvfp4 < 0.20 (calibrate after first run against test_kvq cell errors);
     PR-DREA modes (bnkv/bnkv3/bnko): rel L2 < 0.003 and cos > 0.999 per docs/BNKV.md; zero-host
     E8 modes (bnkv6/bnkv5): threshold calibrated to their documented SNR floor (35.03 / 31.95 /
     28.98 dB -> ~1.8-3.6% per-cell RMS), i.e. the gate is "at the format noise floor", and their real
     verdict is the E2E table, not the kernel gate. Exit code non-zero on FAIL.
   - Runs with the live server up (few hundred MiB VRAM); prints a mode x shape table.
2. Root-cause and fix what fails: kernel-level bisection first (the variant matrix above), then a single
   fix in `src/kernels/bnkv.*` or `src/engine/engine.cpp` (call sites; note `bnkv_cache_invalidate_from`
   existing but uncalled), or `src/kernels/qsa.cu` if the staged-prefill arm fails. One hypothesis at a
   time; the failing test case is committed before the fix. Re-run f16/q8 controls with every change.
3. E2E verification on the full model — minimal-window policy chosen by the operator (2026-12-28):
   unit tests run "dry" with the live server up; the engine-down window is kept as short as possible
   (~45 min total). One down-window per build: loop all nine modes sequentially with the engine's own
   CLI (`build/bnk run --kv-type X --tokens-file ... --mtp ...` — MTP on, since speculation is where the
   live corruption surfaced), each arm answering the quick battery: the 6 short factual/copy prompts,
   one ~16k-token exact-needle prompt, and the per-round acceptance rate (from the run timings)
   compared to the f16 and f16-rerun arms. A mode is "works" iff battery outputs are coherent,
   needle exact, and acceptance is within ~10 points of f16. The heavier `kv_long.sh` KL/top-1 table
   (2 texts x {8k,32k} x modes) is explicitly deferred: run it later, on demand, only for modes that
   passed smoke, if deeper quality evidence is wanted. Record whatever ran in a small table under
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
  Operator-set budget: keep the down window minimal (~45 min) — the per-mode quick battery loop above,
  not the full kv_long matrix. All arms batched into one window, sequential, GPUs free only while the
  server is stopped; end of window = rebuild + restart serve.sh on the verified mode.
- Binary consistency: everything (controls, E2E arms, reference dumps) runs on binaries built from the
  `kv-modes-qwen4exp` branch in the existing cmake tree; f16 dumps are only comparable within one
  build. Acceptance includes promoting that rebuilt binary to production (the live conf already points
  at `build/bnk`, so promotion = rebuild at the end of the E2E window; run.sh never rebuilds an
  existing binary, rebuild with cmake explicitly).
- Build: existing cmake tree (`cmake --build build`), new target in top-level `CMakeLists.txt` next to
  `test_bnkv`.
- If stage 1 passes everywhere, root-cause moves to the engine-integration regime without changing the
  E2E plan: `kv_xray_capture` per-layer diffs f16-vs-bnkv, `BNK_NO_QSA` / `BNK_BNKV_TAU` /
  `BNK_QSA_NO_GQA` sweeps and 43k `bnk nll` arms (the live-failure depth), with the spec-rewind arm of
  stage 1 extended toward multi-slot windows and park/resume churn.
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
