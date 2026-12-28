# qwen4exp KV-cache modes: tests + fixes — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Prove which of the nine `--kv-type` K/V modes work on the qwen4exp engine (Qwen3.8-Flash-Next, 2xV100), fix what is broken (bnkv family produces corrupt generation in production), and leave a permanent test + smoke tool behind.

**Architecture:** A new kernel-level test binary (`tests/test_qwen4_kv.cu`) drives the engine's exact per-layer KV call sequence (`attn_prep`/`attn_prep_bnkv` + `bnkv_store_kv` + `bnkv_sparse_decode`, staged prefill included) at the model's real shapes against an FP32 reference, including the MTP speculate→rewind→re-store sequence. Fixes land in `src/engine`/`src/kernels` behind failing tests. Final proof: one ~45-minute engine-down window with a per-mode `bnk run` battery, then promotion of the rebuilt binary to the live serve.

**Tech stack:** C++17/CUDA (sm_70 V100), existing cmake tree, `bnk_core` static lib, python3 (toks tokenizer via `tools/gguf_tokenizer_json.py` + serve tokenizer), bash.

**Spec:** `docs/superpowers/specs/2026-12-28-qwen4exp-kv-modes-design.md` (read it first; it owns thresholds, geometry, and the operator's minimal-downtime decision).

**Branch:** all commits on new local branch `kv-modes-qwen4exp` off current `master` (HEAD `a7544de`). Work in place in `~/projects/bnk` (no worktree — production conf points at `build/bnk` and the tree is the consolidated checkout).

## Global Constraints

- Model geometry for all test shapes: D=256, H=24, Hkv=2, n_rot=64, QSA block ratio=4, decode T in {1,5,8}; MTP active means decode windows up to 8 rows.
- Kernel test VRAM budget ≤ 1 GiB so it runs while the live serve.sh config holds both V100s; never stop the server from any task before Task 7.
- Unit gates: f16 rel-L2 < 1e-3; q8 < 0.05; fp8 < 0.10; nvfp4 < 0.20; PR-DREA (bnkv/bnkv3/bnko) rel-L2 < 0.003 and cos > 0.999; E8 zero-host (bnkv6/bnkv5) at their format SNR floor (calibrate on the first passing run, record the number in the test's header).
- One hypothesis at a time for fixes; commit the failing test before its fix; f16/q8 controls must stay green on every rebuild.
- Never read/scanned weight files; only GGUF headers (already parsed). Build with `cmake --build build` (run.sh never rebuilds an existing binary).
- Operator's session is served by this engine: Tasks 1-6 must never take the server down. Task 7 is an operator-coordinated window.

## Review Focus

Failure modes the tests must pin that a reviewer won't see from task titles:

1. **Partial-commit rewind with bnkv KV**: after a speculative T-row window is partially rejected, re-storing different tokens at the same positions must not surface stale LRU-cache entries or stale mean mu — `bnkv_cache_invalidate_from` exists but has **no call site**, and `Engine::enqueue_commit` skips attention layers (`if (c.is_attn(phys_[s])) continue;`). Pinned by Task 3.
2. **Pre-warmup mean pollution**: `kBnkvMeanWarmup = 512` freezes mu from stored rows; rows from a window that is later rolled back must not leak into mu. Pinned by Task 3 (second case).
3. **Tiled staged prefill**: crossing `kQsaBnkvStageToks = 32768` switches prefill attention to `qsa_attention_prefill_staged` reading host archive/staged tiles — a different reader than decode. Pinned by Task 5.
4. **bnkv5 qh plane sizing**: `bnkv_mode_vqh_row_bytes` returns 5*D/32 (324 pseudo-mode) while the `BnkvLayerBuf` comment claims 7*D/32 — an undersized `v_qh` is a corruption candidate. Pinned by Task 5.
5. **Partial RoPE (n_rot=64) in RoPE-safe DiagBW / E8 modes**: kernels claim "any GQA ratio, D=256"; Flash-Next differs from the verified Qwen4 in GQA 12 and n_rot 64. Pinned by Task 2's bisection arms.

---

### Task 1: Test harness skeleton + kvq control arms (f16/q8/fp8/nvfp4)

**Files:**
- Create: `tests/test_qwen4_kv.cu`
- Modify: `CMakeLists.txt` (add `test_qwen4_kv` target beside `test_bnkv`, links `bnk_core`, CUDA flags like test_bnkv)

**Interfaces:**
- Consumes: `attn_prep(...)` (kernels/ops.h — stores K/V rows via `kv_store<M>` in `kv_mode()`), `qsa_attention(const float *q, const half *kc, const half *vc, const float *qfull_gate, const int32_t *sel, const int32_t *n_sel, float *out, int T, const QsaShape &sh, const int *pos0, float scale, float *scratch, cudaStream_t s)` (kernels/qsa.h), DevBuf from the includes tests/test_bnkv.cu uses, `kv_mode` setter used by tests (the global set via `kv_mode_parse`/`opt` — expose through the existing process-wide setter; if none is public, add `void kv_mode_set(int)` to ops.h and set it in main).
- Produces: `test_qwen4_kv` binary; a `case_result` printing convention: `[OK]/[FAIL] <case> mode=<kv-type> relL2=<x> cos=<y> gate=<g>` and process exit 0 iff all executed cases pass. Task 2/3/5 append cases to this same file.

- [ ] **Step 1: Write the skeleton** — `main()` that takes an optional filter arg (`--filter <substr>`), allocates synthetic inputs: q `[T][H][2D]` interleaved q|gate (as the engine's qfull), k/v `[T][Hkv][D]` FP32, unit-scale + `i%37==0` outlier mix like `tests/test_kvq.cu:110`; a `sel` generator: deterministic — blocks chosen as `{ (i*37+hash(seed)) % nblocks }` sorted, count = top_blocks, `n_sel` per query row, plus tail semantics via `has_tail` where relevant; an in-kernel FP32 reference sparse attention over the same *exact* k/v (one warp per (t,h), online softmax, mirroring `qsa_attn_prefill_k` semantics including causal tail).
- [ ] **Step 2: Add the four kvq control cases** at n_kv = 4096, T=1 and T=5: store rows through `attn_prep` with `kv_mode_set` f16/q8/fp8/nvfp4, attention through `qsa_attention`, compare vs reference with gates from Global Constraints. f16 doubles as the reference-consistency control.
- [ ] **Step 3: Build + run** — `cmake --build build --target test_qwen4_kv && ./build/test_qwen4_kv` (safe with live server: ≤1 GiB). Expected: all four kvq cases `[OK]`; if f16 fails, the harness (sel/tail/gate layout) is wrong — fix the harness, not the engine.
- [ ] **Step 4: Commit** — `git add tests/test_qwen4_kv.cu CMakeLists.txt && git commit -m "tests: qwen4exp KV-mode harness + kvq control arms"`.

### Task 2: bnkv-family decode arms at Flash-Next shapes (no speculation) + bisection

**Files:**
- Modify: `tests/test_qwen4_kv.cu`

**Interfaces:**
- Consumes: Task 1 harness. `bnkv_scratch_bytes/bnkv_scratch_bind`, `bnkv_layer_reset`, `bnkv_freeze_from_f32(q,k,v,lb,H,Hkv,D,beg,end,s,...,n_rot)`, `bnkv_freeze_mean_and_repack(lb,Hkv,D,mean_beg,mean_end,repack_end,s)`, `bnkv_store_kv(k,v,lb,T,Hkv,D,nullptr,pos0_val,s)`, `bnkv_sparse_decode(q,lb,gate,sel,n_sel,out,T,H,Hkv,D,ratio,top_blocks,has_tail,nullptr,pos0_val,scale,sc,s,BnkvBias{nullptr,0,false,0,true})` (exact signatures in src/kernels/bnkv.h:253-308; `interleaved_gate=true` matches the engine's qfull layout), `BnkvLayerBuf` wiring exactly as `src/engine/engine.cpp:730-920` allocates it (k_q4/v_q4/qh/sc/cache/mu/tag/stamp planes; host planes via cudaMallocHost for non-zero-host modes, `bnkv_bind_ultra_ptrs` for ULTRA).
- Produces: case names `sparse-<mode>-n<ctx>-T<t>` for Task 3's diffing.

- [ ] **Step 1: Add a `BnkvHarness` builder** that sizes + allocates a `BnkvLayerBuf` for mode ∈ {bnkv,bnkv3,bnko,bnkv6,bnkv5} at ctx {1024, 8192, 65536} with the engine's plane math (`bnkv_mode_*_row_bytes`, `bnkv_mode_cache_cap`), including the ULTRA cold-cache sub-slicing — cross-check total bytes vs `engine.cpp:286-292`'s cell formula so the test allocation equals the engine's.
- [ ] **Step 2: Add cases** — for each mode: prefill store rows [0,N) via `bnkv_freeze_from_f32` (chunk0) + `bnkv_store_kv`, freeze mean at N>=512, then `bnkv_sparse_decode` at pos0=N for T=1 and T=5 vs the Task-1 reference (reference must use the *same* synthetic sel); N ∈ {1024, 8192}; 65536 for {bnkv, bnkv6}. Bisection variants as separate cases: `nrot=256` (full rotation) vs 64, Hkv=3 (ratio 8) vs 2, has_tail on/off.
- [ ] **Step 3: Run** — `./build/test_qwen4_kv --filter sparse-`. Expected: PR-DREA modes vs gate 0.003, E8 modes: record measured relL2, set the header constant to ~1.3x the best observed (that's the format floor), re-run, all `[OK]` or documented `[FAIL]`. Any FAIL at nrot=64 passing at nrot=256 → note it in the commit message; Task 4's fix scope may widen.
- [ ] **Step 4: Commit** — `git commit -am "tests: bnkv-family sparse-decode arms at qwen4exp shapes + bisection"`.

### Task 3: Speculation rewind repro (the failing test)

**Files:**
- Modify: `tests/test_qwen4_kv.cu`

**Interfaces:**
- Consumes: Task 2's BnkvHarness.
- Produces: cases `rewind-<mode>-...` that define the fix's acceptance; Task 4's fix must turn exactly these green.

- [ ] **Step 1: Add the rewind case** — for each of the 5 bnkv modes, N=2048: store clean prefix [0,1600); store a speculative window T=8 at pos 1600 (tokens B); `bnkv_cache_invalidate_from(lb, Hkv, 1604, s)` **as the reference-intended semantics**, then store different tokens C over positions 1604..1607 (the committed prefix keeps rows B[0..3] at 1600..1603, C replaces the tail); decode at pos0=1608 and compare vs a *no-speculation* run that stored prefix+C directly. The buggy path *omits* the invalidate call (what the engine does today): add a second case per mode `rewind-<mode>-enginepath` that skips invalidate — this one is the failing test mirroring production.
- [ ] **Step 2: Add the mean-pollution case** — `mean-<mode>-spec`: prefix of 480 rows, speculative window T=8 spanning positions 480..487 (crossing kBnkvMeanWarmup=512? no: force freeze at 512 *after* storing rejectable rows, then rewind), reject to 484, store C rows, freeze mean, decode — compare vs no-speculation control. Gate: PR-DREA 0.003 / E8 floor.
- [ ] **Step 3: Run; capture failures** — `./build/test_qwen4_kv --filter rewind-`. Expected: `*-enginepath` cases FAIL with large relL2 (the production corruption reproduces) OR pass — if they pass at kernel level, that result is itself the finding: the root cause lives engine-side (multi-slot windows, `enqueue_commit` interaction, or prefill), and Task 4 pivots to the engine-level A/B arms from the spec (kv_xray per-layer diffs, 43k `bnk nll` compare) *before* any fix. Record which happened in the commit message.
- [ ] **Step 4: Commit the failing test** — `git commit -am "tests: MTP speculate/rewind/re-store repro for bnkv KV cache (expected FAIL: enginepath arms)"`.

### Task 4: Root-cause fix for the rewind/commit path

**Files:**
- Modify: `src/engine/engine.cpp` (call sites: after any window rewind/partial commit — `enqueue_commit`, `Generator` reject path, fork/park paths in `park.cpp` where attn rows are truncated)
- Modify possibly: `src/kernels/bnkv.cu` (mean accumulation must exclude uncommitted rows — find where the running mu is fed during `bnkv_store_kv`)
- Test: `tests/test_qwen4_kv.cu` (from Task 3)

**Interfaces:**
- Consumes: `bnkv_cache_invalidate_from(const BnkvLayerBuf&, int Hkv, int from_pos, cudaStream_t)` (bnkv.h:259).
- Produces: engine invariant: after a partial commit, no bnkv cache entry, stamp, or mu reflects any row at/after the new committed end. `rewind-<mode>-enginepath` and `mean-<mode>-spec` green.

- [ ] **Step 1: Confirm the failing test is still the target** (Task 3 outcome), form one written hypothesis (first candidate: missing `bnkv_cache_invalidate_from` on rewind — `enqueue_commit` skips `is_attn` layers; second: mu freeze fed by rejectable rows).
- [ ] **Step 2: Implement the minimal fix** for that hypothesis only: call `bnkv_cache_invalidate_from(q->bnkv[s], c.n_head_kv, new_committed_pos, st_)` for every `states_` slot with `c.is_attn(phys_[s])` at each point where a Seq's position is rewound or a window is truncated (grep for where `Seq::pos` shrinks / `pending_T` is dropped; also `bnkv_cache_reset` sites in park.cpp for fork paths). If the mu path is the cause instead, gate mean accumulation on committed rows in bnkv.cu.
- [ ] **Step 3: Rebuild + full test binary green** — `cmake --build build && ./build/test_qwen4_kv`; ALL tasks 1-3 cases `[OK]`, no control regression.
- [ ] **Step 4: If (and only if) Task 3 showed kernel-level passes**, do the engine-level pivot first (kv_xray f16-vs-bnkv diff at 43k depth via `bnk nll` arms while GPUs are free — needs a brief server stop ONLY with operator OK; otherwise defer this step to Task 7's window and stop here without a fix).
- [ ] **Step 5: Commit** — `git commit -am "engine: invalidate bnkv KV cache state across speculative rewrites (fixes qwen4exp bnkv corruption)"` (adjust message to the actual root cause).

### Task 5: Staged prefill crossing + bnkv5 plane sizing

**Files:**
- Modify: `tests/test_qwen4_kv.cu`

**Interfaces:**
- Consumes: `qsa_attention_prefill_staged(...)` (qsa.h/qsa.cu:1545), `bnkv_dequant_to_f16`, `bnkv_prefill_pin_salient`; Task 2 BnkvHarness.
- Produces: cases `pf-stage-*`, `planes-bnkv5`.

- [ ] **Step 1: Add `pf-stage-bnkv/bnkv3/bnkv6`** — N=40960 (> kQsaBnkvStageToks=32768) synthetic prefill store following prefill.cpp:381-405 (freeze_from_f32 chunk0, store, freeze mean, pin_salient), then attention over the full context via `qsa_attention_prefill_staged` + vs reference at a probe row near the end. VRAM: stage tiles only (≤512 MiB).
- [ ] **Step 2: Add `planes-bnkv5`** — assert `bnkv_mode_kqh_row_bytes(6,4,256)*ctx` and `vqh` allocations match what engine.cpp computes; fill v_qh with a pattern, `bnkv_dequant_to_f16` roundtrip, verify no overwrite of the next plane (guard bytes).
- [ ] **Step 3: Run + fix harness sizing math if the guard trips** (engine-side fix would go through its own hypothesis cycle in Task 4 style, recorded as a separate commit).
- [ ] **Step 4: Commit** — `git commit -am "tests: staged-prefill crossing and bnkv5 plane-sizing arms"`.

### Task 6: Per-mode battery harness + live smoke tool

**Files:**
- Create: `bench/kv/kv_battery.sh`
- Create: `~/models/tools/bnk_kv_smoke.py` (lives in ~/models repo; commit there separately if that dir is a git repo)
- Create: `bench/kv/battery/` token files: `battery.txt` (6 short prompts + ~16k-token needle prompt, token ids space-separated, produced once with the model's tokenizer via `tools/gguf_tokenizer_json.py` + a 10-line python using the same tokenizer the serve uses)

**Interfaces:**
- Produces: `kv_battery.sh MODEL [--types "f16 f16r q8 fp8 nvfp4 bnkv bnkv3 bnko bnkv6 bnkv5"] [--mtp PATH]` → one `bnk run` process per mode over the battery file set, parsing tokens/round + acceptance from run output into a table line `mode  tok/round  accepted%  verdict`, verdict = grep of fixed expected substrings in the decoded answers (needle code, "4", "Paris", "366", "H2O"/"H₂O", "HELLO WORLD 12345") + acceptance within 10 points of the f16r arm; writes `bench/kv/out-$(date +%F)/table.txt`. Non-zero exit if any coherence check fails (mode marked BROKEN, table still written).
- Produces: `bnk_kv_smoke.py [--base http://127.0.0.1:8181]` → the same 6 questions + 43k needle via the OpenAI API against a *running* server (today's manual procedure, productized), reading acceptance/tps from the `timings` field, PASS/FAIL per check.

- [ ] **Step 1: Build the token corpus** (one-time, tokenizer from the GGUF): 6 short prompts + needle prompt padded to ~16k tokens with the same filler text used on 2026-12-26; save under `bench/kv/battery/`.
- [ ] **Step 2: Write `kv_battery.sh`** (structure mirrors `bench/kv/kv_long.sh`: per-type loop, env pass-through, idempotent resume via existing logs).
- [ ] **Step 3: Write `bnk_kv_smoke.py`** — no args beyond base URL + model name defaults; exit 0 only if all checks pass; ~60 s runtime.
- [ ] **Step 4: Dry-validate offline** — `bash -n kv_battery.sh`, `python3 -m py_compile`; battery decoding checks validated against the *existing* engine log lines from 2026-12-26 (the BROKEN bnkv outputs and the good q8 outputs) by running the checker logic on captured text (no GPU needed).
- [ ] **Step 5: Commit both** (bnk repo + ~/models if tracked).

### Task 7: Engine-down E2E window + promotion (OPERATOR-GATED, controller-run)

**Files:**
- Create: `bench/kv/2026-12-XX-qwen4exp-kv-modes.md` (results table)
- Modify: `docs/BNKV.md` (qwen4exp/Flash-Next status line), `~/models/bnk-qwen38-flash-next-gsqiq3s-262k.conf` (KV line to the verified mode; keep the "do not enable broken modes" note updated)

- [ ] **Step 1: Get operator's explicit go for ~45 min of downtime** (this session's model goes down; use the detached-restart pattern from the session notes).
- [ ] **Step 2: Rebuild** `cmake --build build` from branch HEAD; `serve.sh stop`.
- [ ] **Step 3: Run** `bench/kv/kv_battery.sh` (all nine modes, MTP on, same flags as the live conf's engine line); on the first mode that hangs/crashes, record and continue to the next.
- [ ] **Step 4: Write the results table** (mode / tok-per-round / acceptance / verdict vs f16/f16r); any mode whose kernel tests passed but E2E is BROKEN gets a bug note appended to the spec.
- [ ] **Step 5: Restart the live server on the best verified mode** (q8 today; bnkv* only if E2E green), `serve.sh start`, then `bnk_kv_smoke.py` against it — must PASS end to end.
- [ ] **Step 6: Update docs + conf, commit; merge `kv-modes-qwen4exp` into master** (docs/BNKV.md, spec addendum with final numbers, conf comment).

---

## Self-review notes (2026-12-28)

- Spec coverage: goals 1-5 → Tasks 1-2 (harness+matrix), 3-4 (fix), 5 (prefill/sizing), 6-7 (E2E/smoke/docs/promotion); non-goals respected (no upstream PR, no perf tuning, other engines untouched).
- Review Focus lines 1-5 pinned by Tasks 3, 3, 5, 5, 2 respectively.
- Task 4 Step 4 / Task 3 Step 3 are the pivot branches; the plan does not pretend the root cause is known — it fixes the test surface that decides the branch.
