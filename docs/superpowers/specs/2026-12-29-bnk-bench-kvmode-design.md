# `bnk-bench` — per-mode KV performance matrix in one process (design, 2026-12-29)

## Intent and why

The operator wants, per `--kv-type`, the numbers that decide whether the compact KV
formats earn their keep on qwen4exp: how much KV a real 4-conversation production
setup allocates, how fast a 64k prefill runs, and how fast decode runs at 64k
depth. Doing this with one process per mode restarts the engine 10 times (the
thing the operator explicitly asked to stop). A new standalone binary
**`bnk-bench`** (the llama-bench analogue, operator's naming) builds and tears
down the Engine in one process, mode by mode.

Correctness E2E (the earlier plan's Task 7 battery) is deferred by the operator;
this bench is the next measurement.

## Goals

- One command, one process, one model bring-up; all selected KV types measured back to back.
- Per mode, exactly three production-shaped numbers:
  1. **KV allocation for 4 conversations at 64k depth** — the engine's own
     accounting line (`context N: X KiB of <mode> KV per token (Y GiB when full)`,
     engine.cpp:601-610) at production `--ctx 262144` (covers 4 x 64k = 256k),
     plus the actual free-VRAM delta after load (measured, not formula).
  2. **Prefill speed at 64k** — one 65,536-token prompt, timed prefill.
  3. **Decode speed at depth ~64k** — continue the same session with 4,096
     greedy tokens (MTP production settings); tok/s + draft acceptance.
- Table to stdout and `bench/kv/out-DATE/perf.txt`; non-zero exit if a mode fails
  to load or run (matrix continues to the next mode).

## Non-goals / anti-goals

- No engine/kernel production code changes (the bench only drives the public
  Engine load/run/destroy cycle — engine.cpp's destructor is already complete).
- Not a correctness matrix (that's the deferred battery), not a quality/KL matrix
  (`kv_long.sh` stays).
- No concurrency effects: decode is solo (llama-bench `tg` analogue), stated in
  the table header.
- Anti-goal: a bench environment production never builds — hence full Engine
  rebuild per mode through the same `load()` path, not live in-place switching.

## Constraints

- Both V100s are held by the live serve (31.6/32.4 GiB): the bench needs an
  operator-window (engine down), estimated ~10 min load + ~4-5 min per mode
  (~10 modes incl. f16r => ~50-60 min; `--kv-types` lets the operator shorten it).
- "Load once" semantics: weights are read from disk once and stay in the OS page
  cache; each mode re-stages them into VRAM on Engine rebuild (~1 min). Weights
  are NOT held in VRAM across modes — holding them there would require refactoring
  `model_` ownership out of Engine and would take the bench off the production
  init path.
- Production flags verbatim from the live conf line (ctx 262144, gpus all, park
  24, prefill-chunk 4096, MTP draft 7, slots 4); env pass-through like
  `kv_long.sh` does.

## Approaches considered

- **A (chosen): full Engine rebuild per mode, one process.** Each mode runs the
  real `Engine::load(path, opt_with_kv_mode)` → bench → destructor. Pros: the
  allocation/VRAM numbers are exactly what production computes; zero engine
  changes; failure isolation per mode. Cons: ~1 min weight re-stage per mode.
- B: live kv-mode switch inside one Engine (free/realloc seqs, refresh budget).
  Faster but the memory accounting after re-init is a hand-refreshed path
  production never takes — the measured numbers could differ from real serving.
- C: one process per mode (status quo). Zero new code, but 10 full engine
  starts — what the operator asked to eliminate.

## Design

### Command

New standalone target `bnk-bench` (CMake target beside `bnk`, source
`tools/bnk_bench.cpp`, links `bnk_core`; its own small arg loop over the shared
EngineOptions fields). One shared-code touch: the architecture factory
`make_engine` (bnk_main.cpp:89) moves verbatim into a shared TU (e.g.
`tools/make_engine.cpp` + header) so both binaries build engines identically —
a move, not a behavior change, for `bnk`.

```
bnk-bench --model M.gguf --kv-types f16,f16r,q8,fp8,nvfp4,bnkv,bnkv3,bnko,bnkv6,bnkv5 \
          [--tokens-file 64k.ids] [--prefill 65536] [--decode 4096] \
          [normal engine flags: --ctx --slots --gpus --mtp --draft ...]
```

Flags keep their short names (the `bench-` prefix is redundant in a standalone
binary); `--kv-types` is a comma list (`kv_mode_parse` per entry). Missing values
default as shown.

### Per-mode body (`bench_one_mode`, tools/bnk_bench.cpp)

1. fresh Engine via the existing `load_engine()` helper with `opt.kv_mode = m`;
2. after load: query `cudaMemGetInfo` before/after → measured VRAM footprint;
   the engine banner already prints the per-token/GiB accounting — captured, not re-derived;
3. prefill the 65,536-token file (existing timing print, run-path semantics);
4. decode 4,096 tokens greedy, MTP as configured (existing decode timing +
   acceptance print, the `stats` format the battery already parses);
5. print one table row: `mode  KiB/tok  GiB@262k  VRAMused  prefill tok/s  decode tok/s  accept%`;
6. destroy Engine; short sleep; next mode.

No GPU work between modes; teardown completeness is proven by the next mode's
load fitting the same budget (and by the spike below).

### Corpus

`bench/kv/battery/prefill64k.ids` — deterministic filler generated once with the
model tokenizer (same generator as the needle corpus), exactly 65,536 tokens.

### Verification

- **Spike (throwaway, before implementation):** one process, two kv-types at a
  tiny ctx with the real model while no server runs (or a cheap model if one is
  handy): proves the load→run→destroy→reload cycle is clean (no sticky global
  state; second banner shows the second mode). If the spike fails, the design
  falls back to C with the operator's blessing.
- Implementation test = real matrix in the window; row sanity vs known numbers
  (q8 8.62 KiB/tok, f16 14.25 KiB/tok from the 2026-12-26 engine logs).

## Left to the builder

Exact table formatting; whether VRAM-after-load is `cudaMemGetInfo` delta or
engine budget counters (must say which in the row comment); resume-on-crash is
YAGNI here (rows print as they complete).
