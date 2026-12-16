# SYCL on Arc A770: 256-GRF flash-attention kernels, the 12-vs-18 t/s decode question, and the `--moe-cache` placement (2026-10-01)

> Historical source recovered on 2026-10-10; claims and commands retain their original scope. See the [recovery ledger](../../hindsight-recovery-2026-10-10.md).

Follow-up to `../sycl-oneapi-benchmarks-2026-09-27/` (i915 era) and
`../sycl-oneapi-benchmarks-2026-09-29/` (xe KMD switch). Package under test:
`llama.cpp-sycl-f16-git b12321.5b1eb7c34-1` from `/mnt/mrgr/llama.cpp-sycl-f16-git`
(branch `feature/raudbjorn-fork-arc-tuning`, commits `ea1826a` version bump and `14ad6cf`
256-GRF build flag; not pushed).

**Bottom line**

- **256-GRF flash-attention kernels (`-DGGML_SYCL_FA_LARGE_GRF=ON`, runtime knob
  `GGML_SYCL_FA_LARGE_GRF=1`): no measurable effect on Ornith-1.5-35B-A3B Q4_K_M, on
  either placement tested.** Correctness gate: 0 failures. Perplexity: the difference
  between settings is no larger than the spread between identical runs. Speed: all
  differences are inside the run-to-run noise (about +/-3% on pp512), and where they look
  larger they are explained by run order. The fork's claimed +2.4% pp512 (measured on
  a different model, Ornith IQ2_M) is neither confirmed nor ruled out here. The knob is
  harmless; the demonstrated cost is extra device code in the build.
- **The plain-decode drop from 18.1 t/s (i915, 09-28) to about 12.5 t/s (today) is mostly
  the xe kernel driver, not host contention.** The same binary (`4e7400c3a`) measured
  13.4-13.9 t/s on xe on 09-29. Today's old and new builds decode identically on the
  same host at the same time, so it is not a code regression. A truly quiet host could
  not be obtained (two attempts, 22 real minutes in the second), so the contention share
  is bounded, not isolated: at most about 1 t/s (6-10%).
- **Every `llama-bench` Ornith row in the 09-27 README, and the first A/B below, used
  the default `--moe-cache auto` placement, not the production one.** Production pins
  `--moe-cache off`. That was found late; the GRF A/B was rerun on the production
  placement (section 4).
- **Perplexity on this model is not run-to-run deterministic** (identical runs differ by
  0.007-0.012). Perplexity gaps below about 0.01 are not meaningful.

## State under test

| | 09-27/28 runs (i915) | 10-01 runs |
|---|---|---|
| Fork commit | `bb6908513` (b12275), `4e7400c3a` (b12305) | `5b1eb7c34` (b12321), plus `4e7400c3a` extracted from its package as the "old" build |
| Kernel / KMD | 7.3.0-rc1 tkg, i915 | 7.3.0-rc5 tkg `...-xe`, **xe** (`card0 driver=xe`) |
| Compute runtime | intel-compute-runtime 26.35.39758.10 (stock) | `intel-compute-runtime-git r13063.gbe85a8d685` with the NEO read-only userptr retry (patch 050; the string `RetryUserptrBindReadOnly` is present in `libze_intel_gpu`, `libigdrcl`, `libocloc`) |
| IGC | 2.41.5 | 2.41.10 |
| oneAPI | DLE 2026.1.4-2 (icpx 2026.1.1) | unchanged |
| Copy engine | adapter default | blitter on (`GGML_SYCL_XE_COPY_ENGINE_DEFAULT=0` in `xe-copy-engine.conf`) |
| 256-GRF kernels | not available | compiled in (`GGML_SYCL_FA_LARGE_GRF=ON`), selected at run time |
| Build flags | AOT `acm-g10`, F16, graphs on, oneDNN off, DG2 XMX-gather compiled out | same, plus `-DGGML_SYCL_FA_LARGE_GRF=ON` |
| Placement in the bench | `--moe-cache auto` (default) | `auto` (sections 3, 5) and `off` (section 4, as in production) |
| Host load | about 1-11 | 8-34, see below |

Service drop-ins present on `llama-gpu@Ornith-1.5-35B-Q4_K_M` (file dates 09-29/30): `xe-copy-engine.conf`, `fa-large-grf.conf` (sets
`GGML_SYCL_FA_LARGE_GRF=1`), `10-xe-tune.conf`; the unit's `LLAMA_EXTRA_ARGS` include
`--moe-cache off --load-mode none` (`tuning.conf`).

## Host conditions: the machine was never quiet

All 10-01 runs shared the host with four Hindsight `postgres` backends, each pinned near
one core on long `SELECT`s for hours (`top`: 85-87% each, 76% of CPU idle in total). Load
average sat between about 8 and 34. The cause was not investigated and the processes were not
touched.

Because a "load below 4" gate never opened (it killed the first single-script version of
the benchmark after its 30-minute background allowance), runs were gated on measured
idle CPU above 60%, and the load and idle at the start of every run are recorded. Two
attempts at a genuinely quiet window for the decode check (idle >= 92% **and** load1 < 3
for 3 minutes):

- 20:49-20:54: my loop had no pause between samples, so this was 5.5 minutes, not the
  22 I had stated. Nothing ran. (`raw/decode/quiet-attempt1-5min.log`)
- 20:55-21:17: 22 real minutes, sampled every 3 minutes: load1 9.9-33.9, idle 9-78%.
  The criterion was never met; nothing ran. (`raw/decode/quiet.log`)

The off/on and old/new comparisons are interleaved so both arms see the same
background, but absolute numbers here are lower and noisier than the quiet 09-28 ones.

## 1. Correctness: perplexity and the gate

Build `b12321.5b1eb7c34` with the option on. `test-sycl-turbo-correctness` with
`GGML_SYCL_ENABLE_GRAPH=1 GGML_SYCL_FA_LARGE_GRF=1`: `0 GATE-FAIL, 0 XPASS, 0 xfail,
0 SKIP`; its log shows `256-GRF FA variants compiled: 1` (`raw/gate-8.log`). The gate's
own d=256 flash-attention section (`LLAMA_TEST_FA256=1`) was **not** run: the test file
gates it because "A770 SYCL FA reproducibly hangs at d=256" and a regressed kernel could
wedge the GPU.

Instead: `llama-perplexity` on the same binary, Ornith Q4_K_M, wikitext-2 test file,
`-c 4096 -b 512 -ub 512 --chunks 10 --fit on --fit-target 2048 -fa on -ctk q8_0
-ctv q8_0 -t 12`, graphs on, knob 0 and 1, each twice (service stopped):

| Knob | Run 1 | Run 2 | Spread between identical runs |
|---|---|---|---|
| off (`GGML_SYCL_FA_LARGE_GRF=0`) | 7.6430 +/- 0.14542 | 7.6311 +/- 0.14509 | 0.0119 |
| on (`=1`) | 7.6174 +/- 0.14461 | 7.6246 +/- 0.14487 | 0.0072 |

I had predicted the two settings would match to within 0.005. That was wrong twice over:
the build is not bit-deterministic (identical runs differ by 0.007-0.012, per-chunk
values by up to 1%), so the threshold sat below the noise floor, and the control run
showed it. The gap between settings (0.016 on the means; 0.007-0.026 across pairings)
is no larger than that noise. All four values are far inside the +/-0.145 statistical
error of a 10-chunk estimate. The source of the nondeterminism was not investigated.

Consequence for older results: perplexity gaps below about 0.01 are not meaningful on
this model. The `~/projects/local-models` tuning notes quoted two different KV-type gaps
over time. Their 09-26 text had q8_0 against f16 at +0.04% (0.0032, below the noise) and
turbo4 at +0.41% (0.031, about three times it). The current `tuning.conf` (edited 09-30)
lists q8_0 at 7.6391 against f16 at 7.6118 on a different build (+0.37%, 0.027, two to
three times the noise) and turbo4 V at +0.07% (below it). I have not checked whether
those runs carried the same noise.

## 2. What the 256-GRF option is

From the fork's note `docs/research/sycl-fa-large-grf-2026-09-30.md`: with the CMake
option on, the flash-attention **tile** kernels get a second device image with the 256
register-per-thread file, used at run time when `GGML_SYCL_FA_LARGE_GRF=1` and the launch
has more than one query row (prefill). Decode's vec kernel is not affected. The note's
numbers (pp512 +2.4% at short context, decode flat, nothing at 8k) are for Ornith IQ2_M,
a smaller model that fits the GPU entirely. I found no perplexity or output-equality
check in the note (it reports speed and register spills).

## 3. Speed A/B on the default `--moe-cache auto` placement (not production)

`llama-bench` of the installed package (`/usr/bin`), Ornith-1.5-35B-A3B Q4_K_M,
`-fitt 1024 -fitc 32768 -ctk q8_0 -ctv q8_0 -fa 1 -t 12 -p 128,512 -n 64 -d 0,8192
-r 5`, graphs on, blitter on, run order off, on, off, on after a throwaway warm-up
(`raw/grfbench/`, runner `run2.sh`). Values are mean +/- standard deviation over five
repetitions, t/s.

| Test (t/s) | off 1 | on 1 | off 2 | on 2 | on vs off, means |
|---|---|---|---|---|---|
| pp128 | 113.21 +/- 5.05 | 107.53 +/- 4.57 | 107.69 +/- 4.57 | 110.75 +/- 6.58 | -1.2% |
| pp512 | 254.88 +/- 4.37 | 256.24 +/- 5.91 | 255.30 +/- 8.18 | **193.76 +/- 24.58** | +0.5% (on 1 only) |
| tg64 | 12.09 +/- 0.33 | 12.39 +/- 0.58 | 12.01 +/- 0.24 | **3.56 +/- 0.77** | +2.8% (on 1 only) |
| pp128 @ d8192 | 91.41 +/- 2.76 | 88.91 +/- 4.05 | 91.11 +/- 3.98 | 86.65 +/- 11.62 | -3.8% |
| pp512 @ d8192 | 213.23 +/- 1.78 | 212.52 +/- 1.30 | 215.89 +/- 5.59 | 211.24 +/- 2.04 | -1.2% |
| tg64 @ d8192 | 11.54 +/- 0.64 | 11.53 +/- 0.18 | 11.36 +/- 0.34 | 11.72 +/- 0.32 | +1.5% |

Bold cells in the on 2 column are contaminated: that run started at load 13 and ended
at load 17.5, the collapse is confined to its depth-0 tests, and its 8k tests recovered.
Those two cells are excluded from the on-versus-off column. Including them would show
-12% on pp512 and -34% on tg64.

Conditions per run:

| Run | start | load1 | CPU idle |
|---|---|---|---|
| off1 | 15:28:49 | 9.44 | 82% |
| on1 | 15:32:47 | 16.22 | 73% |
| off2 | 15:36:54 | 13.04 | 81% |
| on2 | 15:40:51 | 13.01 | 79% |

Reading: tie everywhere. pp512 and pp128 differ by less than the spread between the
runs of one setting; at 8k depth the three tests are within 1-4%. This placement streams
about half the routed experts over the copy path, so prefill time is partly copy-bound
and may hide a small attention-kernel gain, which is why section 4 exists.

## 4. Speed A/B on the production placement (`--moe-cache off`)

Same command plus `--moe-cache off`, as the service pins it, and the same run order
(`raw/grfbench-moeoff/`, runner `run.sh`, 21:19-21:33, load 14-21):

| Test (t/s) | off 1 | on 1 | off 2 | on 2 | on vs off, means |
|---|---|---|---|---|---|
| pp128 | 165.79 +/- 6.36 | 169.68 +/- 5.76 | 164.68 +/- 7.92 | 161.85 +/- 3.12 | +0.3% |
| pp512 | 357.20 +/- 10.06 | 353.81 +/- 8.09 | 347.61 +/- 17.26 | 371.89 +/- 9.85 | +3.0% |
| tg64 | 44.04 +/- 1.21 | 45.17 +/- 2.28 | 44.48 +/- 3.23 | **40.06 +/- 10.08** | +2.1% (on 1 only) |
| pp128 @ d8192 | 125.11 +/- 2.72 | 129.18 +/- 6.26 | 125.64 +/- 6.76 | 125.97 +/- 4.38 | +1.8% |
| pp512 @ d8192 | 286.02 +/- 5.92 | 289.95 +/- 4.15 | 293.43 +/- 8.34 | 297.73 +/- 5.12 | +1.4% |
| tg64 @ d8192 | 35.72 +/- 0.94 | 37.92 +/- 0.38 | 39.55 +/- 1.74 | 39.48 +/- 1.49 | +2.8% |

Conditions per run:

| Run | start | load1 | CPU idle |
|---|---|---|---|
| off1 | 21:19:58 | 17.58 | 62% |
| on1 | 21:23:12 | 14.41 | 70% |
| off2 | 21:26:24 | 14.47 | 71% |
| on2 | 21:29:32 | 15.20 | 71% |
| dec-new | 21:32:41 | 21.28 | 29% |
| dec-old | 21:33:06 | 19.73 | 72% |

- **pp512 at depth 0:** 357.2 and 347.6 with the knob off, 353.8 and 371.9 on. The off
  pair differ from each other by 2.7%, the same size as the +3.0% on-versus-off mean,
  and the sequence is not monotonic. Not distinguishable.
- **pp128, pp128 @8k:** ties.
- **pp512 @8k and tg64 @8k (+1.4% and +2.8%):** read these with the run order in mind.
  The four values climb in slot order (pp512 @8k: 286.0, 290.0, 293.4, 297.7; tg64 @8k:
  35.7, 37.9, 39.6, 39.5) regardless of the knob. In an off, on, off, on order a steady
  upward trend of s per slot biases the on-minus-off mean by +s; here s is about 3.9 t/s
  for pp512 @8k, which equals the observed +4.1 t/s (+1.4%). The apparent gain is as
  large as the drift. An off, on, on, off order would have cancelled it; I did not use it.
- **tg64 (-3.7%):** run on 2 was hit by a load burst at its end (+/-10.08, idle 17%);
  without it the on-versus-off figure is +2.1%, inside the noise. Decode is expected to
  be flat, since the option only touches the prefill tile kernels.

Conclusion: no GRF effect is distinguishable on the production placement either.
A real +2% on pp512 would not have been resolved here: single-run means vary by about
+/-3% and the order is confounded.

## 5. Plain decode: what explains 12 t/s against 18 t/s

**Question:** the earlier `llama-bench` rounds (09-28, i915, quiet) gave tg64 = 18.1 t/s
for build `4e7400c3a`; the same benchmark now gives about 12.5. Is that contention?

**Same host, same time, old build against new build** (`-p 0 -n 64`, default
`--moe-cache auto`, graphs on, five repetitions; depth-8192 rows use three). The old
build is `4e7400c3a`, extracted from its own package and run through `LD_LIBRARY_PATH`;
the new one is the installed `5b1eb7c34` with the production environment. "Injected"
rows add busy loops (`while :; do :; done`, one core each) on top of the host's
existing load (`raw/decode/`, `matrix.sh`):

| Run | build | injected busy cores | depth | tg (t/s) | start load1 | start idle |
|---|---|---|---|---|---|---|
| A-new1 | new | 0 | 0 | 12.48 +/- 0.55 | 8.81 | 77% |
| A-old1 | old | 0 | 0 | 12.43 +/- 0.17 | 13.65 | 79% |
| A-new2 | new | 0 | 0 | 12.50 +/- 0.13 | 16.41 | 78% |
| A-old2 | old | 0 | 0 | 12.61 +/- 0.48 | 15.10 | 76% |
| A-new3 | new | 0 | 0 (drift repeat) | 12.67 +/- 0.40 | 27.20 | 74% |
| B-new-inj4 | new | +4 | 0 | 12.04 +/- 0.29 | 16.79 | 61% |
| B-old-inj4 | old | +4 | 0 | 10.58 +/- 1.01 | 17.13 | 61% |
| C-new-inj10 | new | +10 | 0 | 3.64 +/- 1.54 | 23.25 | 2% |
| D-new-d8k | new | 0 | 8192 | 11.46 +/- 0.25 | 21.80 | 76% |
| D-old-d8k | old | 0 | 8192 | 11.71 +/- 0.09 | 22.22 | 78% |

- Old and new builds are the same speed: 12.43/12.61 against 12.48/12.50/12.67. No code
  regression, and the order of runs shows no drift worth mentioning (new 3 is within 2% of new 1).
- Four extra CPU-only cores cost the new build 4% and the old one 15% (that old run has
  +/-1.0 spread and one sample; I have no explanation for the difference). Ten extra
  cores collapse decode to 3.6 t/s, which is the same collapse seen in earlier
  contaminated runs (4-5 t/s). Decode here is therefore sensitive to heavy CPU
  oversubscription (the 12 benchmark threads plus 4 postgres plus 10 busy loops is more
  threads than the CPU has) but only mildly to a few extra cores.
- The injected load is pure ALU work. It does not generate the memory traffic that
  postgres scans do, so this test cannot rule out host memory-bandwidth contention.

**Where the 18 -> 12.5 gap comes from.** Tg64 at depth 0, `--moe-cache auto`, build
`4e7400c3a` in every row:

| Date | Driver / runtime | Host | tg64 (t/s) | Source |
|---|---|---|---|---|
| 09-28 | i915, stock NEO | quiet (load about 1) | 18.13 +/- 0.15 (r2); 18.12 +/- 0.05 (r1) | `../sycl-oneapi-benchmarks-2026-09-27/` |
| 09-29 | xe, stock NEO, blitter default | not stated in the write-up | 13.85 +/- 0.14 (r1), 13.38 +/- 0.17 (r2) | `../sycl-oneapi-benchmarks-2026-09-29/` |
| 10-01 | xe, NEO patch 050, blitter on | load 9-17, postgres x4 | 12.43 +/- 0.17, 12.61 +/- 0.48 | this run, `A-old1`, `A-old2` |

The 09-29 write-up attributes the xe cost to the copy path: with the default placement
the scheduler uploads individual expert tensors (0.4-2 MB each, hundreds per token), and
per-copy cost is higher on xe. By these numbers about three quarters to five sixths of
the 5.6 t/s drop (4.3-4.8 t/s of 5.6) was already present on xe before today, and the
remaining 0.8-1.4 t/s (6-10%) appeared between 09-29 and today. That remainder could be
host load, but the NEO patch, other package updates and the load changed together, so I
did not isolate it.

**Production placement** (section 4 setup, `--moe-cache off`, `-p 0 -n 64 -d 0`, r5):
new build 43.24 +/- 0.71 t/s, old build 45.75 +/- 3.48 t/s. Both are around 43-46 t/s on random
tokens, so there is no regression there either (the old-build run has +/-3.5 spread).
There is no i915 number for this placement. The 09-29 write-up gives xe with the copy
engine off at 47.55 +/- 0.42 t/s (tg64; host load not stated) and about 32.5 t/s for real text. Through the
live service today, two 220-token generations decoded at 33.5 and 42.2 t/s; that
figure includes n-gram speculation and is not comparable with llama-bench's plain
decode.

## Corrections to what I reported earlier in this session

1. **Perplexity threshold (section 1):** my 0.005 pass/fail line was below the run-to-run
   noise, and I stated an expectation of identical output that could not hold.
2. **First speed A/B (section 3):** it used the `auto` placement, which production does
   not. I copied the earlier benchmark invocation without checking `--moe-cache`; the
   09-29 write-up exposed it.
3. **The 09-27 README's Method line** calls its benchmark the "production Ornith config".
   All its Ornith rows used `auto` placement. A note was added there.
4. **My working hypothesis that contention explained 12 against 18 t/s** was largely
   wrong; the xe driver explains most of it (section 5).
5. **First quiet-window attempt** waited 5.5 minutes, not 22, because of a missing sleep.
6. **`ps -o pcpu` is a lifetime average.** A log column derived from it showed the same
   "272%" for every sample and is not instantaneous load; it is not used above.

## Not claimed

- No measurement on a quiet host. The contention share of the decode gap is bounded
  (at most 6-10% of 12.5 t/s), not measured.
- No effect of the 256-GRF kernels smaller than about 3% can be resolved here, and the
  fork's +2.4% is for another model and a fully GPU-resident placement.
- The perplexity test covers 512-token batches (prefill kernels). Decode kernels, other
  head dimensions, other KV types (turbo) and other models were not checked, and the
  gate's d=256 flash-attention section was deliberately not run.
- The nondeterminism source of perplexity (and of the `auto` placement's varying expert
  cache size, 9.5-10.3 GB across runs) was not investigated.
- The injected load is CPU-only; memory-bandwidth contention from `postgres` is untested.
- The comparison against i915 is by reference to the 09-27/09-29 write-ups, not
  re-measured; no reboot to i915 was done.
- The old build ran through `LD_LIBRARY_PATH` from its extracted package; both builds
  used the same system driver stack.

## Files

- `raw/grf-ppl/`: perplexity logs and scripts (`ppl-grf{0,1}{,-repeat}.log`).
- `raw/grfbench/`: section 3, `<run>/bench.md` and `bench.err`, `run2.sh`,
  `phase1.log`, `phase2.log` (conditions at each run's start and end).
- `raw/grfbench-moeoff/`: section 4 and the production-placement decode check,
  `run.sh`, `run.log`.
- `raw/decode/`: section 5, `matrix.sh`/`matrix.log`, `quiet.sh`/`quiet.log` and the
  invalid first attempt `quiet-attempt1-5min.log`.
- `raw/gate-7.log` (default-flag build), `raw/gate-8.log` (GRF build, knob on),
  `raw/0001-sycl-no-xmx-gather-for-dg2-aot.patch` (compiled-out DG2 XMX kernels, from the
  b12305 build onward).
- The extracted old build (`/mnt/nvme1/oneapi-ab/decode/old-4e7400c3a`, 531 MB) is not
  copied; it is reproducible by unpacking the `b12305` package artifact
  (`/mnt/nvme1/llama-sycl-build/artifacts/llama.cpp-sycl-f16-git-b12305.4e7400c3a-1-x86_64.pkg.tar.zst`).
