Your campaign confirms the overall picture: no single SYCL setting gives a big jump, and keeping the whole MoE in VRAM is the real lever. It also overturns three specifics in my report, and one of those is my mistake.

> Historical source recovered on 2026-10-10; claims and commands retain their original scope. See the [recovery ledger](../../../../hindsight-recovery-2026-10-10.md). This source can contain superseded or incorrect advice; read the later [matrix audit](../matrix-comparison.md) before acting.

## FAIL My mistake: I had the MKL flash-attention result backwards

Your summary in the prompt said d=128 models gain "+30-63% with MKL on." Your tables show the reverse, and I repeated the summary without checking it against them.

| Model | MKL on | MKL off (your `MKLFA0` arm) |
|---|---|---|
| Llama-8B (d=128), pp at 8k depth | 219.3 | **344.0 (+57%)** |
| Llama-8B, clean run at 32k | 63.5 | **103.7** |
| Ornith (d=256), pp at 8k depth | **307.8** | 235.0 (-24%) |
| Ornith, clean run at 32k | **208** | 118 |

The MKL route, which is on by default, is correct for Ornith. It slows prefill at depth by about 35-40% for every d=128 model. My line "Mistral-7B is d=128, expect the MKL win" was wrong: Mistral-7B should run with MKL off. Check that `issues/01` states the direction this way before you file it.

## REPEAT My report vs. your campaign

| Report item | Your data | Verdict |
|---|---|---|
| Level Zero v2 adapter, +5-15% | Not tested. Your immediate-command-list arm (`ILCL`) is a different setting. | GREEN Still open, top priority |
| `-ub 1024/2048`, +30-60% prefill | -1.3% / -4.1% prefill at 8k | WARNING Your test couldn't show a gain: a 512-token prompt never fills a batch larger than 512. The -3.9% decode at 8k is the bigger compute buffer taking VRAM. |
| Turning off VMM fixes the crash | Speed cost measured (<=3% prefill at depth, decode flat). Crash not retested. | GREEN Open, and now known to be cheap |
| Host-pinned memory | Turning it off costs 7.6% decode, so it's already on | PASS Done |
| Check the GPU holds its boost clock | Pinning at 2400 MHz = default | PASS Done, drop |
| Manual expert placement vs `--fit` | Not tested | YELLOW Open |
| Real text is slower because of expert routing and offload | Your own numbers disagree with each other (below) | UNKNOWN Resolve first |
| Vulkan for MoE | Not tested. Your SYCL 8B (62.1 t/s) already beats the best public A770 Vulkan result (53.6). | YELLOW Open, lower expected payoff |
| xe vs i915 | Not tested | YELLOW Open |
| Turn speculation off for chat | ngram-mod costs 6.2% at your production temperature (0.6) | PASS Agree, apply |
| Q8_0 is 4-5x slower than it should be (seen on B70) | Ornith Q8_0 decode (28.5) scales with file size vs Q4_K_M (~49) | - Not reproduced, but Q8_0 is mostly in host RAM, so this doesn't test the GPU kernel |

## UNKNOWN Two contradictions in your own data, worth settling first

1. **Which real-text decode number is right?**
   - Finding 1 measures 34.9-38.8 t/s with `llama-completion` and says the benchmark overstates real decode "by about a third".
   - Finding 7, using llama-server on 10 varied prompts, gets 45.4 t/s at temperature 0 and 45.3 at 0.6, with only 0.4 t/s spread.
   - If 45.4 is right, the benchmark (49.7) overstates real text by about 9%, not 33%. Then my routing explanation is mostly chasing a measurement artifact.
   - I'd trust the server number: the two temperatures agreeing means sampling cost isn't the difference. What would change my mind: `llama-completion` with the exact service flags reproducing ~37 t/s.
2. **The `-fitc` arm can't answer the context-size question.** llama-bench sizes the KV cache per test, so 131072 vs 32768 matching in the benchmark is expected. Whether your production 131k context pushes experts out of VRAM is still untested.

## PASS Tier 0: apply now, your data already supports these

| # | Change | Evidence | Expected effect |
|---|---|---|---|
| A | Remove `--spec-type ngram-mod` from the Ornith service | -6.2% at temperature 0.6 (10 prompts x 3 launches) | About +6% real decode. It also removes the batched-verification VRAM spike that triggers the allocation crash. |
| B | Turn the MKL flash-attention route off in the services for d=128 models (Llama, Mistral-7B, Phi-4, Qwen2.5-14B) | +57% prefill at 8k and +63% at 32k on Llama-8B; perplexity change -0.007 | Faster prefill at depth. Qwen2.5-7B is mixed (-7% at 4k, +30% at 8k), so off is right if your contexts go past ~8k. |
| C | Find out what set `ccs_mode=2` | Mode 2 costs 13% decode and 17.5% at 8k | Prevents a silent regression after a reboot |
| D | Qwen4Exp: use 3 MTP draft tokens, not 6 | 17.6 vs 16.8 t/s | +5% |

For C: run `grep -rns ccs_mode /etc /usr/lib/tmpfiles.d /usr/lib/udev /usr/lib/systemd 2>/dev/null`. If nothing sets it, the xe default at boot is already 1. If something writes 2, remove it.

## PERFORMANCE Tier 1: a few minutes each

**1. Level Zero v2 adapter.** This is first because Ornith is about 5x more sensitive than the 8B to how the driver submits work:

| Setting turned off | 8B decode | Ornith decode |
|---|---|---|
| Immediate command lists (`ILCL0`) | -4.9% | -23.6% |
| Kernel fusion (`FUSION0`) | -1.9% | -10.9% |
| Host-pinned memory (`PINNED0`) | -1.2% | -7.6% |

Submission overhead is where Ornith's headroom is, apart from VRAM residency, and the v2 adapter targets exactly that. First confirm which adapter actually loads:

```bash
SYCL_UR_USE_LEVEL_ZERO_V2=1 strace -f -e trace=openat -o /tmp/ur.trace \
  llama-bench -m "$ORNITH" "${PROD_BENCH[@]}" -p 0 -n 16 -r 1 >/dev/null
grep -o 'libur_adapter_level_zero[^"]*' /tmp/ur.trace | sort -u
```

- **Arms:** v2 x {graph on, graph off} x {8B, Ornith} x depth {0, 8192, 32768}.
- **Risk:** SYCL graph replay may not work on v2. Check the log that the graph is actually recorded; if not, that arm is invalid.
- **Keep it if:** decode improves by >=2% across 3 rotated rounds and greedy output still matches.

**2. Measure what a larger VRAM margin costs before debugging the crash.** Run Ornith real-text decode at `--fit-target` 1024, 2048 and 3072. If 2048 costs under 1%, use it. The crash then doesn't matter for production, especially after change A.

**3. Retest the allocation crash with VMM off, after ruling out a stray process.**
- Reproduce with Qwen4Exp + ngram-mod at `--fit-target 1024`, which crashed at the first request.
- Run it once with VMM on and once with your `VMM0` setting.
- Before each launch, list per-process VRAM with the script below. KWin, and Plex if it transcodes on the A770, also hold VRAM.
- If VMM on crashes and VMM off doesn't, with no stray process, `issues/02` has its cause. That would match upstream PR #29265, which says the SYCL VMM pool keeps physical memory reserved for its whole lifetime.

```bash
#!/usr/bin/env bash
# vram-by-pid: per-process xe VRAM from DRM fdinfo, deduped by client id. Run as root.
set -uo pipefail
find /proc/[0-9]*/fdinfo -type f -exec grep -ls '^drm-driver:[[:space:]]*xe' {} + 2>/dev/null |
while read -r fd; do
  pid=${fd#/proc/}; pid=${pid%%/*}
  awk -v pid="$pid" '
    /^drm-client-id:/      { id = $2 }
    /^drm-total-vram0:/    { tot = $2 $3 }
    /^drm-resident-vram0:/ { res = $2 $3 }
    END { if (id != "") printf "%s\t%s\t%s\t%s\n", pid, id, tot, res }' "$fd" 2>/dev/null || true
done | sort -t$'\t' -u -k2,2 | sort -t$'\t' -k1,1n |
while IFS=$'\t' read -r pid id tot res; do
  cmd=$(tr '\0' ' ' <"/proc/$pid/cmdline" 2>/dev/null | cut -c1-60)
  printf '%-8s client=%-5s total=%-10s resident=%-10s %s\n' "$pid" "$id" "$tot" "$res" "$cmd"
done
```

## RESEARCH Tier 2: a few hours each

4. **Use one real-text metric for everything.** Take llama-server's own timings over your 10-prompt set, and rerun finding 1 through it. Measure the items below with it, not with the benchmark's decode test.
5. **Does the 131k context push experts out of VRAM?** From the Ornith server log at 131072, record:
   - the KV cache size and compute buffer size
   - which expert tensors `--fit` put on the CPU
   - the "graph splits" count

   If the KV cache is about 1 GiB or more, repeat at 65536 and 32768 and compare.
6. **Manual expert placement vs `--fit`.** Sweep `--fit off -ngl 99 -ncmoe N`, with N around what `--fit` offloads +/-2. One public report found `--fit` offloads the last layers' experts and `-ncmoe` the first, which was 35.4 vs 30.2 t/s on a different card. Compare graph splits too.
7. **Batch size on long prompts.**
   - Run `llama-bench -p 4096,16384 -n 0 -ub 512,1024,2048,4096 -b 4096`.
   - Also measure server decode at production context for each batch size, because the compute buffer occupies VRAM permanently.
   - Ornith prefill is 377 t/s vs the 8B's 1634, so experts in host RAM dominate prefill. That's where bigger batches usually help. Choose based on how long your prompts typically are.
8. **Work-groups per compute unit at production depth.** Test values 32, 40 and 48 at depths of 98304 and 131072. The gain from 32 grows with depth (+18% at 64k) and was never measured where the service actually runs. Since 64 behaved erratically, the best value for deep contexts may lie between 32 and 64.
9. **Pin to the V-cache CCD.** Six threads on CCD0 gave +2.4% decode, but from only 2 rounds. Rerun 3 rounds with Plex and Postgres confined to CCD1 via `AllowedCPUs=`; pinning only helps if neighbours aren't on the same CCD. Map the CCDs with `lscpu -e=CPU,CORE,CACHE`.
10. **f16 KV cache at depth** (`-ctk f16 -ctv f16 -d 0,16384,65536`). Low expectation:
    - Your q8 KV path is tuned and sensitive. On the 8B, the `Q8GQATILE` arm costs 26% decode at 8k and `Q8QF0` costs 16%.
    - f16 doubles the KV cache's VRAM.

## LAUNCH Tier 3: the only candidates for a big jump

11. **Ornith fully in VRAM.** Your data makes this stronger than my report did. Turning graph replay off costs the 8B 6.7% and Ornith nothing, which suggests graphs don't help across CPU splits. Keeping everything in VRAM would remove host-RAM traffic and should let the graph and fusion gains apply too.
    1. Check the quant's SYCL kernel speed on the 8B first (Q3_K_S, Q3_K_M, IQ3_XXS vs Q4_K_M, in decode t/s per GB) so you don't land on a slow kernel.
    2. Pick an Ornith quant that fits 16 GB with KV cache and compute buffer at 32k context. Roughly, 35e9 x bits per weight / 8 gives about 13.1 GB at 3.0 bits.
    3. Check quality with perplexity and your long-context greedy test against Q4_K_M.

    The trade-off between speed and quality is yours; I'd want at least 1.3x real-text decode to justify it.
12. **gpt-oss-20b MXFP4.** It fits (11.3 GiB). Its head size is 64, a third case for the MKL route, so include an MKL on/off arm.
13. **Vulkan side by side, on Ornith and gpt-oss-20b only.** Dense models are settled in your SYCL build's favour.
14. **xe vs i915 with the same binary.** Public data says xe is faster for SYCL decode, and your 25-30% compares different builds.
    - i915 has forced a single compute engine on DG2 since mid-2024 kernels, which is your best mode anyway.
    - It probably wouldn't need the patched compute runtime.
    - So even a tie would favour i915 for reliability.

## TOOLS Code and upstream

15. **Fix `issues/01`.** Correct the direction (d=128 -> MKL off, d=256 -> MKL on). Add a d=256 correctness test before the head-size switch: production runs the MKL d=256 path, which no test covers today. Ornith's perplexity matching within 0.01 is reassuring but isn't a correctness test.
16. **Attention speed at depth.**
    - Ornith decode drops 14% by 8k (49.7 -> 42.6), and the work-group gains rise with depth. Both point to the decode attention kernel having too little parallel work at long context.
    - Profile with `unitrace` at depth 65536 to see the attention kernel's share of time before writing code.
    - If it's large, splitting the KV cache across work-groups (split-KV / flash-decoding) is the main code-level lever for long contexts.

## REMOVE Drop

- **Already tested, no gain:** frequency and power tuning; thread counts beyond the CCD0 check; prefetch slots.
- **Already settled:** `--moe-cache` (turning it on costs 76% decode); batch sizes under 512.
- **Neutral toggles:** graph, immediate command lists, async, DMMV and vector toggles.
- **Can't test what it claims:** `-fitc` in the benchmark.

**Revised answer to "am I one config change away?":** There are two free config changes your own data already supports. Dropping ngram-mod gives Ornith about +6% real decode, and turning the MKL route off for d=128 models gives +57% prefill at depth. Neither is a big jump for Ornith. That's still keeping the whole model in VRAM (#11), and the cheapest possible gain is the v2 adapter (#1).

If you attach `matrix-lib.sh`, I'll write a `matrix7-run.sh` for Tiers 1-2 in its arm format.
