Both documents read in full -- the campaign report and your summary message line up cleanly, so here's the comparison, verdict by verdict, then the consolidated plan.

> Historical source recovered on 2026-10-10; claims and commands retain their original scope. See the [recovery ledger](../../../../hindsight-recovery-2026-10-10.md). This source can contain superseded or incorrect advice; read the later [matrix audit](../matrix-comparison.md) before acting.

## Verdict on my earlier recommendations vs. your campaign

| My recommendation | What the campaign showed | Verdict -> revised action |
|---|---|---|
| gpt-oss-20b fully resident in VRAM | Explicitly not tested ("no results" for on-disk models) | **Still open, still #1** |
| Q4_0-class quants + wider `vdr_mmvq` reorder | Not tested -- your sweep was env-knobs on Q4_K_M/Q8_0; `DMMV1` +/-2% is a different toggle than the reorder width | **Still open** |
| `HOST_PINNED_MEM_2G=1` | `PINNED0` costs -8% tg -> your fork's pinned path is already load-bearing; the 2G-chunking knob itself untested | Open, downgraded to cheap env test |
| OpenVINO ~2x for dense | Not tested -- but recalibrate: my +113% figure was vs *stock* SYCL, and your fork already runs ~2x stock (62 tg64 on 8B vs OpenVINO's 57.3 on a 7B) | **Demoted** -- single-stream unlikely to beat the fork; only worth a serving/batching spike |
| Vulkan A/B | Not tested | Open -- fold into the gpt-oss-20b test |
| vLLM XPU | Not tested | Open, serving-only |
| `MMVQ_WIDE` on Q8_0 | Not tested (`Q8_GQA_TILE=1` +/-2% is a different knob) | Open, small |
| `ENABLE_VMM=0` / `MEMTRACE` for the pool abort | Aborts now diagnosed as **VRAM exhaustion**: prefetch slots take ~850 MiB *outside* the fit budget (951 -> 104.7 MiB free), strays and spec buffers push it over | Pool exonerated -- use `MEMTRACE` only as evidence for the issue, drop VMM=0 as a fix |
| `SYSMAN` accurate free-VRAM + headroom | "Per-process VRAM was not logged"; fit left ~950 MiB and still died under foreign holders | **Adopt** -- accurate query + margin in fit logic, per-process VRAM in harness |
| MKL FA head-dim gate + file upstream | Finding #2 confirms it cleanly: d=128 +57-63% pp at depth, d=256 -24...-53%, perplexity deltas inside noise, oracle gaps identified | **Confirmed -- file `issues/01` now** |
| xe vs i915 isolation (the -25-30%) | Campaign ran xe-only throughout; regression still unverified | **Open -- now the biggest single recoverable lever** |
| Drop ngram, prefetch, oneDNN, XMX-gather | #7: ngram -6.2% at t0.6, verify cost 3.9x/5.6x; #9: prefetch no speedup + abort-inducing; DNN=OFF 45-65% slower; #76 compiles XMX gather out | **All four confirmed dead** |

Two of my claims need honest revision:

- **"No single-flag surge left in your current setup"** -- your sweep *proves* this for existing knobs (every default is load-bearing: `ILCL0` -23%, `OPT0` -20%, `MKL0` -24% pp...), but your own WG32 (+18% @64k) and ccs_mode 1 (+7% real text) show scheduling-class knobs still paid. Both are now banked; no untested knob of that class remains.
- **The 53%-of-bandwidth-ceiling framing** was bench-based. Your tg64-overstates-real-by-~1/3 finding means real-text efficiency is lower than that -- which *strengthens* the kernel-class tests (Q4_0/DPAS path, driver recovery) relative to env tuning. Use llama-completion numbers as the acceptance metric from here on; keep bench only for A/B.

One place my stop-list was too broad: **speculation isn't dead, ngram is.** MTP with a real draft head is a clear win (+32% on Qwen4Exp, 17.6 vs 13.3), and the verify-batch economics (3.9x/5.6x for MoE) explain exactly why ngram needed near-perfect acceptance. Draft-head spec is the only spec worth pursuing.

## Consolidated actionable changes

### A. Ship now -- evidence is already sufficient

| Change | Target | Expected | Source |
|---|---|---|---|
| Remove `--spec-type ngram-mod` | Ornith unit (runs at t0.6) | +6-7% live | Finding #7 |
| MTP n=3 with `--fit-target >=2048` | Qwen4Exp unit | +32% vs 13.3; n=3 (17.6) beat n=6+spec-chain (17.4) | Finding #8; check once whether MTP also aborts at 1024 |
| Persist ccs_mode=1 at boot, before service start (writes GT-reset the GPU) | sysfs/boot unit | Keeps +7-13% real-text across reboots | Findings #1, "not changed" list |
| Pin service to CCD0 with `-t 6` | Ornith unit | +2.4% tg, and shields the service from CCD1 noise (Plex/browser) on your shared host | Finding #5 |
| Keep wg32.conf on Ornith **only** | unit config | Dense d=128 models: WG does nothing, and their env profile doesn't transfer (GRAPH0 -6.7% on 8B) | Findings #3-4 |
| Confirm no `--prefetch-experts-slots` anywhere | all units | Removes the 850 MiB out-of-budget abort vector | Finding #9 |

### B. Test next -- ranked by expected gain x probability / effort

1. **Re-baseline Ornith real-text at depth post-WG32** (one llama-completion run at 8k/16k/32k/61k). Everything below needs a current bar, since WG32 moved it (+20% @61k on real-source decode).
2. **gpt-oss-20b MXFP4, fully resident** (12.0 GB weights + ~2.7 GB compute + ~0.2 GB/8k KV -> <=32k ctx, >=1 GB margin). Success: real-text at depth beats the B1 bar; expect ~35-55 t/s given the dp4a ceiling. Build Vulkan alongside and A/B just this model (on B60 it was ~1.6x SYCL).
3. **xe vs i915 A/B** -- i915 force-probe on 7.3-rc (DG2 device ID), stock runtime (the userptr-retry patch is xe-only), matched flags, bench tg64 + real-text. If the -25-30% reproduces, bisect KMD-vs-runtime-patch and file upstream -- this is 25-30% for every Arc LLM user, the largest single lever you have left. Verify i915 still accepts DG2 on your kernel before spending the evening.
4. **Q4_0 Ornith + `vdr_mmvq` 2->4** -- trial the A770 profiling patches prepared against HEAD. Perplexity first (`-b 512 -fitt 3072`; `-b 2048` aborts), then bench + real-text. Success: >=+10% tg with acceptable ppl; side benefit: ~8% smaller weights -> more experts resident, less PCIe on the split path.
5. **`GGML_SYCL_HOST_PINNED_MEM_2G=1`** on Ornith -- env-only, expect 0-8%; your split-MoE expert fetch does multi-GB pinned allocations, which is exactly the path this knob addresses upstream.
6. **Dense backlog: Phi-4 and Qwen2.5-14B** at Q4_K_M, MKL FA per the head-dim rule from finding #2 (on for d=128, off for d=256), dense env profile.
7. *Optional small:* `MMVQ_WIDE=1` on Q8_0 runs; WG=48 interpolation (24/32/64 bracket it, 32 won at 32k/64k); a gemma4 tg smoke test for the reported pathology before any real investment there.

### C. File / build

- **File `issues/01`** (MKL head-dim gate): attach the clean pairs (63.5->103.7 @32k d=128; 208->118 @8k d=256), perplexity deltas, `MKL_FA_DIAG` fingerprints for both head dims; propose gating the default on head_dim <= 128; flag the missing d=256/7:1 and n_kv>=1024 fallback oracles, and the Qwen2.5-7B @4k sign flip, as open questions.
- **File `issues/02`** (pool aborts): three repro configs, free-after-load numbers, the stray-server confound, and the prefetch-outside-fit-budget accounting bug; propose a fit margin plus accurate free-VRAM query in the fit logic.
- Post the foreignpct-gated dataset to the Intel GPU SYCL scoreboard discussion; add per-process VRAM logging to the harness (the one gap you flagged yourself).
- Longer-term fork R&D: **DPAS kernels for quantized decode** -- the only route past the dp4a vector-pipe ceiling, and consistent with your XMX-gather experience (#76 stays; this is a rewrite, not a flag). Draft-head spec via the #90 checkpoint machinery is the other R&D thread worth keeping alive.

### D. Closed -- measured dead, don't retest

ngram on varied prompts; prefetch slots; oneDNN; XMX gather; frequency pins and power_saving; WG 24/64; spec-chain variants beyond n=3; further Ornith env-sweeping (all defaults proven load-bearing).

**Bottom line:** the campaign validated the stop-list, produced the MKL-gate evidence, and banked WG32 + ccs_mode -- but left all six of my research-backed test rows untouched. Your highest-value sequence is: ship section A today, re-baseline, then gpt-oss-20b -> driver A/B -> Q4_0 kernels, with the two issue drafts filed in parallel since the data backing them is already clean.
