# Hindsight recovery - 2026-10-10

Recovered local reports and historical Git artifacts identified through
Hindsight's `claude-history` and `default` banks. This supplements the
[October 9 rescue](../plans/research-rescue-2026-10-09.md), whose input archive
did not include these sources. Comparison checkout: `3c3c87167`.

## Start here

Read the [matrix comparison](sycl/a770-report-review-2026-10-07/secondary-findings/matrix-comparison.md)
alongside the [October 6-7 campaign](sycl/a770-matrix-2026-10-07/FINAL-REPORT.md).
The comparison checks archived arm definitions and corrects earlier summaries.
In particular, MKL-on won for the tested Ornith configurations; MKL-off won
for tested Llama at depth. This does not establish a universal head-dimension
rule. The earlier `analysis.md` advice to disable MKL for Ornith is superseded.

Multi-CCS was exercised in that campaign, with losses for its tested workloads.
Older "never exercised" statements, including the dated background in
`AGENTS.md`, are superseded by this archival evidence. This recovery does not
probe the current host or change its configuration.

## Recovered material

| Location | Contents and limits |
| --- | --- |
| [October matrix](sycl/a770-matrix-2026-10-07/FINAL-REPORT.md) | Final report, per-arm tables, matrix CSV, indexes and two unfiled issue drafts. Includes MKL, CCS, WG32, speculation and allocation findings. Shared-host conditions and incomplete early fault logs limit claims; the report contradicts itself about service changes. |
| [Report review](sycl/a770-report-review-2026-10-07/secondary-findings/review.md) | Initial analysis, nine original reports, seven secondary source reports, audits, attention/runtime/speculation matrices and selected saved recomputations. Model-generated reports are unverified inputs; later source/arm checks take precedence. |
| [September 27](software-stack/sycl-oneapi-benchmarks-2026-09-27/README.md) | oneAPI/oneDNN and runtime comparisons. Placement, runtime loading and host pressure differ; compiler effects are not isolated. |
| [September 29](software-stack/sycl-oneapi-benchmarks-2026-09-29/README.md) | Driver/copy-path investigation, transfer trace and deep-research background. Retain its later corrections; no production-placement i915 baseline was established. |
| [October 1](software-stack/sycl-oneapi-benchmarks-2026-10-01/README.md) | Packaged AOT large-GRF comparisons and placement work. Heavy host load and exclusions matter; an oracle summary's zero skips does not count disabled opt-in sections. |
| [Driver-switch incident](software-stack/arc-a770-xe-driver-switch-2026-09-29.md) | Maintainer-local incident chronology and historical configuration. Not a current switching recipe or fresh host probe. |
| [Stream-ordered copies](sycl/sched-stream-ordered-copies-2026-09-28.md) | Narrative and validation JSON recovered from `bba3994a9`, already on the local `origin/master` ref but absent from this branch. Synchronous copies remain that revision's default; output equivalence was unresolved. Copying the report does not port its implementation. |
| [August upstream sync](sycl/sync-upstream-llama.cpp-2026-08-16.md) | Recovered from `d2776144e`; silent merge-loss evidence and fixes. Current procedures remain in the upstream-merge runbook. |
| [Starrzan evaluation](sycl/starrzan-fork-eval-2026-09-27.md) | Recovered from `b87cad92d` in `/mnt/mrgr/ggml-llama.cpp`. Historical verdict was nothing to adopt from the three evaluated branches. |
| [June CUDA-to-SYCL research](sycl/cuda-to-sycl-port-2026-06-28/cuda-to-sycl-port.md) | Research, original plan and follow-up from OMP session storage. Superseded: current source already implements several proposed operations; historical kernel vetoes and cross-vendor estimates are not current findings. |
| [Speculative-curve artifacts](speculative/acceptance-curve-recovery-2026-10-10/README.md) | Two source files recovered from local Git LFS objects, kept as archival text. They are not installed into the build or executed. |

## Provenance and transformations

The [manifest](hindsight-recovery-2026-10-10.json) records original paths or Git
revisions, source byte counts and SHA-256s, copied paths and hashes, and links
whose local targets were not copied. Original files and Git objects remain
untouched. Hindsight supplied discovery leads; the copied contents came from
actual files or objects, not reconstructed memories.

Markdown has been normalized to ASCII, given historical/supersession banners,
and relinked to recovered or canonical documents. Export-only ChatGPT citation
markers were removed. JSON uses ASCII escapes with values preserved. Source
and copied hashes therefore need not match. Historical prose, including
contradictions, remains attributed to its source rather than silently repaired.

Large raw campaigns, kernel dumps, downloaded papers and executable analysis
harnesses remain at their original locations. Selected tables, indexes and
saved recomputations are included, but the archive is not self-contained for
rerunning every analysis. Non-copied local links are explicitly labeled
`external source`, with their original resolved paths recorded in the manifest.
Absolute paths inside commands and raw records retain their historical meaning.

The named July device-run, collision, XMX-spike, bakeoff and failure-ownership
notes were not found in the bounded search. Nor were all older untracked fork
surveys found. Their existence in Hindsight is not a substitute for file bytes;
no invented replacements are included.

## Verification limits

Checked source/copy hashes, JSON validity, ASCII, whitespace and local file
links. No archived code, harness, benchmark, service command or GPU experiment
was executed. Historical measurements were not independently reproduced.
No current runtime, production-state or implementation claim follows from
placing these documents in the repository.
