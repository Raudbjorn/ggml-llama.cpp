# Speculative acceptance-curve artifacts recovered 2026-10-10

The shared checkout `/mnt/mrgr/strt/ggml-llama.cpp` contains Git LFS pointers
for these files. Their local LFS objects were available and were recovered
without fetching or changing that checkout:

- [test-spec-adaptive-curve.cpp.txt](test-spec-adaptive-curve.cpp.txt) - original
  `tests/test-spec-adaptive-curve.cpp`, 6,717 bytes.
- [run-spec-curve.sh.txt](run-spec-curve.sh.txt) - original
  `scripts/run-spec-curve.sh`, 1,095 bytes.

The `.txt` suffix marks archival source, not runnable repository tooling.
Hindsight described these as acceptance-curve work in progress in October 2026.
Their caller/build integration and correctness have not been audited here;
do not install either file without comparing current speculative code and its
dependencies. No script or test was executed during recovery.

Exact source identities and hashes are in the
[recovery manifest](../../hindsight-recovery-2026-10-10.json).
