# Intel Arc A770 16 GiB Model Launchers

Ready-to-run `llama-server` profiles tuned from our `xe`-driver Arc A770 benchmarks (`docs/research/sycl/sycl-kv-rows-graph-cache-q4k-u4-2026-12-26.md`).

## Quick Start

```bash
# List all profiles
./launch/run.sh list

# Preview the exact command without starting the server
DRY_RUN=1 ./launch/run.sh muse-glimmer-q4k-xl

# Start the peak-accuracy text coding server (Muse-Glimmer-1.5-30B INT4 QAT)
./launch/run.sh muse-glimmer-q4k-xl

# Start Swift-Qwen4 with MTP Q8_0 speculation for 61.8 t/s code edits
ENABLE_MTP=1 ./launch/run.sh swift-qwen4-iq2-s --port 8081

# Start Ornith Q4K_DENSE with 64K all-VRAM context
KV_TYPE=q4_0 CTX=65536 ./launch/run.sh ornith-q4k-dense
```

## Profile Matrix (Arc A770 16 GiB, `xe` Driver, AOT PR #184 Build)

| Profile | Model | VRAM Mode | `pp512` / `tg128` (t/s) | Tools (`N=50`) | C++17 Hidden (`N=100`) | Best For |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `muse-glimmer-q4k-xl` | `Muse-Glimmer-1.5-30B-UD-Q4_K_XL` | All-VRAM (`-ot token_embd=CPU`) | `591.6` / `22.6` (`31.8` ngram edit) | `49/50` | `86/100` (single) | Peak text coding accuracy + fast prefill/edits |
| `muse-glimmer-iq3-xxs-vision` | `Muse-Glimmer-1.5-30B-UD-IQ3_XXS` + `mmproj-Q4_K_M` | All-VRAM (~2.2 GiB free w/ vision) | `312.3` / `18.4` | `50/50` | `89/100` (single) | Peak accuracy + image/video input all-VRAM |
| `swift-qwen4-iq2-s` | `Swift-Qwen4-35B-A3B-IQ2_S` (+ optional `MTP Q8_0`) | `--fit` (QSA `kv_rows` + lazy PLE) | `521.9` / `48.2` (`44.5` @ d16k, `61.8` MTP edit) | `50/50` | `52/100` single / `72/100` fission | Fast long-context coding + `llama-fission` |
| `nemochonk-nano-iq2-xxs` | `NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS` | `--fit` (`--moe-cache off`) | `342.5` / `29.7` | `49/50` | `75/100` (single) | Large-parameter MoE reasoning |
| `ornith-q4k-dense` | `Ornith-1.5-35B-A3B-Q3K_EXPS_Q4K_DENSE` | All-VRAM (`-ot token_embd=CPU`) | `952.2` / `78.8` (`63.7` @ d16k) | `49/50` | `34/100` single / `60/100` fission | Fastest interactive decode & Bo3 `llama-fission` |
| `ornith-q6k-sens-v2` | `Ornith-1.5-35B-A3B-Q3K_EXPS_Q6K_SENS_v2` | All-VRAM (`-ot token_embd=CPU`) | `910.4` / `75.7` (`61.7` @ d16k) | `50/50` | `27/100` single / `56/100` fission | Lowest-KLD Ornith daily driver |
| `nanbeige43-iq3-xxs` | `Nanbeige4.3-33B-IQ3_XXS` | All-VRAM | `223.7` / `14.9` | `49/50` | `32/100` (single, no-think) | Dense 33B reference baseline |

## Common Environment Overrides

- `BIN_DIR`: directory containing `llama-server` (auto-detects `build-aot/bin`, `build-sycl/bin`, `/mnt/ssd2/build-sycl-pr-aot/bin`)
- `MODEL`, `MMPROJ`, `DRAFT_MODEL`: override default GGUF file paths
- `HOST` (`127.0.0.1`), `PORT` (`8080`), `SLOTS` (`1`), `THREADS` (`6`), `CPUSET` (`0-5`)
- `CTX`, `KV_TYPE` (`q8_0` or `q4_0`)
- `REASONING_EFFORT` (`low`, `medium`, `high`, `xhigh` for Muse-Glimmer / NemoChonk), `REASONING_BUDGET`
- `ENABLE_NGRAM` (`1`/`0`), `ENABLE_MTP` (`0`/`1`), `ENABLE_VISION` (`1`/`0`)
- `DRY_RUN=1`: print the resolved `llama-server` command and exit
