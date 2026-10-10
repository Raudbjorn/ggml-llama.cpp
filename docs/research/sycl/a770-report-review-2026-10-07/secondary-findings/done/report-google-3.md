# **Actionable Optimization Plan for Intel Arc A770 in LLM Inference**

> Historical source recovered on 2026-10-10; claims and commands retain their original scope. See the [recovery ledger](../../../../hindsight-recovery-2026-10-10.md). This source can contain superseded or incorrect advice; read the later [matrix audit](../matrix-comparison.md) before acting.

Based on an analysis of recent 2026 benchmarks, driver regressions, and llama.cpp runtime testing on Intel Arc hardware, the previous diagnostics have been consolidated into a strict set of actionable configuration changes. Testing these specific modifications will isolate bottlenecks and significantly improve hardware utilization.

## **1\. Environment Variable Corrections**

The interaction between the xe driver, Level Zero, and the SYCL backend requires strict environment variable tuning.

* **Do NOT use Immediate Command Lists:** Contrary to legacy IPEX-LLM guides, modern llama.cpp SYCL benchmarks explicitly warn against enabling immediate command lists for this architecture1. Setting this flag can cause regressions.
  * *Action:* Ensure SYCL\_PI\_LEVEL\_ZERO\_USE\_IMMEDIATE\_COMMANDLISTS is unset or explicitly set to 01.
* **Disable SYCL Persistent Cache:**
  * *Action:* Export SYCL\_CACHE\_PERSISTENT=0 before launching the server. This prevents the oneAPI JIT compiler from caching kernels in hidden reserves, which avoids a known SIGSEGV bug and phantom OUT\_OF\_DEVICE\_MEMORY crashes during large VMM pool allocations1.
* **Preserve SYCL Optimizations:**
  * *Action:* Verify that GGML\_SYCL\_DISABLE\_OPT is unset or set to 0\. Setting this to 1 entirely disables the highly tuned Matrix-Matrix Vector Quantized (MMVQ) optimizations and reordering kernels, resulting in a massive \~50% performance penalty1.

## **2\. Runtime Parameter Overhauls**

Your current command-line arguments are actively restricting the memory bandwidth of the A770. Test the following adjustments:

* **Revert the KV Cache to F16:**
  * *Action:* Remove \--cache-type-k q8\_0 \--cache-type-v q8\_0 (or \-ctk q8\_0 \-ctv q8\_0) from your launch command1.
  * *Reasoning:* The specific GPU kernels responsible for decoding Q8\_0 formatted memory are currently broken or unoptimized for Intel Arc. Utilizing Q8\_0 drops the A770's internal memory bandwidth utilization from an optimal 53-64% down to a severe 21-24%1. Defaulting back to F16 halves your context capacity but drastically improves text generation speeds.
* **Use Explicit MoE Cache Slots (Not Auto):**
  * *Action:* Change \--moe-cache off to an explicit value, such as \--moe-cache 50006.
  * *Reasoning:* Recent testing indicates that setting this to auto can fail or yield zero performance gains6. Explicitly defining the cache slots keeps the most frequently used expert weights parked in VRAM, yielding up to a \+30% decode speed improvement by stopping constant reads across the PCIe bus6.
* **Toggle Flash Attention Based on Tensor Geometry:**
  * *Action:* Use \-fa on ONLY for architectures with a head dimension of ![][image1] (e.g., Llama 3.1, Qwen 2.5)8. Explicitly disable it (-fa off) for models with a head dimension of ![][image2] (e.g., Ornith, Gemma-2) or ![][image3] (Phi-4)10.
  * *Reasoning:* Non-power-of-2 or oversized head dimensions cause massive padding penalties, register spilling, and occupancy collapse in current oneMKL/SYCL implementations11.

## **3\. Model & Quantization Selection**

* **Enforce Uniform Quantization (Avoid Mixed Quants):**
  * *Action:* Ensure you are testing standard, uniform GGUF files like Q4\_K\_M instead of dynamic or mixed quantizations like Q4\_K\_XL1.
  * *Reasoning:* Mixed quantization models often include Q5 or Q6 layers that currently fail to trigger the optimized MMVQ pathways in the SYCL backend. Switching from a mixed quant to a pure Q4\_K\_M has been shown to increase token generation throughput by roughly 20% on Arc hardware1.
* **Maintain Multi-Token Prediction (MTP):**
  * *Action:* Continue using MTP models (like Qwen4Exp) and bypass N-Gram speculative decoding for general text generation12. MTP leverages the underutilized XMX engines to compute parallel logits during the memory-bound decoding phase, effectively masking memory latency12.

## **4\. Alternative Backend Testing: The Vulkan Split**

While SYCL is the native compute framework, recent architectural benchmarks reveal a strict performance dichotomy between SYCL and Vulkan on Intel Arc.

* **Test Vulkan for Autoregressive Decoding:**
  * *Action:* Compile a secondary binary utilizing \-DGGML\_VULKAN=1 and test it via the modern Mesa vulkan-intel drivers14.
  * *Reasoning:* SYCL dominates prompt processing (prefill) due to its deep integration with the XMX matrix engines--often achieving 6x to 8x the prefill speed of Vulkan15. However, Vulkan's kernel dispatch overhead is significantly lower. For single-batch, real-time chat where autoregressive text generation is the bottleneck, Vulkan frequently matches or outperforms SYCL on the A77013.

## **5\. Next Model to Validate**

* **Qwen2.5-14B (Q4\_K\_M):** Run this untested model next. At Q4\_K\_M, the weights consume roughly 8.4 GB. At a 32K context window with standard F16 precision, the KV cache consumes approximately 4.9 GB17. At a combined footprint of \~13.3 GB, this model fits perfectly inside the A770's 16 GB VRAM. Benchmarking this setup will demonstrate the card's true baseline performance when entirely isolated from host RAM and PCIe limits.

#### **Works cited**

> 1. Intel Arc B70 pro 32g my tryes to use llama.cpp : r/IntelArc \- Reddit, [https\://www\.reddit.com/r/IntelArc/comments/1tn5ib1/intel\_arc\_b70\_pro\_32g\_my\_tryes\_to\_use\_llamacpp/](https://www.reddit.com/r/IntelArc/comments/1tn5ib1/intel_arc_b70_pro_32g_my_tryes_to_use_llamacpp/)
> 2. Intel Arc Pro B70: The Complete Local LLM Recipe \- Sergio B., [https\://sergiiob.dev/posts/intel-arc-pro-b70-full-recipe-llama-cpp-sycl/](https://sergiiob.dev/posts/intel-arc-pro-b70-full-recipe-llama-cpp-sycl/)
> 3. UR\_RESULT\_ERROR\_DEVICE, [https\://github.com/ggml-org/llama.cpp/issues/25286](https://github.com/ggml-org/llama.cpp/issues/25286)
> 4. Fix: Dual Intel Arc GPUs using all system RAM during inference, [https\://www\.reddit.com/r/LocalLLaMA/comments/1sfe80l/fix\_dual\_intel\_arc\_gpus\_using\_all\_system\_ram/](https://www.reddit.com/r/LocalLLaMA/comments/1sfe80l/fix_dual_intel_arc_gpus_using_all_system_ram/)
> 5. Performance of llama.cpp on Intel GPU with SYCL backend \#23313, [https\://github.com/ggml-org/llama.cpp/discussions/23313](https://github.com/ggml-org/llama.cpp/discussions/23313)
> 6. Running Qwen3.8-Flash-Next (125B MoE \+ 51B n-gram table) on 2, [https\://www\.reddit.com/r/LocalLLaMA/comments/1w1p065/running\_qwen38flashnext\_125b\_moe\_51b\_ngram\_table/](https://www.reddit.com/r/LocalLLaMA/comments/1w1p065/running_qwen38flashnext_125b_moe_51b_ngram_table/)
> 7. RFC: MoE expert cache, VRAM caching of hot CPU-resident experts, [https\://github.com/ggml-org/llama.cpp/discussions/24528](https://github.com/ggml-org/llama.cpp/discussions/24528)
> 8. Maximum Capability from Minimum Silicon \- Local AI Zone, [https\://local-ai-zone.github.io/blog/low-resource-ai-agents-research-paper.html](https://local-ai-zone.github.io/blog/low-resource-ai-agents-research-paper.html)
> 9. Local AI Hardware Requirements 2026: Complete Guide, [https\://blog.paperhallway.com/article/local-ai-hardware-requirements-2026-complete-guide](https://blog.paperhallway.com/article/local-ai-hardware-requirements-2026-complete-guide)
> 10. Open-TQ-Metal: Fused Compressed-Domain Attention for ... \- arXiv, [https\://arxiv.org/pdf/2604.16957](https://arxiv.org/pdf/2604.16957)
> 11. turboquant-vllm v1.3.0 -- KV cache compression now validates on 7, [https\://www\.reddit.com/r/LocalLLM/comments/1s95sme/turboquantvllm\_v130\_kv\_cache\_compression\_now/](https://www.reddit.com/r/LocalLLM/comments/1s95sme/turboquantvllm_v130_kv_cache_compression_now/)
> 12. Changelog -- LlamaCppEx v0.8.53 \- Hexdocs, [https\://hexdocs.pm/llama\_cpp\_ex/changelog.html](https://hexdocs.pm/llama_cpp_ex/changelog.html)
> 13. Qwen3.6-27B-Q4\_K\_M on Intel Arc Pro B70 : r/LocalLLM \- Reddit, [https\://www\.reddit.com/r/LocalLLM/comments/1uc8dfj/qwen3627bq4\_k\_m\_on\_intel\_arc\_pro\_b70/](https://www.reddit.com/r/LocalLLM/comments/1uc8dfj/qwen3627bq4_k_m_on_intel_arc_pro_b70/)
> 14. Intel Arc Pro B70 (32GB) for Local LLMs: llama.cpp (SYCL/Vulkan, [https\://www\.reddit.com/r/IntelArc/comments/1tr9397/intel\_arc\_pro\_b70\_32gb\_for\_local\_llms\_llamacpp/](https://www.reddit.com/r/IntelArc/comments/1tr9397/intel_arc_pro_b70_32gb_for_local_llms_llamacpp/)
> 15. llama.cpp benchmarks of Llama-3.1-8B on Arc A770, vulkan vs. SYCL, [https\://www\.reddit.com/r/IntelArc/comments/1enunga/llamacpp\_benchmarks\_of\_llama318b\_on\_arc\_a770/](https://www.reddit.com/r/IntelArc/comments/1enunga/llamacpp_benchmarks_of_llama318b_on_arc_a770/)
> 16. Running Local LLMs on Intel Arc GPUs: A Comparative Benchmark, [https\://zenn.dev/eyeofjapetus/articles/015908f77349ca?locale=en](https://zenn.dev/eyeofjapetus/articles/015908f77349ca?locale=en)
> 17. LLM Inference Handbook 2026 \- Towards AI, [https\://pub.towardsai.net/llm-inference-handbook-2026-135c266b86e7](https://pub.towardsai.net/llm-inference-handbook-2026-135c266b86e7)
> 18. Why Context Length, Not AI Model Size, Is Your Biggest VRAM, [https\://www\.microcenter.com/site/mc-news/article/context-and-kv-cache-for-ai.aspx](https://www.microcenter.com/site/mc-news/article/context-and-kv-cache-for-ai.aspx)
> 19. VRAM Capacity Planner -- GPU Memory Calculator for ... \- Dennis K, [https\://www\.dennis.co.ke/vram-capacity-planner](https://www.dennis.co.ke/vram-capacity-planner)

[image1]: <data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAEUAAAAaCAYAAADhVZELAAACoElEQVR4Xu2XS8hNURTH/wgJeSbEwIiMPQYeA48UKQOUPPLKgDIgeSRFyUB5lDJR8oiivCPEl6IMGJDCQEqKgQhJSPz/1tnfXXd/59zv3Mm5fdq/+tU9a+97z77rnr32ukAikfiP6UbHxMGMUfQ6/Uyf0320T90MYxG9Si/T83Ru/XDXYSRdQG/Ti9GY6Edf0LV0CN1K/9ArfhKZTc/R/tm15r6ii9tnNMEU+hJ2Iy2sSjbSp/QI/Yn8pOyie6PYWdh657tYG53sroUSeS+KlWYo7Ca744EK+Yb8pFyjH+k0F1sKW+8JF3tNN7hrsZA+imKlWQa7ycx4oEKKkqKY1rbaxbTdFNN2Cdylv+kOF1N92eyum+IM/Y784lUVRUkZRpfQ7i62Ex2f7OVZTF6gh+lx2tPNKWQAPUbfwfbbHvoJ9kGN0E3CTcvY7F4uSkpMD/qMfqAjorFtqN3/B+w06pS+9D7seAtVWgnSh6wLk1pE2aSoeP6is6K4vo9OpBX0MWrJWenm5HIQNnGsi23PYkU9QlUoKZfiYMQ4WK+iQhtzE/V1R8n7CkugjudchiP/sb4BexxbTWdJGQRb55p4ANajvKe9orh6FH3nOVG8HQ1ogp6MgBojLeaAixXRbE1ps7eVRutQJ5qHiuUtusXFlCT1MGI9feDGPG/RoLOdB1usP3b1WjG9aRI6nvNVoqTEXWrgED0axabT/dlrPSnaVoNrw//Qj66CrD4sl4H0C6yhEePpG1hSVMVPonV1pTesJbgD+w/kCT2UxuQT2MmpniQcDnrPaViBnZrFRsOaO9WWhsyAtfKqK2psJsASo19olZtXFVrPQ1hCwrbT/xWtUb+y0Hi8NYP+qVdiNsGaOH2/U3SiG08kEolEIpFIdGX+ArnNru9+E+B3AAAAAElFTkSuQmCC>

[image2]: <data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAEUAAAAaCAYAAADhVZELAAAC4UlEQVR4Xu2XWaiNURTH/4YMGR/MEUoZUh4MD6RrjAyRJMqDoSiSFy+SxJMoUojycFMkU4YQylCihAcZMuQW4YEoQpL4/+/a+9x19jn3nnvTORd9v/p3vrX22t+39/7WXt8+QEZGxn9IFXWb+hx+l+c317KR6uvs/tRRZ3sWUBepy9QRqmd+89/PSOopNQE2aU3iF7XOxbQKPq+f1GoXE9lB3aO6B/sUdaiuufGMo57AHqbVrSR63jRnt6VqqK+om1hr6gt1n3oDyxDfJzILNoexwe4U7Me5iCbSDXaDzWlDGWkJ2zLPqC7Ovw82lriNFKdsKsVN6mHiW0/NS3yNZjFsIJPThjKiDHgHe+4g59cWkG+N85ValAGwPscS/x9xmPpGtU8byswIalLiu4TCF6RsUg05R72iTlM9XPscWJ+91HbqBmxrqug2CqXqAeotdZ3aQn2kTvqgIuxCYcFrSLp3UxlIfYdNqoXzf6Jmhmu9uFuwBYosgz1TC7Yk+IbB+qmtQTrAHngeVoiEFkg3XBGDmpGD1Evkf37F8MReCRtzLLirgn0nF2Ecp17DCni97IR1Hux8Kkby6S01J4uoDyhcgGLMgI15T7DVV3Z1DAjEoj098efoheJpfYF6kPgqjc4rNdTotIFshb1tX4yrYHOJB7ipwVY98ewO/oWJP4dSTQHKjEhH2BlAFb8UTa0pV61bSfpRz6nxzjeRmhuur8Du5wtyLKzbgq2i+wM2Rs9+WFy9maJCpQBf1XUtn9JxDIqfEstJO9jRXunv2UDNDtd6YWtdm4hbvsr5VCd98RUnYAfBWD8L6AqrxvODreqsoqab94YVuUrXlWrYl0+fz2uw0+d72JiGhBiNTe19gq2D5gvYeD1DYfPTVhKqTbp3uuAFKAX1ANWVs9Qo2MKcoZa6uErQGYVbzqtNXWjtODVGbSV9YTbB/hOlKPPvwv7/PKKm5DdnZGRkZGRkZGT8s/wGUFi8eVtGTKEAAAAASUVORK5CYII=>

[image3]: <data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAADsAAAAaCAYAAAAJ1SQgAAACYElEQVR4Xu2XTYhOURjH/5TC+FqQMbFQokQhSZSFSYqUhY3Y2KBIFkpkY0pTU74WKMlC0yTKwmfNLHxHlOSrFJJIsVBK06z4/3uec+e8x/u+Xpr7msX51b95n/95zr3n3ud83AEymUyJzKceUE+o99SmitZB2qgT1H2ql9pc2Tz8mUt9pdZ5vJD6RK0qMgzlfaC2ebyC+kHNKzIaZDn1mvpJ9SVtZTKCekl9TPxO6lXiqfLXorgLNt5/qu5kWOeDaUOJzILdU9MyRtWTr2qKtR5vLDKA2bApPTHyGkZvSBdsTxtKZAHsnncSf4v7oWpnPFb+kNBD9VNj0oYSmQl7iLuJv9v9PR4/8ljr+Db1kDpJTfX2uqj0elufYZ07qG/UpTipCsdhN21Uuvaf0Jp9k3gXYP0Pe/zW46uwsWutn6aeUS2eUxU13qOuU+PdC9Nka0hqIkupL9Rqj5fB1rDGoyIIFUXxeo+Fdm15uyLvN47CkuZE3j73NK3+BxrLRdhJcIDaDhuP/ooXHmtDC0x3L10CBa2oPr1uwC44XNgPG2fYkG55PCEkYPBZnkdeBZoqSlAlA+Ngh/ORyKvF367Zm9atLjpWzlFjI09VfhrFx2DXmxJ5M9yrWdlwXsXHi37LW0MtoXZEbc2gG3Z/fdgIbUAD1M4iw9qUo/UcWOReze+CSdR3aoPH4RNMnabB3nCz1+1eWBVHw6bpWeo8bMeNka/dWDNgJGxTVVXrflSshG0EWrdXqMWwB74MO8ybzSjqEOy4eQzbXfUwKTo59In4DvbPwilUTv1MJpPJZDKZoecX87eXx5kxf10AAAAASUVORK5CYII=>
