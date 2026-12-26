# pcore-infer v3.8.2 — Universal Hybrid GPU Offload Across All Model Families

`pcore-infer v3.8.2` audits and fixes `HYBRID_AUTO` GPU offloading across every model architecture in the preset catalog so available VRAM is used accurately without starving the main model.

## What's Changed

### All-Family KV-Cache Sizing (`src/offload_plan.hpp`, `src/hardware_auto.hpp`)
- **Hybrid / recurrent attention (`Qwen3.5`, `Qwen3.5 MoE`, `Qwen3-Coder-Next`):** Reads `<arch>.attention.recurrent_layers` and `<arch>.full_attention_interval` (default `4` for `qwen35`/`qwen35moe`/`qwen3next`), excluding recurrent Gated DeltaNet layers from KV-cache sizing (fixes ~4× KV overestimation on Qwen3.5 9B/27B/35B-A3B).
- **MLA latent attention (`GLM-4.7 Flash` / DeepSeek MLA):** Reads `<arch>.attention.kv_lora_rank` and `rope.dimension_count`, sizing one compressed latent vector per token per layer instead of full `n_head_kv * (hd_k + hd_v)`.
- **Architecture SWA & shared-KV defaults (`Gemma 3`, `Gemma 3n`, `gpt-oss-20b`):** Matches `llama.cpp` defaults when GGUF omits the explicit pattern array (`gemma3 = 6`, `gemma3n = 5` + `n_layer_kv_from_start = 20`, `openai-moe = 2`).
- **Fallback MoE detection:** Sets `is_moe = true` whenever any `blk.*.ffn_*_exps.weight` tensor is present (including Gemma 4 fused `ffn_gate_up_exps.weight`), even if `expert_count` is omitted.

### Smarter Main-vs-Draft VRAM Priority (`src/offload_plan.hpp`)
- **Never kick a fitting main model off the GPU:** If a main model (e.g., `Qwen3.5 9B`, `Qwen3 8B`, `Gemma 3 12B`) fits completely in free VRAM on its own, `HYBRID_AUTO` keeps **100% of its layers on GPU** and only loads the draft model on GPU if both fit together.
- **Protect active MoE layers:** For large MoE models whose non-expert active tensors fit completely in VRAM, `HYBRID_AUTO` keeps all active layers on GPU before deciding whether the draft model fits alongside them.

### Release Packages
- **`pcore-infer-windows-x64-vulkan.zip`**: Prebuilt Windows x64 **Vulkan GPU/iGPU** build (supports dynamic Hybrid, GPU-Only, and CPU-Only modes).
- **`pcore-infer-windows-x64.zip`**: Prebuilt Windows x64 CPU-only build (`AVX2/FMA/F16C`).
- **`pcore-infer-linux-x64.tar.gz`**: Prebuilt Linux x64 CPU-only build (`AVX2/FMA/F16C`).
- **`SHA256SUMS.txt`**: SHA-256 checksums for all archives.




