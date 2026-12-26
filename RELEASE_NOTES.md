# pcore-infer v3.7.1 — Adaptive N-Gram Auto-Gate & Settings UI Polish

`pcore-infer v3.7.1` builds on `v3.7.0` with an adaptive N-gram auto-gate to avoid wasting `lm_head` matmuls on large-vocabulary models (such as Gemma 4's `262,144`-token vocabulary) when N-gram acceptance is low, plus small Settings UI fixes and clearer speed/quality token-cap hints.

## What's Changed

### Adaptive N-Gram Auto-Gate (`src/engine_core.hpp`)
- **Huge-vocab starting cap:** In `DraftMode::Auto`, models with `n_vocab >= 128,000` (e.g., Gemma 4) now start with `ngram_max_k = 8` instead of `16`.
- **Rolling-window auto-pause:** Tracks N-gram hit rate over a 48-proposed-token window in `DraftMode::Auto`. When acceptance drops below `15%`, N-gram drafting pauses for `32` steps and narrows `ngram_max_k` to `4` (huge-vocab) or `6` (standard vocab). When acceptance recovers to `>= 45%`, `ngram_max_k` expands back to `16`.
- **Deterministic modes untouched:** Explicit `--draft-mode ngram` and `pcore-chat-bench` (`allow_auto_gate == false`) remain fully deterministic.

### Web UI Polish (`src/web_server.hpp`)
- **Settings label layout fix:** Wrapped `Temperature (0.0)` and `Top-P (0.90)` labels in inline `<span>` elements so they stay on a single line instead of wrapping vertically inside flex-column fields.
- **Speed/Quality token-cap clarity:** Added a hint under `Max Tokens` (`Fast caps at 512; Max Quality uses >= 2048.`), descriptive tooltips on the `Fast` / `Balanced` / `Max Quality` buttons, and updated the Drafting Mode hint to mention low-hit N-gram auto-pausing.

### Release Packages
- **`pcore-infer-windows-x64-vulkan.zip`**: Prebuilt Windows x64 **Vulkan GPU/iGPU** build (supports dynamic Hybrid, GPU-Only, and CPU-Only modes).
- **`pcore-infer-windows-x64.zip`**: Prebuilt Windows x64 CPU-only build (`AVX2/FMA/F16C`).
- **`pcore-infer-linux-x64.tar.gz`**: Prebuilt Linux x64 CPU-only build (`AVX2/FMA/F16C`).
- **`SHA256SUMS.txt`**: SHA-256 checksums for all archives.

