# pcore-infer v3.2.0 — Smart Auto-Drafting, Prompt-Lookup N-Gram & Rich UI

`pcore-infer v3.2.0` delivers major engine speed/safety improvements, a completely upgraded browser chat interface, better OpenAI API compatibility, and real measured Intel Core i9-14900KF multi-model benchmarks.

## What's Changed

### Engine & Performance
- **Padded-vocab neural draft compatibility (`src/engine_core.hpp`):** Fixed draft loading for same-tokenizer pairs with padded vocabularies (e.g., `Qwen2.5-14B-Instruct` `152064` vs. `Qwen2.5-0.5B-Instruct` `151936`, plus `32B` variants), matching `llama.cpp`'s compatibility checks with full bounds safety in `sample_conf()` and draft batch feeding.
- **Smart Auto-Drafting (`--draft-mode auto`, default):** Measures neural draft latency vs. target-model time saved during early rounds and automatically falls back to N-gram-only drafting when a neural draft model adds net latency (preventing slowdowns on fast sparse MoE models like `Qwen3-30B-A3B`).
- **Upgraded Prompt-Lookup N-Gram Drafter (`src/zero_draft.hpp`):** Added a zero-overhead direct prompt-suffix lookup pass (4- and 3-gram verbatim spans over the last 2,048 tokens) ahead of the hash-map N-gram rollout fallback for stronger multi-token hits during code refactoring, summarization, and structured edits.
- **Temperature & Top-P sampling (`--temp`, `--top-p`):** Deterministic greedy decoding (`temperature = 0.0`, default) keeps full lossless 2-stage speculative drafting; setting `temperature > 0.01` switches to fast Top-P + repeat-penalty sampling.
- **Instant mid-generation cancellation:** Added `request_cancel()` checked during both chunked prefill and decode while preserving the KV cache cleanly for follow-up turns.
- **New CLI flags (`src/main.cpp`):** `--draft-mode <auto|ngram|neural|off>`, `--temp <F>`, and `--top-p <F>`.

### Web UI & OpenAI-Compatible API
- **Offline Markdown & code blocks:** Fenced code blocks with language headers and working **Copy** buttons, inline code, bold/italic formatting, headings, and bullet lists.
- **Collapsible `<think>` blocks:** Reasoning traces from Qwen3 / DeepSeek-R1 / Magistral render cleanly inside expandable `<details>` sections (including while streaming).
- **Stop button & live stats:** `Send` switches to a red **Stop** button during generation (`POST /api/stop` + `AbortController`); displays live `tok/s` during streaming and final server-reported `pcore_stats` (`tok/s`, tokens, draft hits, and `Auto N-gram` / `Stopped` indicators).
- **Settings drawer (persisted in `localStorage`):** Configure System Prompt, Drafting Mode, Max Tokens (`128`–`4096`), Temperature, and Top-P directly in the browser.
- **Custom local GGUF scanner & 1-click delete:** Automatically detects extra `models/*.gguf` files under the new **Local** filter chip (`POST /api/load_local`) and lets you delete downloaded presets or local models (`POST /api/delete_model`, preserving shared draft models still used by other presets).
- **Expanded OpenAI API:** Added non-streaming JSON mode (`stream: false`), `max_tokens`, `temperature`, `top_p`, `draft_mode`, `pcore_stats` in responses, and CORS headers (`OPTIONS` preflight) on `/v1/models` and `/v1/chat/completions`.

### Measured Benchmarks (Intel Core i9-14900KF, 8 P-Cores, 63.8 GB DDR5, `Q4_K_M`)
- **`Qwen2.5-14B-Instruct` + `0.5B` Draft (Dense, ~28:1):**
  - `code` (C++20 refactoring): `5.6` → **`10.4 tok/s`** (**1.84x**, 52.3% acceptance, 96/96 exact greedy match)
  - `follow` (cached multi-turn): `6.3` → **`8.5 tok/s`** (**1.34x**)
  - `text`: `6.3` → **`8.2 tok/s`** (**1.30x**, 51.4% acceptance)
- **`Llama-3.1-8B-Instruct` + `Llama-3.2-1B` Draft (Dense, 8:1):**
  - `code`: `11.8` → **`19.0 tok/s`** (**1.61x** with N-gram) | `15.9 tok/s` (**1.34x** with N-gram + Neural)
  - `text`: `12.6` → **`15.2 tok/s`** (**1.21x**, 59.0% acceptance)
- **`Qwen3-30B-A3B` + `0.6B` Draft (MoE, ~3B active):**
  - Runs at **`21.8–24.3 tok/s`** on DDR5 (`text` **24.3 tok/s**, 1.04x with N-gram; Smart Auto-Drafting now prevents the 0.6B draft overhead seen in `0.72x–0.81x` manual runs).
- **Standalone `pcore-core` (`Qwen2.5-0.5B-Instruct`):**
  - `Q4_0`: Prefill `866.3` → **`217.3 ms`** (**3.99x**), end-to-end **65.6 tok/s** decode
  - `Q8_0`: Prefill `751.1` → **`293.2 ms`** (**2.56x**), end-to-end **71.3 tok/s** decode

### Package Contents & Platform Notes
- Includes **Windows x64** (`pcore-infer-windows-x64.zip`) and **Linux x64** (`pcore-infer-linux-x64.tar.gz`) CPU-only builds (`AVX2/FMA`), `pcore-core`, `README.md`, license notices, and `SHA256SUMS.txt`.
- No model weights are included; download any of the 47 presets directly in the browser UI or drop `.gguf` files into `models/`.
- *Note:* macOS Apple Silicon (`arm64`) binaries are omitted for now due to GitHub Actions hosted macOS runner capacity constraints.
