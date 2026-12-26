# pcore-infer — Local GGUF LLM Chat & Standalone CPU Inference Engine

Local LLM chat for GGUF models in C++20. **`pcore-infer`** provides a browser chat UI, a CLI, and a streaming API built on top of llama.cpp. **`pcore-core`** is a separate, zero-dependency CPU inference engine with its own GGUF loader, tokenizer, and transformer implementation. The browser chat does **not** use `pcore-core`.

## Download Prebuilt CPU Binaries

Go to [GitHub Releases](https://github.com/Burimuri/pcore-infer/releases) and download the **archive for your operating system** (not "Source code"). Each archive includes `pcore-infer`, `pcore-core`, this README, and third-party license notices — no model weights are included. On Windows, extract the ZIP and follow the model and launch steps below inside the extracted folder; run `.\pcore-infer.exe` instead of `.\build\Release\pcore-infer.exe`. SHA-256 checksums are attached to each release (`SHA256SUMS.txt`).

## Quick Start: Windows (CPU)

Prerequisites: x64 PC, C++20 compiler (e.g. Visual Studio 2022 with "Desktop development with C++"), CMake, Git, and a compatible GGUF model. The standalone engine compiles with AVX2/FMA on x86. An internet connection is required on the first CMake configure unless the [dependencies](third_party/README.md) are already staged locally.

In PowerShell inside the cloned repository directory:

```powershell
cmake -S . -B build -DPCORE_ENABLE_VULKAN=OFF -DPCORE_ENABLE_CUDA=OFF
cmake --build build --config Release --target pcore-infer
New-Item -ItemType Directory -Force models | Out-Null
curl.exe -fL 'https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_0.gguf' -o models/qwen2.5-1.5b-instruct-q4_0.gguf
.\build\Release\pcore-infer.exe --cpu-only -m models/qwen2.5-1.5b-instruct-q4_0.gguf
```

The server listens on `127.0.0.1:8080`. Open `http://localhost:8080` in your browser. The paths above apply to multi-config generators such as Visual Studio; with single-config generators like Ninja (`-DCMAKE_BUILD_TYPE=Release`), binaries are placed directly in `build/`. Models and local builds are **not** included in this repository. The example model download is approximately 1 GB; model licenses are listed on the respective [model page](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF).

### CLI and Streaming API

```powershell
.\build\Release\pcore-infer.exe --cpu-only -m models/qwen2.5-1.5b-instruct-q4_0.gguf -p "Name three planets." -n 32
```

| Option | Description |
| --- | --- |
| `-m`, `-md` | Main model and optional neural draft model with a matching tokenizer |
| `-p`, `-n` | CLI prompt and maximum number of new tokens to generate |
| `-c`, `--port` | Context size and local HTTP server port |
| `--cpu-only` | Disable GPU offloading |
| `--no-draft` | Disable all draft proposals; without this flag and without `-md`, only N-gram drafting is active |
| `--conf` | Minimum confidence threshold for neural draft proposals (default: `0.60`) |

`GET /v1/models` exposes the local model as `local`. `POST /v1/chat/completions` returns Server-Sent Events in OpenAI streaming format. Example while the server is running (Bash):

```bash
curl -N http://localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"local","messages":[{"role":"user","content":"Name three planets."}],"stream":true}'
```

Full OpenAI API compatibility is not claimed. The web presets download models from the internet; with a local GGUF file, inference requires no external model service.

## Architecture

| Component | Responsibility |
| --- | --- |
| [`src/engine_core.hpp`](src/engine_core.hpp) | llama.cpp integration, greedy sampling, chat prefix cache, and draft verification |
| [`src/zero_draft.hpp`](src/zero_draft.hpp) | N-gram draft proposals from the last two to four tokens |
| [`src/hardware_auto.hpp`](src/hardware_auto.hpp) | Hardware profile, context size, and GPU offload defaults |
| [`src/web_server.hpp`](src/web_server.hpp) | Local browser chat UI, model presets, and streaming endpoints |
| [`src/core/`](src/core/) | Standalone CPU engine: GGUF loader, byte-BPE tokenizer, thread pool, AVX2 kernels, transformer, and tiled prompt prefill |

CMake also supports Vulkan (`PCORE_ENABLE_VULKAN`, enabled by default) and CUDA (`PCORE_ENABLE_CUDA`, disabled by default), which require the corresponding SDKs and drivers. The tests and benchmarks below cover **Windows x64 CPU only**, not GPU performance or other operating systems.

## Benchmarks and Reproduction

Intel Core i9-14900KF, 8 P-cores, Windows x64, CPU Release build with Clang 20.1.7. Median of three warm runs; model load time excluded. Main model: Qwen2.5-1.5B-Instruct Q4_0. Neural draft: Qwen2.5-0.5B-Instruct Q4_0, 4 threads. Short prompt: 18 tokens. Follow-up chat: 161 of 183 prompt tokens cached. Throughput measures generation **after** the first token.

| Draft Mode | Short: First Token (ms) | Short: tok/s | Follow-up: First Token (ms) | Follow-up: tok/s |
| --- | ---: | ---: | ---: | ---: |
| Off | 42.4 | 65.8 | 55.4 | 71.5 |
| N-gram only | 44.2 | 65.9 | 53.4 | **88.6** |
| N-gram + neural draft | 43.0 | 50.5 | 59.2 | 29.1 |

All three modes produced identical greedy token IDs in these tests. For this model pairing on CPU, the additional neural draft model was slower than N-gram drafting alone. This is not a universal ranking across other prompts, models, or hardware.

**Standalone engine `pcore-core`:** Qwen2.5-0.5B-Instruct Q4_0, 65 prompt tokens and 8 decode steps. Prompt prefill dropped from **877 to 221 ms** (serial vs. tiled); the 8 decode steps took **108 vs. 109 ms**. Verified greedy token IDs remained identical. This is not a 4× speedup for end-to-end chat.

```powershell
curl.exe -fL 'https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_0.gguf' -o models/qwen2.5-0.5b-instruct-q4_0.gguf
cmake --build build --config Release --target pcore-chat-bench pcore-core-test pcore-core
.\build\Release\pcore-chat-bench.exe models/qwen2.5-1.5b-instruct-q4_0.gguf models/qwen2.5-0.5b-instruct-q4_0.gguf
.\build\Release\pcore-core-test.exe models/qwen2.5-0.5b-instruct-q4_0.gguf --compare-prefill
.\build\Release\pcore-core.exe models/qwen2.5-0.5b-instruct-q4_0.gguf "The future of local AI is" 32
```

`pcore-chat-bench` also checks follow-up chat with and without the cache after stopping at a single output token. `pcore-core-test` tests the tokenizer and compares serial versus tiled prompt prefill. Building `pcore-core` standalone requires neither llama.cpp nor any downloads: run `cl /O2 /arch:AVX2 /std:c++20 /EHsc /I src src/core/main_core.cpp /Fe:pcore-core.exe` in an x64 Developer PowerShell.

### Multi-Model Speculative Drafting Suite

To benchmark 10:1+ target/draft pairs with matching tokenizers across normal prose (`text`), C++ refactoring (`code`), and cached multi-turn follow-up (`follow`) prompts — reporting TTFT, decode tok/s, speedup vs. baseline, and draft acceptance rate with lossless greedy verification — run [`scripts/run_benchmarks.ps1`](scripts/run_benchmarks.ps1) on Windows:

```powershell
# Default pairs: Qwen3-30B-A3B + Qwen3-0.6B, Qwen2.5-14B + Qwen2.5-0.5B,
# Llama-3.1-8B + Llama-3.2-1B (all Q4_K_M), plus pcore-core (Q4_0 & Q8_0)
.\scripts\run_benchmarks.ps1

# Include Llama-3.3-70B-Instruct (Q4_K_M, ~42.5 GB download)
.\scripts\run_benchmarks.ps1 -Include70B

# Run a single pair only
.\scripts\run_benchmarks.ps1 -Pairs qwen2.5-14b -SkipCore
```

Results (hardware summary, Markdown tables, and raw CSV) are written to `benchmark-results.md` (git-ignored). You can also invoke `pcore-chat-bench` directly with `--tokens N --reps R --ctx C --conf F --label NAME`.

## License and Third-Party Notices

First-party project code is licensed under the [MIT License](LICENSE). The chat binary uses [llama.cpp](https://github.com/ggml-org/llama.cpp) and [cpp-httplib](https://github.com/yhirose/cpp-httplib); pinned versions and offline build instructions are documented in [third_party/README.md](third_party/README.md). Dependencies and model weights are governed by their respective licenses.
