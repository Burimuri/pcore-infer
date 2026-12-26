# pcore-infer

Lokaler LLM-Chat für GGUF-Modelle in C++20. **`pcore-infer`** stellt einen Browser-Chat, eine CLI und eine Streaming-API auf Basis von llama.cpp bereit. **`pcore-core`** ist eine separate CPU-Inferenzengine mit eigenem GGUF-Lader, Tokenizer und Transformer. Der Browser-Chat verwendet **nicht** `pcore-core`.

## Fertige CPU-Version herunterladen

Unter [GitHub Releases](https://github.com/Burimuri/pcore-infer/releases) das **Paket für das eigene Betriebssystem** wählen, nicht „Source code“. Das Archiv enthält `pcore-infer`, `pcore-core`, diese Anleitung und Lizenztexte, aber keine Modellgewichte. Unter Windows das ZIP entpacken und im entpackten Ordner die Modell- und Startschritte unten ausführen; statt `.\build\Release\pcore-infer.exe` einfach `.\pcore-infer.exe` verwenden. Die SHA-256-Prüfsummen stehen beim jeweiligen Release.
## Schnellstart: Windows, CPU

Voraussetzungen: x64-PC, C++20-Compiler (z. B. Visual Studio 2022 mit „Desktopentwicklung mit C++“), CMake, Git und ein kompatibles GGUF-Modell. Die eigene Engine wird auf x86 mit AVX2/FMA gebaut. Für die erste CMake-Konfiguration wird Internet benötigt, sofern die [Abhängigkeiten](third_party/README.md) nicht lokal bereitliegen.

Im geklonten Projektordner in PowerShell:

```powershell
cmake -S . -B build -DPCORE_ENABLE_VULKAN=OFF -DPCORE_ENABLE_CUDA=OFF
cmake --build build --config Release --target pcore-infer
New-Item -ItemType Directory -Force models | Out-Null
curl.exe -fL 'https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_0.gguf' -o models/qwen2.5-1.5b-instruct-q4_0.gguf
.\build\Release\pcore-infer.exe --cpu-only -m models/qwen2.5-1.5b-instruct-q4_0.gguf
```

Der Server lauscht auf `127.0.0.1:8080`. Im Browser `http://localhost:8080` öffnen. Die Pfade oben gelten für einen Mehrkonfigurationsgenerator wie Visual Studio; bei Ninja mit `-DCMAKE_BUILD_TYPE=Release` liegen die Programme direkt in `build/`. Modelle und lokale Builds sind **nicht** Teil des Repositorys. Der Beispieldownload benötigt etwa 1 GB; Modelllizenzen stehen auf der jeweiligen [Modellseite](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF).

### CLI und Streaming-API

```powershell
.\build\Release\pcore-infer.exe --cpu-only -m models/qwen2.5-1.5b-instruct-q4_0.gguf -p "Nenne drei Planeten." -n 32
```

| Option | Bedeutung |
| --- | --- |
| `-m`, `-md` | Hauptmodell bzw. optionales neuronales Draft-Modell mit passendem Tokenizer |
| `-p`, `-n` | CLI-Prompt bzw. Obergrenze für neue Tokens |
| `-c`, `--port` | Kontextgröße bzw. lokaler Serverport |
| `--cpu-only` | Kein GPU-Offload |
| `--no-draft` | Alle Draft-Vorschläge deaktivieren; ohne diese Option und ohne `-md` ist nur N-Gram-Drafting aktiv |
| `--conf` | Mindestkonfidenz für neuronale Draft-Vorschläge (Standard: `0.60`) |

`GET /v1/models` listet das lokale Modell als `local`. `POST /v1/chat/completions` liefert Server-Sent Events im OpenAI-Streamingformat. Beispiel bei laufendem Server (Bash):

```bash
curl -N http://localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"local","messages":[{"role":"user","content":"Nenne drei Planeten."}],"stream":true}'
```

Kein Anspruch auf vollständige OpenAI-API-Kompatibilität. Die Web-Presets laden Modelle über das Internet; mit einer lokalen GGUF-Datei ist für die Inferenz kein Modelldienst nötig.

## Aufbau

| Komponente | Aufgabe |
| --- | --- |
| [`src/engine_core.hpp`](src/engine_core.hpp) | llama.cpp-Anbindung, Greedy-Tokenwahl, Chat-Prefix-Cache und Prüfung der Draft-Vorschläge |
| [`src/zero_draft.hpp`](src/zero_draft.hpp) | N-Gram-Vorschläge aus den letzten zwei bis vier Tokens |
| [`src/hardware_auto.hpp`](src/hardware_auto.hpp) | Hardwareprofil, Kontext- und Offload-Vorgaben |
| [`src/web_server.hpp`](src/web_server.hpp) | Lokaler Browser-Chat, Modell-Presets und Streaming-Endpunkte |
| [`src/core/`](src/core/) | Eigenständige CPU-Engine: GGUF, Byte-BPE, Threadpool, Rechenkerne, Transformer und blockweise Promptverarbeitung |

CMake unterstützt zusätzlich Vulkan (`PCORE_ENABLE_VULKAN`, standardmäßig an) und CUDA (`PCORE_ENABLE_CUDA`, standardmäßig aus). Dafür sind passende SDKs und Treiber nötig. Die folgenden Tests und Messungen betreffen **nur Windows x64 und CPU**, nicht GPU-Leistung oder andere Betriebssysteme.

## Messwerte und Reproduktion

Intel Core i9-14900KF, acht P-Kerne, Windows x64, CPU-Release-Build mit Clang 20.1.7. Median aus drei warmen Läufen; Modellladezeit nicht enthalten. Hauptmodell: Qwen2.5-1.5B-Instruct Q4_0. Neuronaler Draft: Qwen2.5-0.5B-Instruct Q4_0, vier Threads. Der kurze Prompt hatte 18 Tokens; beim Folgechat waren 161 von 183 Prompt-Tokens im Cache. Durchsatz zählt die Ausgabe **nach** dem ersten Token.

| Draft-Modus | Kurz: erstes Token (ms) | Kurz: Tokens/s | Folgechat: erstes Token (ms) | Folgechat: Tokens/s |
| --- | ---: | ---: | ---: | ---: |
| Aus | 42,4 | 65,8 | 55,4 | 71,5 |
| Nur N-Gram | 44,2 | 65,9 | 53,4 | **88,6** |
| N-Gram + neuronaler Draft | 43,0 | 50,5 | 59,2 | 29,1 |

Alle drei Modi erzeugten in diesen Tests dieselben Greedy-Token-IDs. Bei dieser Modellpaarung lohnte sich der zusätzliche neuronale Draft auf der CPU nicht. Das ist keine allgemeine Rangfolge für andere Prompts, Modelle oder Hardware.

**Separate Engine `pcore-core`:** Qwen2.5-0.5B-Instruct Q4_0, 65 Prompt-Tokens und acht Decode-Schritte. Die Promptverarbeitung sank von **877 auf 221 ms** (seriell gegenüber blockweise); die acht Decode-Schritte dauerten **108 bzw. 109 ms**. Die geprüften Greedy-Token-IDs blieben gleich. Das ist kein vierfacher Geschwindigkeitsgewinn für den gesamten Chat.

```powershell
curl.exe -fL 'https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_0.gguf' -o models/qwen2.5-0.5b-instruct-q4_0.gguf
cmake --build build --config Release --target pcore-chat-bench pcore-core-test pcore-core
.\build\Release\pcore-chat-bench.exe models/qwen2.5-1.5b-instruct-q4_0.gguf models/qwen2.5-0.5b-instruct-q4_0.gguf
.\build\Release\pcore-core-test.exe models/qwen2.5-0.5b-instruct-q4_0.gguf --compare-prefill
.\build\Release\pcore-core.exe models/qwen2.5-0.5b-instruct-q4_0.gguf "The future of local AI is" 32
```

`pcore-chat-bench` prüft auch den Folgechat mit und ohne Cache nach einem Abbruch nach nur einem Ausgabetoken. `pcore-core-test` prüft den Tokenizer und vergleicht serielle und blockweise Promptverarbeitung. Der Standalone-Build von `pcore-core` benötigt weder llama.cpp noch einen Download: `cl /O2 /arch:AVX2 /std:c++20 /EHsc /I src src/core/main_core.cpp /Fe:pcore-core.exe` in einer x64 Developer PowerShell.

## Lizenz und Drittanbieter

Der eigene Projektcode steht unter der [MIT-Lizenz](LICENSE). Der Chat nutzt [llama.cpp](https://github.com/ggml-org/llama.cpp) und [cpp-httplib](https://github.com/yhirose/cpp-httplib); Versionen und Offline-Build sind unter [third_party](third_party/README.md) dokumentiert. Abhängigkeiten und Modellgewichte unterliegen ihren eigenen Lizenzen.
