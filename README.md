# Citri for Muse Glimmer 1.5

Citri runs Meta's Muse Glimmer 1.5 30B in INT4 (15.69 GB) on one RX 7900 XTX, with Meta's DFlash2 drafter and the model's vision projector. On [Strata's frozen prompts](benchmark-muse-glimmer.md#stratas-frozen-prompts) it decoded **143.24 tokens/s** with DFlash2 on Python and **103.71** on English.

Throughput in tokens/s with the frozen 65,024-token prompts (59,253 Muse Glimmer tokens) in the default 256K window.

| Workload | Prefill | Decode | Prefill (DFlash2) | Decode (DFlash2) |
| --- | ---: | ---: | ---: | ---: |
| English | 1,154.3 | 42.90 | 1,148.6 | 103.71 |
| Python | 1,145.3 | 42.92 | 1,147.5 | 143.24 |

[Benchmarks](benchmark-muse-glimmer.md#stratas-frozen-prompts) · [DFlash2](benchmark-muse-glimmer.md#muse-glimmer-15-dflash2-on-the-rx-7900-xtx) · [Prefill](benchmark-muse-glimmer.md#muse-glimmer-15-prefill-on-the-rx-7900-xtx) · [Server](benchmark-muse-glimmer.md#the-server)

This repository is the `MuseGlimmer15/RX7900XTX` engine of Citri. The `citri` command, its OpenAI-compatible server and the chat UI come from the [citri core repository](https://github.com/kazuho/citri).

The same engine also selects RDNA 4 shaders on discrete AMD GPUs identified as `RADV GFX1201`, tested on the Radeon AI PRO R9700. The benchmarks above are for the RX 7900 XTX.

## Install Using Gem

Installing the gem builds the engine. It needs Ruby 3.2 or later with its development headers, Git, CMake, GNU Make, C and C++ compilers with OpenMP, Vulkan headers and loader, and `glslc` from shaderc 2025.2 or later.

```sh
gem install citri-museglimmer15-rx7900xtx
citri --engine MuseGlimmer15/RX7900XTX --listen
```

The gem brings in the `citri` gem and fetches the llama.cpp commit it pins. `citri` then serves the OpenAI-compatible endpoint at `http://127.0.0.1:8080/v1` and the chat UI at `http://127.0.0.1:8080/`.

- The first start downloads Meta's [Muse Glimmer 1.5 30B GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) into the Hugging Face cache, as llama.cpp does: the INT4 model (15.7 GB), its DFlash2 drafter (1.9 GB) and its vision projector (1.7 GB). Later starts reuse them, and offline starts use the cache. `-m meta:int4` names this default. The smaller quantizations [provided by unsloth](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) are also supported (`-m unsloth:UD-IQ2_XXS`, for example), but could be slower. `-m FILE` runs a local GGUF instead.
- DFlash2 speculative decoding and image input are on by default. `--disable-draft` and `--disable-vision` turn them off; `--draft FILE` and `--mmproj FILE` use local files.
- `--listen 9000` or `--listen HOST:PORT` choose another address. Without `--listen`, the prompt on stdin is sent as one user message; the answer goes to stdout and the reasoning to stderr.
- The server renders chats with the model's own template, returns its reasoning and tool calls, and keeps sessions in the prompt cache.
- The default context is 262,144 tokens. With the drafter and the projector the server uses 22.8 GiB of VRAM.
- `citri --engine MuseGlimmer15/RX7900XTX --help` lists the engine's options.

## Building Manually

Build from a checkout with the tools above and Rake, using the `citri` gem for the command and the chat UI:

```sh
gem install citri
git clone https://github.com/kazuho/citri-museglimmer15-rx7900xtx.git
cd citri-museglimmer15-rx7900xtx
git submodule update --init
rake
citri -I lib --engine MuseGlimmer15/RX7900XTX --listen
```

`-I lib` adds this checkout to the launcher's load path. `rake test` runs the tests. `bin/citri-engine` runs one generation with timings, for benchmarks and profiling, and `bin/citri-bench` uses it ([how to build and run them](benchmark-muse-glimmer.md#build-and-use)). `rake gem` builds the gem from the checkout.
