# Citri for Muse Glimmer 1.5

Citri runs Meta's Muse Glimmer 1.5 30B in INT4 (15.69 GB) on one RX 7900 XTX or XT, with Meta's DFlash2 drafter and the model's vision projector.

The table below shows the throughput in tokens/s on an RX 7900 XTX with [Strata's frozen 65,024-token prompts](benchmark-muse-glimmer.md#stratas-frozen-prompts) (59,253 Muse Glimmer tokens) in the default 256K window. Decode is the mean over runs at temperature 1 with different seeds (± standard deviation), as DFlash2's speed depends on the text.

| Workload | Prefill | Decode | Prefill (DFlash2) | Decode (DFlash2) |
| --- | ---: | ---: | ---: | ---: |
| English | 1,371 | 51.0 | 1,364 | 152.2 ± 11.8 |
| Python | 1,359 | 51.0 | 1,359 | 175.5 ± 13.9 |

[Benchmarks](benchmark-muse-glimmer.md#stratas-frozen-prompts) · [DFlash2](benchmark-muse-glimmer.md#muse-glimmer-15-dflash2-on-the-rx-7900-xtx) · [Prefill](benchmark-muse-glimmer.md#muse-glimmer-15-prefill-on-the-rx-7900-xtx) · [Server](benchmark-muse-glimmer.md#the-server)

Contexts of up to 1,048,576 tokens are supported on the RX 7900 XTX (24 GB), and up to 262,144 tokens on the RX 7900 XT (20 GB).

This repository is the `MuseGlimmer15/RX7900XTX` engine of Citri. The `citri` command, its OpenAI-compatible server and the chat UI come from the [citri core repository](https://github.com/kazuho/citri).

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
- `--parallel N` lets N requests run at a time, in turns of about a second; the others wait.
- `--gpu-sessions N` sets how many sessions stay in GPU memory, 1,178 MiB each at the default context. Changing between them takes about a millisecond. Others move to the prompt cache in main memory (`--cache-size`). The default is as many as fit beside the image encoder; with more, the encoder borrows the drafter's memory, and the first token after a new image comes about 0.8 s later.
- The server renders chats with the model's own template, returns its reasoning and tool calls, and keeps sessions in the prompt cache. If function calls sometimes come back as text, `--enable-tolerant-tool-calls` also accepts calls that differ from the template's format.
- The default context is 262,144 tokens. With the drafter and the projector the server uses 17.9 GiB of VRAM for one session, and about 1.6 GiB more once it has encoded an image. On an RX 7900 XTX it keeps four sessions by default and uses 21.3 GiB after startup; `--gpu-sessions 1` leaves the rest free.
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

`-I lib` adds this checkout to the launcher's load path. `rake test` runs the tests. `bin/citri-bench` measures the engine on the prompts in `benchmarks/` ([how to build and run them](benchmark-muse-glimmer.md#build-and-use)). `rake gem` builds the gem from the checkout.
