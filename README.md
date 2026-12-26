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

The first start downloads Meta's [Muse Glimmer 1.5 30B GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) into the Hugging Face cache: the INT4 model (15.7 GB), its DFlash2 drafter (1.9 GB) and its vision projector (1.7 GB). Later starts reuse them, also offline.

On an RX 7900 XTX, the server keeps four sessions of up to 262,144 tokens in GPU memory by default and uses 21.3 GiB after startup, and about 1.6 GiB more once it has encoded an image. Other sessions move to main memory.

The main options are:

- `-m MODEL`: the model to run. `meta:int4` is the default. The smaller quantizations [provided by unsloth](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) (`-m unsloth:UD-IQ2_XXS`, for example) are downloaded too, but could be slower. A path runs a local GGUF.
- `--listen [HOST:]PORT`: listen on another address. Without `--listen`, `citri` answers one prompt from stdin; the answer goes to stdout and the reasoning to stderr.
- `--context-size N`: the longest session, in tokens (default 262,144, or less to fit in GPU memory).
- `--parallel N`: answer up to N requests at a time, in turns of about a second (default 1).
- `--gpu-sessions N`: keep N sessions in GPU memory (default: as many as fit beside the image encoder). With 1, the server uses 17.9 GiB.
- `--cache-size MIB`: main memory for the other sessions (default 4,096).
- `--draft FILE`, `--mmproj FILE`: use a local drafter or vision projector.
- `--disable-draft`, `--disable-vision`: run without speculative decoding or image input.
- `--enable-tolerant-tool-calls`: also accept function calls that differ from the template's format, if they sometimes come back as text.

`citri --engine MuseGlimmer15/RX7900XTX --help` lists all options.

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
