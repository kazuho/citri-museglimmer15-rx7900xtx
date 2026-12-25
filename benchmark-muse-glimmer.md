# Citri with Muse Glimmer 1.5 on the RX 7900 XTX

These measurements were taken on the `muse-glimmer` branch, from which this engine repository was split, on one Radeon RX 7900 XTX (24 GB) with Meta's Muse Glimmer 1.5 30B in INT4 (`Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`, 15.69 GB), its DFlash2 drafter (`dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`) and its vision projector (`mmproj-Muse-Glimmer-1.5-30B-INT4.gguf`), with Mesa 25.2.8 (RADV, Ubuntu 24.04's package), glslc from shaderc 2023.8 and Linux 6.11 (see "Mesa versions" below for newer Mesa). The model's own data types run throughout: int8 activations with one scale per token, INT4 weights with one scale and offset per 256, BF16 sliding-window K/V and 4-bit full-attention K/V.

## Build and use

Build with `rake`, and `rake diagnostics` for the benchmark tools. The pinned llama.cpp checkout merges upstream for the `muse-glimmer-1.5` projector type, while keeping its memory-mapped projector weights. The `citri` command comes from the core repository, checked out next to this one (see the README).

```sh
../citri/bin/citri -I lib -e MuseGlimmer15/RX7900XTX -m Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --draft dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf < prompt.txt
../citri/bin/citri -I lib -e MuseGlimmer15/RX7900XTX --listen 127.0.0.1:8080 -m Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --draft dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --mmproj mmproj-Muse-Glimmer-1.5-30B-INT4.gguf
```

`bin/citri-bench` times one completion through the engine that the server runs. It uses the installed `citri` gem, or a checkout of the core with `RUBYLIB=../citri/lib`.

- Plain text on stdin becomes one user turn in the chat template's format. `--reasoning low|medium|high|xhigh` sets the reasoning strength (8, 32, 256 or 512; default xhigh). Temperature, top-p and top-k default to the GGUF's (1.0, 0.95 and 64).
- `--draft` decodes with DFlash2, greedy or sampled: a round verifies a tree of the seven likeliest tokens, or of fifteen when they are worth the extra time (see "The likeliest tree").
- The server renders chats as the GGUF chat template does (checked byte for byte against jinja2 on the template): the system message with the reasoning strength, tool definitions and recipients. Messages the model sends to `self` become `reasoning_content`, those to `commentary` and `user` become `content`, and messages to a tool are parsed as `<atem:function_calls>` into `tool_calls`. A request sets `reasoning_effort`, also through `chat_template_kwargs`; `enable_thinking` is ignored, as the template ignores it.
- Sessions stay in the prompt cache as on main. A checkpoint holds the sliding-window rings of the target and the drafter's K/V rings; full-attention K/V stay on the GPU by position.
- With `--mmproj`, an image part becomes its embeddings between `<|image_start|>` and `<|image_end|>`, as llama.cpp's mtmd places Muse Glimmer images, at consecutive positions.
- The Qwen4 adapters (`--langfix`, `--looped`) are not part of this engine. Adaptive DFlash2 verification (`--dflash2-adaptive`) is not offered: verification costs nearly the same at every width (21.7 ms for one row, 24.0 ms for eight at 2,000 positions), and on the six prompts below it moved the average from 136.2 to 137.7 tokens/s while changing every output.

## Strata's frozen prompts

The README's figures: each fresh process read one of Strata's frozen 65,024-token trial-zero prompts (English and code, 59,253 and 59,256 tokens with Muse Glimmer's tokenizer) once, as one user turn at reasoning strength 8, the lowest Muse Glimmer has, in the default 262,144-token window. It then generated 256 tokens from there at temperature 1 (with the GGUF's top-p 0.95 and top-k 64) for each of several seeds: 20 with DFlash2 and 3 without. Prefill is the prompt evaluation; decode excludes the first token, and is the mean of the runs' rates with their standard deviation. Every run found the prompt's three secret codes.

| Workload | Prefill | Decode | Prefill (DFlash2) | Decode (DFlash2) | Tokens per round |
| --- | ---: | ---: | ---: | ---: | ---: |
| English | 1,371 | 51.01 ± 0.01 | 1,364 | 152.2 ± 11.8 | 3.86 |
| Python | 1,359 | 50.98 ± 0.06 | 1,359 | 175.5 ± 13.9 | 4.53 |

DFlash2's rate depends on how predictable the text is: when the Python mean was 148.6, single runs ranged from about 125 to 176 tokens/s. The mean of 20 has a standard error of about 2%. To judge a smaller change, compare the drafting rules on the same rounds.

Earlier versions of this table gave one greedy run each, 142.65 on Python for release 0.3.4. That release measures 118.7 ± 9.9 here, so this table's 175.5 is a gain of 48%. The steps, on Python and English: 129.3 and 108.5 with long rounds (`4520f90`), 133.8 and 109.4 with the attention of `3024677`, 142.2 and 116.2 with weights stored in 132-word tiles (the same rounds as `3024677`), 144.8 and 124.6 with the row strips of `89e5766`, which replaced those tiles, 148.6 and 127.6 with the three changes of "Waits in verification" below, 158.1 and 135.5 with those of "Waits in the drafter, the CPU and full attention" (the same rounds as the strips, 3 and then 8% shorter; release 0.3.6), and 175.5 and 152.2 mostly with "Branches" and "The likeliest tree", whose rounds emit more tokens. The strips round differently, so their runs drew other texts: a round takes 28.3 and 27.6 ms, from 29.8 and 29.3 (5 and 6% less), and the rest of the difference is the texts'. Prefill varies by about 3% between sessions; of these changes only `79d6416` altered it, from 1,307 to 1,341 tokens/s in alternating runs. Over ten variations of the prompt's last words, 0.3.4 decoded greedily at 128.0 ± 9.4 (118 to 142, the unchanged prompt being the fastest) and at 121.0 ± 10.7 at temperature 1.

`bin/citri-bench` runs the server's engine with one checkpoint, at the prompt's end; the server saves others for later turns, and its prefill reads 2 to 3% lower.

The prompts are in `benchmarks/strata/`, under Strata's MIT license. `bin/citri-bench` formats them with a fixed date in the system message, so they are the same every day. To reproduce:

```sh
for prompt in english python; do
    bin/citri-bench ordinary --prompt $prompt --label $prompt-ordinary
    bin/citri-bench dflash --prompt $prompt --label $prompt-dflash
done
```

`--temperature 0` runs once, greedily, for comparing outputs (`--expect`).

## The server

At `b0b6620` (for memory use since, see "Waits in verification"), with the drafter, the projector and the default 262,144-token context, the server used 20.4 GiB of VRAM after startup and 22.1 GiB after its first image, when it allocates the image encoder. A short chat ("What is 17*23?") decoded at 200 tokens/s and an image question at 142, after a 473-token prefill in 425 ms. A question about a 93,008-token document (this file's predecessor, twice) prefilled at 1,152 tokens/s and decoded at 118: its answer took 154 tokens, with 116 of 219 drafted tokens accepted, where at `7253c99` it took 85 tokens at 148 tokens/s, so DFlash2's rate here follows the output. The follow-up turn reused 93,163 cached tokens, processed the new turn in 177 ms and decoded at 130 (138 at `7253c99`). At `7253c99`, a raw completion matched the CLI's greedy output byte for byte from a fresh session, from the cache, and after another session had parked it, with RAM and with file checkpoints; without the drafter it matched the CLI's plain decode.

## Muse Glimmer 1.5 DFlash2 on the RX 7900 XTX

Branch `muse-glimmer` at `f9c56c6`, Meta's drafter, greedy, 200 output tokens, an 8,192-token context. Rates are emitted tokens/s.

The six prompts are three short questions, each in Muse Glimmer's chat format at reasoning strength 8 (low) and 256 (high), 188 to 260 tokens: math, "A train leaves city A at 9:00 traveling at 80 km/h toward city B, 300 km away. Another train leaves city B at 9:30 traveling toward city A at 100 km/h. A bird starts at city A at 9:00 flying at 150 km/h toward the second train, turns around instantly whenever it meets a train, and keeps flying back and forth until the trains meet. At what time do the trains meet, and how far does the bird fly in total? Explain your reasoning."; code, "Write a Python function that, given a list of meeting intervals [start, end), returns the minimum number of rooms needed so that no two overlapping meetings share a room, and also returns one valid assignment of meetings to rooms. Explain the algorithm, its complexity, and include tests for edge cases."; prose, "Why did the transition from vacuum tubes to transistors change the economics of computing so dramatically? Discuss reliability, power, manufacturing, and how these factors shaped the computer industry over the following decades." Their greedy outputs also serve as regression checks: every change below kept them byte for byte unless noted. Per-prompt rates vary by about 10% when a change alters a trajectory.

| Prompt | Before `fd05074` | `fa40a9f` | `5ca19b3` | `587a3a3` | `f9c56c6` | Tokens per round |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| code-high | 97.2 | 116.1 | 118.3 | 128.7 | 144.6 | 3.98 |
| code-low | 81.0 | 101.2 | 105.4 | 110.5 | 121.1 | 3.32 |
| math-high | 125.9 | 175.1 | 184.9 | 180.3 | 200.7 | 5.53 |
| math-low | 116.4 | 142.5 | 147.4 | 162.4 | 180.4 | 4.98 |
| prose-high | 71.5 | 81.5 | 83.3 | 94.6 | 104.1 | 2.80 |
| prose-low | 68.1 | 79.9 | 86.4 | 76.5 | 83.1 | 2.21 |

Since `a101f21` verification computes each projection as decode does, so the greedy texts diverge from earlier runs' at near-ties and the tokens per round change with them (math-high 6.22 to 5.53, prose-low 2.80 to 2.21); the time per round is the comparable figure.

### Long rounds

The drafter forecasts blocks of sixteen tokens, so a round could verify up to fifteen of its proposals. Eight rows (the last committed token and seven proposals) verify on `muse_verify_rows` in little more time than one; nine or more run as sixteen rows on `muse_verify_int8`'s matrix products:

| Rows | Mesa 25.2.8 | Mesa 26.2.4 |
| ---: | ---: | ---: |
| 1 | 22.02 ms | 21.99 ms |
| 8 | 24.24 ms | 23.91 ms |
| 16, at `99cd6d1` | 27.85 ms | 28.87 ms |
| 16, at `4520f90` | 26.33 ms | |

A proposal counts only if all before it pass too, and the product of their confidences estimates that chance. A round proposes tokens until the product falls below 0.1 (`DFlash2::MIN_SURVIVAL`). After seven, it goes on only if it is at least 0.5 (`DFlash2::LONG_SURVIVAL`): it then scores the block's other eight proposals in a second run of the drafter's output head, and verifies all fifteen, as sixteen rows cost the same however many hold proposals. In logged rounds at temperature 1, those below about 0.45 gained at most 0.2 tokens from more proposals, and those above it 1.2 to 4.1. The choice precedes the eighth draw, so that sampled output keeps the target's distribution.

The gain below compares the same rounds with stopping each at seven proposals (their accepted tokens up to seven, in the time of an eight-row round), at temperature 1 over four seeds of 400 tokens:

| Prompt | Long rounds | Mesa 25.2.8 | Mesa 26.2.4 |
| --- | ---: | ---: | ---: |
| JSON | 77% | +28.7% | +25.0% |
| math | 36% | +16.0% | +13.8% |
| code | 15% | +6.0% | +3.0% |
| prose | 1% | +1.8% | +0.3% |

At `4520f90`, on Strata's prompts with `bin/citri-bench` (20 seeds), up to sixteen rows against at most eight:

| Prompt | At most 8 rows | Up to 16 rows | |
| --- | ---: | ---: | ---: |
| Python | 118.1 ± 10.8 | 129.3 ± 12.1 | +9.5% |
| English | 103.2 ± 7.6 | 108.5 ± 8.4 | +5.1% |

The comparison on the same rounds had given 13.5% and 9.3%, so it overstates the gain, and the table above probably does too. Thresholds from 0.3 to 0.6 were within about 1% of the best on both, and on JSON, math and code.

Quantizations that `muse_verify_int8` cannot read (all but Q4_K with one scale per super-block) keep seven proposals. The tables in the sections below predate long rounds and use width 8.

### Branches

A verification's rows may branch: each row has its own cache slot, its position in the text and the set of rows it sees. This costs nothing measurable (21.03 ms for eight rows at 52,000 positions with or without branches, 24.36 ms for sixteen). When the drafter proposes fewer than seven tokens, the empty rows hold other paths through its lattice, the likeliest first, and the round runs sixteen rows if those promise at least one more token (`DFlash2::WIDE_GAIN`). The proposals are drawn and accepted as before. Where one is rejected, or all are accepted, the token drawn from the target may be a branch's, and the round goes on along it, so the output's distribution does not change (`test/dflash2_test.rb` checks it on a toy target). The K/V and features of a kept branch then move to where a chain leaves them, in 0.16 ms. Rounds with penalties do not branch.

With `bin/citri-bench` (20 seeds), against `986a3d5`:

| Prompt | Chains only | Branches | | Tokens per round | Time per round |
| --- | ---: | ---: | ---: | ---: | ---: |
| Python | 159.8 ± 14.3 | 166.3 ± 13.5 | +4.0% | 4.10 to 4.40 | 25.7 to 26.5 ms |
| English | 137.2 ± 11.7 | 147.7 ± 12.9 | +7.7% | 3.44 to 3.87 | 25.2 to 26.2 ms |

A simulation on recorded rounds, comparing each set of rows with the text that followed, had given 4.0% and 7.9%. In it, going to sixteen rows for 0.3 more tokens gave 0.8% and 4.7%, and never doing so 3.8% and 5.8%. A row behind others sums its keys in another order, so that logits differ in rounding, as they do between eight and sixteen rows, and greedy texts can part at near-ties.

### The likeliest tree

The cutoffs above (`MIN_SURVIVAL`, `LONG_SURVIVAL` and `WIDE_GAIN`) are now used only for requests with penalties, which still verify one drawn chain; `WIDE_GAIN` is gone. Other rounds draw nothing from the drafter. From the anchor alone, `DFlash2.tree` takes again and again the token with the highest chance among those that follow a token already taken, a token's chance being the product along its path. The target draws each token itself, and the round goes on while the tree holds it.

The drafter is surer than it is right: at later positions, of the tokens it gives 43% to, 23% are the target's, and of those at 91%, 62%. The chances are therefore corrected by odds = scale × odds^power, fitted to 8,500 recorded rounds of nine prompts (`DFlash2::TRUST`). Leaving a prompt out of the fit changes its simulated speed by 0.15%, and without the correction the tree is no faster than the cutoffs.

Sixteen rows run when the tokens they are expected to add exceed their extra time at the reply's tokens per ms so far. The extra time comes from the times measured at 300, 3,000, 15,000 and 56,000 positions (1.6, 1.9, 2.2 and 3.4 ms), not from a clock, so that a request always makes the same rounds.

Against the cutoffs with branches (`2950fbf`), seven short prompts, ten seeds of 400 tokens at temperature 1 and one greedy reply of up to 1,000 tokens (tokens/s):

| Prompt | Cutoffs, temp. 1 | Tree, temp. 1 | Cutoffs, greedy | Tree, greedy |
| --- | ---: | ---: | ---: | ---: |
| Code | 175.0 | 178.7 | 249.6 | 263.9 |
| Math | 237.1 | 237.2 | 278.0 | 315.6 |
| Prose | 112.8 | 115.7 | 113.0 | 121.4 |
| Japanese | 90.8 | 94.2 | 90.0 | 95.2 |
| SQL | 184.2 | 203.7 | 218.7 | 241.4 |
| Story | 103.0 | 103.4 | 105.4 | 118.7 |
| JSON | 388.7 | 389.6 | 405.6 | 395.1 |
| Mean gain | | +2.8 ± 1.0% | | +7.4% |

With `bin/citri-bench` (20 seeds) Python takes 175.5 ± 13.9 tokens/s and English 152.2 ± 11.9, from 174.7 ± 21.2 and 146.3 ± 9.1.

### What sixteen rows cost

At 52,000 positions sixteen rows took 24.7 ms where eight took 21.4. Removing each kind of step: full attention 1.6 ms of the difference, the matrices 0.9, sliding-window attention 0.5, the small steps 0.2. Full attention then runs at 61 TFLOPS, the rate of prompt batches, so that part is arithmetic. Two changes help:

- Verifications split sliding-window attention 12 ways instead of 27: eight rows take 19.66 ms from 19.75 and sixteen 21.44 from 21.59 (2,000 positions). The sums then round differently.
- Sixteen rows project the attention gate beside full attention, as fewer rows already did: 24.64 ms from 24.82 (52,000 positions), with the same output.

With the benchmark above this takes 0.1 to 0.2 ms off a round (Python 26.3 ms, English 26.0); the rates, 174.7 ± 21.2 and 146.3 ± 9.1, differ from those above mostly by the texts drawn.

Tried without enough gain: prompt batches' two-role kernel for sixteen rows (no gain with eight waves, 0.15 ms with sixteen). The drafter overstates deep branches (at the seventh token it says 11% and 6% come true), but ranking branches by corrected chances changed recorded rounds by less than about 1% either way, and learning the corrections while decoding, as the Qwen4 engine's adaptive window does, by -2.4% to +0.9%.

### What drafting costs

A forecast takes 3.53 ms, of which the output head (0.69 GB) is 0.85, and the other eight proposals of a long round 1.01 ms, of which the head is 0.87 (its rows left out of the dispatch). Looked at on recorded rounds and a 3,000-token text, not built:

- Forecasting beside the verification: the next forecast starts from the round's last token, which no row held unless every proposal was accepted, in 8% of sampled rounds.
- A head of common tokens: tokens below 32,768 and those already in the context would lose 9 to 18% of the output.
- A first pass over the head's upper two bits of each weight, then exact scores for the best: its first 128 tokens held all of 327 right tokens and 97% of the exact four best. Half the bytes take 3.10 ms for the forecast and 0.56 for the other proposals, before the second pass.

### Weight layout

Q4_K holds a scale and a minimum for each of a super-block's eight blocks, 16 bytes per 256 weights. In Muse Glimmer's INT4 files, and in unsloth's Q4_K_M drafter, the eight are equal, and the kernels need only two FP16 products. Computing those at load takes 132 words per 1,024 weights instead of 144, with the same results and 1.3 GiB less VRAM. A first version kept the tiles of 32 blocks ("132-word tiles" below); the engine, since `89e5766`, stores sixteen rows side by side at the same size (`citri_row_strips`; below). Q4_K that cannot be recoded runs from GGUF-sized tiles, with `--disable-recode`. Verification:

| Context | 8 rows, `4520f90` | 132-word tiles | `89e5766` | 16 rows, `4520f90` | 132-word tiles | `89e5766` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,365 | 24.3 ms | 22.5 ms | 21.1 ms | 26.4 ms | 24.8 ms | 23.4 ms |
| 20,000 | 25.1 ms | 23.1 ms | 21.6 ms | 27.8 ms | 25.8 ms | 24.5 ms |
| 66,229 | 27.3 ms | 24.3 ms | 22.8 ms | 31.9 ms | 28.3 ms | 27.0 ms |

`3024677` accounts for 1.2 and 2.0 ms at 66,229. Full-context attention for short batches had needed 305 VGPRs, which spilled and left room for two workgroups per WGP instead of three, and its 32 splits were too few to fill the card.

### The sixteen-row kernel

Measured with the compact tiles, before the strips: `muse_verify_int8` is above its floor. On `ffn_down` (75 MB) it takes 0.115 ms. Loading the weights in whole cache lines takes 0.093 ms, and with the sixteen matrix products of each 4,096 weights and 16 tokens added, on operands already in registers, still 0.092: the arithmetic hides behind the loads. What does not is bringing the weights into the operands' shape (sixteen rows by sixteen columns): a 128-byte line of the compact tiles holds codes of one row only, spread over 1,024 columns.

- The card runs at its 327 W limit even with one row (2.83 GHz; eight rows 2.39, sixteen 2.50), so the clock does not explain the difference between them.
- `v_dot4_i32_iu8` issues every other cycle on RDNA3 (1.53 G/s per SIMD, against 2.88 for `v_xad_u32`): the vector units reach about 75 T int8 ops/s, the matrix instructions 135. Sixteen rows need 50 to keep up with memory.
- `4520f90` builds the A operand from whole words with `unpack8`. Byte by byte, ACO spent 17 `v_perm` on each 16x16 tile to rebuild registers that already held the bytes in order.
- Shaders that use cooperative matrices are compiled for the Vulkan memory model, in which glslc marks every access to shared memory MakePointerAvailable or MakePointerVisible, and ACO then waits after each store. GLSL cannot turn this off. Removing the two flags from OpLoad, OpStore and OpCooperativeMatrixLoadKHR in the SPIR-V (NonPrivatePointer stays), and adding MakeAvailable and MakeVisible (0x6000) to the barriers' semantics instead, took sixteen rows from 26.3 to 25.7 ms with the same output, and `muse_matrix_int8` about 1% (near the noise). Since `d1f1204` a build step does this for the kernels of verification and the drafter's block (see "Waits in verification").

Slower on `ffn_down`: vector dot products with decode's access pattern (0.130 to 0.146 ms); whole-line loads staged in shared memory as int8 (0.129 to 0.150) or as raw 4-bit words (0.167 to 0.193), up to five chunks ahead; `muse_matrix_int8`'s shape for 16 tokens (0.228); and 2, 4 or 16 waves per tile.

A layout with sixteen rows side by side (each block's 16 bytes for row 0, then row 1, and so on, with the four-byte factors after the strip), so that a lane reads its own row, is in the engine since `89e5766`. It was first tried in kernels alone. The sums over `ffn_down`, gate and up, `attn_q` and `attn_output`, per layer:

| Rows | GGUF-sized tiles | 132-word tiles | Sixteen rows side by side |
| ---: | ---: | ---: | ---: |
| 1 | 0.341 ms | 0.286 ms | 0.285 ms |
| 8 | 0.370 ms | 0.345 ms | 0.331 ms |
| 16 | 0.390 ms | 0.370 ms | 0.355 ms |

For one row it needs no sum across lanes, but both layouts are at the time of their loads alone. For eight, each lane sums its row for every token against activations in scalar registers (16 waves a workgroup), without staging. Prefill's kernel was tried on it too, for 512 tokens (`ffn_down`, gate and up, `attn_q` and `attn_output`, per layer; means and standard errors of four alternating runs, output bit-identical):

| Prefill kernel | Time |
| --- | ---: |
| 132-word tiles | 5.438 ± 0.005 ms |
| Sixteen rows side by side, weights staged in shared memory as before | 5.336 ± 0.002 ms |
| Sixteen rows side by side, each lane keeping its own rows in registers (in use) | 5.191 ± 0.004 ms |

`FETCHOPT`, `FETCHFIRST` and `BANKSWIZ` did not help the last one with Mesa 25.2.8; for 26.2.4 see "Mesa versions".

The activations' layout matters too. They were stored token by token, ten words a block; storing all tokens' words for a group of 256 columns together lets a kernel load them in fewer, larger pieces. Also in kernels alone, means and standard errors of six (first two rows) and five alternating runs:

| Weights | Activations | 8 rows | 16 rows |
| --- | --- | ---: | ---: |
| 132-word tiles | by token | 0.342 ± 0.002 ms | 0.370 ± 0.003 ms |
| Sixteen rows side by side (in use) | together (in use) | 0.314 ± 0.004 ms | 0.335 ± 0.004 ms |
| 132-word tiles | by token | 0.338 ± 0.003 ms | 0.366 ± 0.003 ms |
| 132-word tiles | together | 0.339 ± 0.002 ms | 0.342 ± 0.001 ms |

In the engine the two together save 1.4 to 1.5 ms of an eight-row verification and 1.3 to 1.4 ms of a sixteen-row one. For eight rows, 0.286 ms is the time without the products.

### Waits in verification

What an eight- and a sixteen-row verification spend beside the weight loads, at 2,000 positions, found by replacing the projection kernels with variants of themselves (their outputs are then meaningless):

| Projection kernels | 8 rows (`muse_rows8`) | 16 rows (`muse_verify_int8`) |
| --- | ---: | ---: |
| as in release 0.3.5 | 21.0 ms | 23.3 ms |
| weight loads only | 19.8 ms | 21.3 ms |
| arithmetic only, on made-up weights | 9.8 ms | 17.2 ms |

Three changes since 0.3.5 remove waits. All leave the logits bit-identical:

| Verification | 8 rows | 16 rows |
| --- | ---: | ---: |
| 0.3.5 | 21.08 ms | 23.31 ms |
| `10f6b90`: the attention gate's projection runs beside attention, as only the merge after it reads the gate (up to 8 rows) | 20.87 ms | |
| `e58e4d3`: eight layers per group instead of four | 20.66 ms | |
| `d1f1204`: shared memory's visibility left to the barriers | 20.61 ms | 22.48 ms |

Larger groups also need fewer workspaces: with the drafter, the projector and the default context, the server starts with 17.9 GiB of VRAM instead of 19.1. Thirteen layers per group gained little more. Prefill's kernels gain nothing from the third change and stay as compiled.

With Mesa 26.2.4 the last two changes gain less: 21.24 ms from 21.41 for eight rows and 22.41 from 22.57 for sixteen, also bit-identically.

Tried without gain:

- Starting a projection beside the step that prepares its input, with its first weights in registers and a bounded wait for a flag: 23.0 ms for eight rows, 22.6 with less frequent polling. It worked, but the waiting waves slow the step they wait for, and Vulkan does not guarantee such a wait ends.
- Reading the next projection's weights into the cache during the small steps (plain decode): 19.15 ms from 19.20 at best, and slower with more than 0.2 GB per token.
- `muse_rows`' load pattern in the sixteen-row kernel (32 rows per workgroup, each wave loading 4 KiB of one group): 22.81 ms from 22.49 with 16 waves, 22.88 with 8.

### Waits in the drafter, the CPU and full attention

Four more changes, all bit-identical:

- `969a8a9` and `d256fde`: the drafter norms its rows in one step, skips quantizations that nothing reads, and runs independent K/V steps together. Alone on a cool card, a draft takes 3.49 ms instead of 3.65.
- `0b79aad`: the CPU polls for the end of drafts, verifications and single tokens. Waiting for the interrupt let the core enter its deepest idle state, which took 0.3 to 0.4 ms to leave (C3 on a Ryzen 7 5700G), at least twice a round.
- `79d6416`: full attention loads the codes of its next 32 positions beside the matrices of the current ones, and spreads the unpacking evenly over its waves. At 59,000 positions a layer takes 0.166 ms instead of 0.183 for eight rows, and 9.09 instead of 10.16 for a prompt batch.

How to wait, on the Python prompt with DFlash2, before `79d6416`:

| Wait | Decode | CPU time, prefill and 20 runs |
| --- | ---: | ---: |
| blocking, as before | 149.4 tokens/s | 32 s |
| naps of 0.2 ms, then polling from 1 ms before the last run's duration | 155.4 | 37 s |
| polling (the engine's) | 156.3 | 64 s |

Plain decoding gains 3% from polling (48.4 to 49.9 tokens/s). Prompt batches still block: they take about 390 ms each, and polling them measured 1,307 tokens/s against 1,306.

What full attention at 59,000 positions still costs an eight-row verification is 1.54 ms over the 13 layers, about 0.8 of it matrix instructions at the power-limited clock. Loading their operands from shared memory adds about 0.4: in wave32, ACO loads each row of a tile in two lanes, 1 KiB per tile.

Since then prompt batches also divide the waves of full attention: four score two query heads each, and four sum the values of two each, one step behind. Every tile loaded from shared memory then feeds two products instead of one. The output is bit-identical. At 59,000 positions a layer takes 7.95 ms for a prompt batch instead of 9.05, and the frozen Python prompt prefills at 1,374 tokens/s instead of 1,343 (two alternating runs each). With Mesa 26.2.4 the layer takes 8.07 ms instead of 8.19. Two details mattered:

- ACO copies a query operand at its first use and keeps the copy, so operands used again much later are held twice. Using each for both key tiles in a row freed about 100 registers.
- All waves pass the same barriers. Two separate loops, one per role, were 2.5% faster (7.75 ms), but Vulkan does not define barriers that threads reach at different places in the code.

Eight-row verifications gain nothing from this (21.91 ms either way) and keep their kernel.

**Loads of the small steps together.** The norms between the matrices, the quantizer after the fused SwiGLU and the prompt batches' norm statistics loaded their values, waited (for a reduction, or once per 64 values) and only then loaded the weights. Now values and weights load at once. An 8-row check takes 19.68 ms from 20.03; at 59,256 positions (Python, greedy) plain decoding reaches 51.2 tok/s from 50.2 and DFlash2 167.1 from 165.1, with the same output. With Mesa 26 the check takes 20.49 ms from 20.59. Without all small steps the check at 59,000 positions would take 20.4 ms where it took 21.9 before this change; the norms were 0.9 ms of that.

Tried without gain:

- Overlapping each norm with the matrix before it: not built. Dropping the wait before every norm, which gives wrong output and bounds the gain, takes the 8-row check at 20,000 positions from 20.55 to 20.15 ms. A correct version has to wait for flags between dispatches, which cost more than that where it was tried ("Waits in verification").
- The rotation of queries and keys with all its loads at once: no faster, and the output changes in the last bits.
- Full attention of prompt batches with sixteen waves per workgroup, so that a chunk is unpacked once for all sixteen query heads of a K/V head: 7.57 ms from 7.95 for the layer alone, but a whole batch takes 362.7 ms from 360.8 at 30,000 positions and 392.5 from 394.3 at 52,000.
- Full attention: two staging buffers, so that a step needs one barrier; 36 or 72 splits instead of 48; operands loaded one to four tiles ahead.
- Sliding-window attention: loading the next slots ahead (22.42 ms from 22.19 for the whole verification).
- Reading the next projection's weights beside full attention: 22.24 ms from 22.14 at best.

### Roofline

A plain read kernel (each thread loads 4, 8 or 16 bytes per step, 256-thread workgroups, 30-150 MB per dispatch over 2.4 GB of random data, so nothing is reused from the Infinity Cache) streams 880-913 GB/s: about 1 us per dispatch plus 885 GB/s per byte. `diagnostics/bench-read-bandwidth --repeat 8 --sweep` gives up to 880 GB/s (lane stride 4 B). This replaces the 740-780 GB/s used before, which timed one dispatch together with its 80 us submission and readback. A round reads the target's 14.92 GB of weights and the drafter's 2.46 GB once: **19.6 ms at 885 GB/s**. At 30470c0 a math-low round takes about 30.9 ms: verification 23.6, drafting 6.6 and feature transfer 0.75.

### How it is measured

Timestamps around each dispatch distort small ops. A dependent empty dispatch costs 0.6 us without them and 1.2-2 us with them, and the first op after a large projection shows 5-9 us because the timestamps charge it with the projection's drain; uninstrumented, an empty op after a 150 MB stream adds under 1 us. (The previous version of this section blamed evicted code and parameters; the same pipeline that had just run shows the same 5 us, so that was wrong.) Each component below is therefore the drop in uninstrumented time when its dispatches are removed from the schedule. The parts add up to the measured total, and removing every dispatch leaves the fixed host and submission cost.

To reproduce, run `diagnostics/muse-components MODEL.gguf DRAFT.gguf [decode] [verify] [draft]`. It prints each component's drop, bytes, rate and floor, then the host share (every dispatch removed), the sum of the parts, and the projections and small ops each removed together. The context is 2,000 tokens of `diagnostics/muse-components.txt` (the main branch's benchmark.md, kept byte for byte). `LIST=1` prints each schedule's dispatch labels, and `DROP=label,...` times one removal. The kernel ablations below use `diagnostics/shaders/tile_matvec_ablation.comp` and `muse_rows_ablation.comp`, built by `rake diagnostics`; the header of each file gives the `bench-muse-matrix` command. This harness times verification at 23.97 ms, but verification inside a math-low round measured 22.94 ms. The difference has not been examined.

### Drafter fixes since `ce2f421`

As main's Qwen4 drafter does, the drafter now runs on the target's device and gathers the committed rows from the target's tap groups on the GPU (`af745ee`), and a forecast copies only the anchor's embedding and a few words. The eight head rows run on `muse_verify_rows8` instead of the sixteen-row `muse_verify_int8` (`f9c56c6`). A round's drafting fell from 6.6 to 4.6 ms (a drafter run 4.45 ms) and verification from 23.6 to 22.9 ms (no tap readback), with unchanged outputs: the six-prompt average rose from 125.5 (`587a3a3`) to 139.0 tokens/s.

### Per component at `1f66d1a`, 2,000 positions

Each time is the drop in uninstrumented time when that component's dispatches are removed. Rates are the component's bytes over that time. Floors are the bytes at 885 GB/s. Plain decode and verification read the same 14.99 GB: 14.91 GB of target weights and 88 MB of K/V. A drafter run reads 2.42 GB.

| Component | Bytes | Plain decode | Verification, width 8 | Floor |
| --- | ---: | ---: | ---: | ---: |
| gate+up | 7.78 GB | 9.40 ms, 828 GB/s | 10.57 ms, 736 GB/s | 8.79 ms |
| ffn_down | 3.89 GB | 5.05 ms, 769 GB/s | 5.24 ms, 741 GB/s | 4.39 ms |
| Q, K, V, gate | 1.69 GB | 2.06 ms, 824 GB/s | 2.50 ms, 679 GB/s | 1.91 ms |
| attn_output | 0.80 GB | 1.04 ms, 767 GB/s | 1.20 ms, 664 GB/s | 0.90 ms |
| output head | 0.76 GB | 0.85 ms, 893 GB/s | 0.99 ms, 762 GB/s | 0.85 ms |
| attention, 39 sliding + 13 full layers | 88 MB | 0.63 ms, 140 GB/s | 1.02 ms, 87 GB/s | 0.10 ms |
| norm units, 3 per layer | | 0.54 ms | 0.79 ms | |
| SwiGLU and input quantization | | 0.28 ms | 0.49 ms | |
| other small ops (rotary, cache, Q/K norms, input and head ops) | | 0.31 ms | 0.88 ms | |
| host and submission (all dispatches removed) | | 0.24 ms | 0.27 ms | |
| sum of parts | | 20.39 ms | 23.96 ms | |
| **measured** | 14.99 GB | **21.65 ms, 692 GB/s (46.2 tokens/s)** | **23.97 ms, 626 GB/s** | **16.95 ms** |

The verification parts add up to its total. Plain decode's parts leave 1.26 ms that shows only when categories are removed together. Removing every projection at once saves 18.92 ms, against 18.39 ms for the five removed one by one. Removing every small op at once saves 2.30 ms, against 1.77 ms. Together with the host share, the two groups account for 21.46 ms of the 21.65. The likely cause is the cost of about 940 dependent dispatch boundaries (about 1.1 us each), but this is not verified.

| Drafter run | Bytes | Measured | Rate | Floor |
| --- | ---: | ---: | ---: | ---: |
| output head, target's, 8 rows (`muse_verify_rows8`) | 756 MB | 1.05 ms | 723 GB/s | 0.85 ms |
| gate+up, 5 layers, 16 rows (`muse_verify_swiglu`) | 748 MB | 1.15 ms | 650 GB/s | 0.84 ms |
| ffn_down, 16 rows (`muse_verify_int8`) | 374 MB | 0.63 ms | 596 GB/s | 0.42 ms |
| BF16 conv projections and selector (`muse_verify_f16`) | 225 MB | 0.34 ms | 660 GB/s | 0.25 ms |
| fc, Q, K, V, attn_output (`muse_verify_int8`) | 316 MB | 0.66 ms | 482 GB/s | 0.36 ms |
| op 0 (norm, one workgroup per row) | | 0.21 ms | | |
| attention | | 0.21 ms | | |
| feature gather, quantization, rotary, top 16 and selector | | 0.33 ms | | |
| host and submission | | 0.07 ms | | |
| **measured** (all projections together 3.73 ms, all small ops 0.65 ms) | 2.42 GB | **4.37 ms** | **554 GB/s** | **2.73 ms** |

(Removing the drafter's `muse_norm_scalar` makes the run 0.08 ms slower, probably because the data that later ops depend on changes; it is counted as zero.)

### Why each component is below the floor

- **Decode projections (`tile_matvec`).** `diagnostics/bench-muse-matrix TILE=1 TOKENS=8 LAYERS=16 REPEATS=48`, less the 1.7 us share of submission: on ffn_down the kernel's weight and activation loads alone take 86.3 us, the same as a plain stream of the 74.8 MB (85.6 us). The full kernel takes 97.3 us. The whole gap is vector arithmetic that the loads do not hide (11%). On attn_q and attn_output the loads alone run at the floor (17-18 us) and the arithmetic adds about 5 us (25%). The output head (202,048 short rows) reaches the floor, so the loss grows with row length and with few workgroups, but the mechanism within the kernel is not isolated. gate+up has not been ablated separately.
- **Verification projections (`muse_verify_rows`, 8 rows).** The ffn_down ablation (measured at `ce2f421`): a plain stream of the bytes takes 85.6 us, the kernel's weight loads alone 89, with staged activations 91 and the full kernel 101. Arithmetic that is not hidden is again the largest part (11%), followed by the load pattern (4%, about 14 us more on SwiGLU's two interleaved matrices) and the staging (2%). Q, K, V and gate (679 GB/s) and attn_output (664) lose more because each dispatch adds about 5 us to only 15-30 us of reading. Rejected causes: row placement in memory, load width, the grid's partial last round, two-chunk prefetch, and activations from registers without shared memory.
- **Drafter projections at 16 rows (`muse_verify_int8`).** Its loads alone are as slow as the whole kernel: each instruction reads 16-byte pieces of sixteen rows, not whole lines. fc, Q, K, V and attn_output (482 GB/s) are small tensors (K and V are 3.8 MB per layer), so the per-dispatch fill and drain dominate them.
- **Attention.** A layer reads about 1.7 MB of K/V, 2 us at the floor. A dispatch takes 12 us in decode and 20 us in verification: the work runs as dependent splits and a merge over few workgroups, so the time is latency, not bandwidth.
- **Norm units and quantization.** They move kilobytes, so the time is the latency of their dependent dispatches. `muse_norm_scalar` runs each norm in one 1,024-thread workgroup so that its sums are bit-identical to the reference order. Memory is idle during all small ops: within one queue every barrier waits for all earlier work, so no weight read can run beside them.

### What is left

A math-low round takes about 27.6 ms against a 19.6 ms floor (verification plus one drafter run):

- Verification projections, 3.7 ms over their floor, mostly unhidden arithmetic.
- Small ops, 3.2 ms in verification and 0.65 ms in the drafter, while memory idles. Main's `experiment/weight-stream` streamed the next weights on a second queue (a synthetic loop gained 27%, Qwen4 decode about 3.5%).
- Drafter projections, 1.1 ms over their floor: the 16-row kernel's load pattern, and the small tensors.
- Attention splits are not a lever: 16, 32 and 64 splits give the same verification time within 0.3 ms.

### Changes

- `a101f21`, `006fe35`: `muse_verify_rows` reads compact tiles as decode's `tile_matvec` does (lane l takes block l of each chunk, whole lines per load) and computes blocks as `quant_dot` does, with two rows per wave sharing each activation block, the workgroup's activations staged in shared memory, and each chunk's weight words loading during the previous chunk's arithmetic. The block factors round with one binary16 multiply (RoundingModeRTE). Its dot products run on the vector units, which bind at 16 rows, so the drafter keeps `muse_verify_int8` (its matrix products).
- `587a3a3`: the query, key, value and gate projections of one input run without barriers between them (66 to 47 us per layer).
- `fd05074` projects verification windows and the drafter's block with `muse_verify_int8`, which reads each weight once for up to 16 rows. `diagnostics/bench-muse-matrix` times it with `LAYERS=16`; a single tensor stays in the 96 MB Infinity Cache.
- `53260e2` and `5ca19b3`: attention queries load at once, and short batches build them in registers.
- `76eeb83` runs the fused norm units in verification rows, with bit-identical results.
- `fa40a9f` injects the prompt tail's features without forecasting (1.4 drafter runs per round to one).
- `697e744`, `87f3d9e`: the SwiGLU output's quantization takes each token's maximum from atomic maxima (op 34).
- `d492488`, `a9a4b33`: the drafter's BF16 tensors on FP16 matrix instructions, its RMS norm, and its output head on `muse_verify_int8`.
- `13f680e` keeps an unjoined op's operands live until the next barrier.

## Muse Glimmer 1.5 prefill on the RX 7900 XTX

Branch `muse-glimmer` at `3d2250d`, INT4 Q4_K checkpoint (15.69 GB), the model's own data types (int8 activations with one scale per token, INT4 weights with one scale and offset per 256, BF16 sliding-window K/V, 4-bit full-attention K/V), batch 512, greedy, one run each with `diagnostics/muse-completion MODEL PROMPT 1`.

| Context | Prefill at `24c946e` | Prefill at `3d2250d` | Target (peak clock) | Target (power-limited clock) |
| --- | ---: | ---: | ---: | ---: |
| 2K | 905 | 1,364 | ~2,550 | ~2,100 |
| 20K | 636 | 1,257 | ~2,430 | ~2,000 |
| 64K | 553 | 1,152 | ~2,240 | ~1,900 |

### Roofline

`diagnostics/bench-matrix-peak` measures 129.1 TFLOPS for FP16 and 135.4 T ops/s for int8 matrix instructions, with operands in registers; it runs at about 3.07 GHz and 250 W. Kernels that move data reach the card's 327 W power cap and run at about 2.53 GHz (sampled from `pp_dpm_sclk` and `power1_average` during `diagnostics/bench-muse-matrix`), which scales the int8 peak to about 112.7 T ops/s. Sequential reads run at 737 GB/s ([read rates](#read-rates-on-the-rx-7900-xtx)). On RDNA3 matrix and VALU instructions issue from the same SIMD, so their cycles add.

Per 512-token batch the projections are 25.8 T int8 ops: 191 ms at the peak clock, about 229 ms at the power-limited one. Attention is 0.4 / 1.8 / 4.2 TFLOP at 2K / 20K / 64K, 3 / 14 / 32 ms at the FP16 peak. Weight reads (about 15 GB per batch, 20 ms at 737 GB/s) overlap the products. Activations between kernels approach zero once quantization and SwiGLU live in matrix epilogues.

### Where a 20K batch goes

About 407 ms per batch (`CITRI_PROFILE_PROMPT=1`, with `CITRI_JOIN_ALL=1` to serialize the dispatches; the kernel benchmarks below agree):

| Part | Measured | Floor | Limit |
| --- | ---: | ---: | --- |
| Projections | ~323 ms | ~229 ms | 77–86 T ops/s against 112.7 |
| Full-attention layers (13) | 43 ms (3.30 ms each) | ~11 ms | additive costs, below |
| Sliding-window layers (39) | 15 ms (0.381 ms each) | ~4 ms | as full attention, with a copy instead of dequantization |
| Per-token ops | ~25 ms | near 0 | quantization 7.6 + 6.2 + 2.0, prepare 4.7, merge 1.9, rotary 1.6 |

`diagnostics/bench-muse-matrix MODEL TENSOR` times one projection for 512 tokens: `ffn_gate` takes 1.59–1.61 ms (84.8–85.9 T ops/s), `ffn_down` 1.75–1.78 ms (76.6–77.8), `attn_output` 0.39 ms, `attn_q` 0.37 ms, and `attn_k` or `attn_v` 0.15 ms (11 T ops/s, eight workgroups; they run without barriers beside Q and the gate). Per 256-column group a wave issues 128 int8 matrix instructions (4,096 cycles at 32 each) and 455 VALU instructions: the fold of int32 sums into FP32 (about 190, the minimum for this formulation) and unpacking and addresses (about 250). Without staging the kernel reaches 97.8 T ops/s. The remaining 12% is load latency: ACO copies prefetched registers at any branch join or loop phi, which needs `s_waitcnt vmcnt(0)` right after the loads, or sinks the loads below the matrix instructions. `ffn_down` and `attn_output` have 208 workgroups for about 144 resident slots and lose about another 10%.

`FULL=1 diagnostics/bench-muse-attention 20000 muse_prompt_attention_full` times a full-attention layer; ablations add up: matrix instructions with operands in registers 1.84 ms (pure matrix cycles about 1.38 ms), shared-memory operand loads +0.61 ms (each 16×16 tile feeds one matrix instruction, and the eight waves of a workgroup read the same tiles), softmax +0.40 ms and 4-bit dequantization +0.42 ms, 3.27 ms in all against 3.30 measured. The kernel uses 240 VGPRs, the most for six waves per SIMD.

### Re-measured at `6536d61`

The prompt batch has not changed since `3d2250d`: 18,619 tokens of this file prefill at 1,212 tokens/s with a 262,144-token context (1,264 with 32,768), and 93,008 tokens at 1,022, with or without the drafter. Timestamps (`CITRI_PROFILE=1 CITRI_PROFILE_PROMPT=1 CITRI_JOIN_ALL=1`, about 21K positions) put a 512-token batch at 446 ms, 424 ms uninstrumented: `muse_matrix_swiglu` 178 ms, the other projections 178 ms, full attention 51 ms, sliding attention 14.6 ms and the per-token ops 25 ms. Dispatches here take milliseconds, so timestamps cost about 1 ms per batch.

Removing dispatches, as for decode, does not work here: the parts add up to 562 ms against 424, because the clock follows the data at the power limit. A batch runs at 2,550 MHz and 275 W; without the per-token ops (so the projections multiply garbage) it runs at 2,737 MHz at the same power. `muse_matrix_int8` on `ffn_down` alone runs at 71.6 T ops/s, 2,547 MHz and 273 W, while `diagnostics/bench-matrix-peak` (operands in registers) reaches 130 T ops/s at about 200 W. The projections' data movement (shared-memory staging, unpacking, loads) costs twice: issue slots, and the power that lowers the clock.

Where a projection's time goes, for 512 tokens at `e6814e3` (`diagnostics/bench-muse-matrix MODEL TENSOR muse_matrix_ablationN`, `LAYERS=16`; the ablations are in `diagnostics/shaders/muse_matrix_ablation.comp`):

| Variant | `ffn_gate` (624 workgroups) | `ffn_down` (208 workgroups) |
| --- | ---: | ---: |
| whole kernel | 1.586 ms, 85.8 T ops/s | 1.778 ms, 76.5 T ops/s |
| global loads, no shared-memory stores | 1.546 ms | 1.713 ms |
| no staging (no loads, no stores) | 1.446 ms | 1.618 ms |
| matrix products and the fold only | 1.362 ms, 99.9 T ops/s | 1.546 ms, 88.0 T ops/s |
| staging alone, no products | 0.301 ms | 0.257 ms |

The matrix core runs at 95% of the matrix peak at its clock (about 2.42 GHz). Staging costs about 10% and the tile loads from shared memory about 5%, and they do not overlap the products: on RDNA3 the matrix instructions issue on the same SIMD. `ffn_down` and `attn_output` (6,656 rows, 208 workgroups) lose about 12% more in the partial second round: a workgroup uses 240 VGPRs and 39 KB of shared memory, so a WGP holds three, 144 on the card. Until `e6814e3` the stage fetch sat behind a branch, and the compiler waited for its loads at the join; fetching the last stage again instead gained 4-6% with bit-identical outputs, and prefill rose to 1,253 tokens/s at 18,619 tokens and 1,052 at 92,857. Double-buffering the stages in shared memory (64-column stages, one barrier per stage, 42 KB) was bit-identical but 5-10% slower: twice the barriers, and the compiler moved the prefetch below them.

llama.cpp's Vulkan backend (upstream `a5377922f`, `llama-bench -dev Vulkan1 -fa 1`) is slower on the same checkpoint: 906-934 tokens/s for a 512- or 2,048-token batch at an empty context and 727-818 at 20,480, against Citri's 1,364 and 1,257.

### Changes

- `6b61a7f` prompt attention computes S^T = K Q^T and O^T = V^T P^T so that the softmax stays in registers, maps ring slots without integer division and pads shared rows against bank conflicts; sliding-window rings hold BF16 values in FP16 in tile order (a sliding layer 1.37 → 0.444 ms).
- `acfe60b` projections run on int8 matrix instructions with exact int32 group sums and fold once per 256 columns (`ffn_gate` 2.09 → 1.61 ms).
- `a3afc3a` gate, up, SwiGLU and the statistics of its quantization run as one kernel; quantization reduces a token's statistics once instead of in every workgroup (about 36 → 16 ms per batch).
- `5f49f6b` chunks every row sees skip masking (full layer 3.83 → 3.34 ms).
- `9edf4eb` prompt batches merge attention splits per head (6.6 → 1.9 ms per batch).
- `3d2250d` the projection loop unrolls by group (VALU per group 668 → 455).

Tried without gain: one dispatch for Q/K/V/gate (the barrier-free dispatches already overlap), 64-row tiles (with Mesa 25.2; see "Mesa versions"), token-adjacent workgroup order, a two-way K split (+6% on `ffn_down` alone), 512-column raw staging with coalesced fetch (building the int8 A operand element by element costs four `v_perm` per matrix instruction), a shared-memory double buffer with one barrier per stage, `ACO_DEBUG=nosched`, stripping `MakePointerVisible` from `coopMatLoad` (about 1%), exp2 in the softmax (1–2%, not bit-identical), skipping settled rescales, 16 waves per attention workgroup (all sixteen query heads of a K/V head share each staged chunk: 3.763 → 4.086 ms per full layer at 20K, 10.07 → 11.13 ms at 60K, a sliding layer 0.415 → 0.532 ms; at 240 VGPRs a WGP then holds one workgroup, 16 waves instead of 24), balanced dequantization tasks (VALU 1,003 → 854 per chunk, no time change) and prefetching the next chunk's cache words (256 VGPRs, five waves).

### Mesa versions

From Mesa 25.3, RADV runs compute shaders that use shared memory in CU mode instead of WGP mode ([`dd2f34c7772`](https://gitlab.freedesktop.org/mesa/mesa/-/commit/dd2f34c7772), "radv: use CU mode when LDS is used"), and its compiler also handles the staging options from #2 well. The two favour different int8 matrix kernels: before 25.3, the 128-row tile is the faster; from 25.3, the 64-row tile with `FETCHOPT`, `FETCHFIRST` and `BANKSWIZ`. So the engine builds both (`muse_matrix_int8` and `muse_matrix_swiglu`, and their `_64` variants) and picks one at startup from the Vulkan driver's ID and version (`MuseGlimmer.cu_mode?`, read through `Compute.driver`). In CU mode, prompt batches of more than 16 tokens also build their attention queries in registers (the `_short` kernels), which was 2.0% faster there and 1.1% slower before 25.3.

Python prefill at 65,536 tokens of context (`bin/citri-bench ordinary --prompt python`), with each kernel alone and with the engine at `b0b6620` (which adds the prompt batches' norm units); 25.3.0 was built from source and 26.2.4 ran in an Ubuntu 26.04 container, on the same card:

| Mesa | 128-row tile | 64-row tile | Engine at `b0b6620` |
| --- | ---: | ---: | ---: |
| 25.2.8 | 1,308 | 879 | 1,320.5 |
| 25.3.0 | 1,167 | 1,181 | 1,201.2 |
| 26.2.4 | 1,171 | 1,192 | 1,225.3 |

Outputs are identical between the tiles and to the previous kernel on each driver, and decode is unchanged. Even with the faster kernel, prefill is 7–9% slower with Mesa 25.3 and later than with 25.2.8 on this card.

The strips of `89e5766` against the 132-word tiles, both built and run in the Mesa 26.2.4 container (prefill: means of two runs with the 64-row tile; verification at 8 / 16 rows; rounds: Strata's prompts, 20 runs each):

| Mesa 26.2.4 | 132-word tiles | `89e5766` |
| --- | ---: | ---: |
| Prefill, 2,362 tokens | 1,243 | 1,316 |
| Prefill, 20,284 tokens | 1,302 | 1,369 |
| Prefill, 59,256 tokens | 1,180 | 1,234 |
| Verification at 2,366 | 22.3 / 24.6 ms | 21.7 / 22.6 ms |
| Verification at 66,229 | 24.2 / 28.3 ms | 23.6 / 26.2 ms |
| Round, Python | 29.7 ms | 28.5 ms |
| Round, English | 29.3 ms | 28.1 ms |
| DFlash2, Python | 144.0 ± 12.9 | 146.3 ± 12.7 |
| DFlash2, English | 121.2 ± 9.8 | 126.8 ± 8.3 |
| Plain decode, Python | 47.7 | 48.4 |

With the strips, the 128-row tile is still the slower there (1,234, 1,288 and 1,165 tokens/s at the three lengths), and so is the 64-row tile without its options (1,313 at 20,284 tokens, from 1,348). `BANKSWIZ` no longer helps measurably (1,357 without it). `muse_rows` is bit-identical across its token counts there too.

### Next

- Projection prefetch that the compiler cannot defeat (about 40 ms per batch), for example a hand-scheduled inner loop.
- A two-way K split for `ffn_down` and `attn_output` (about 7 ms per batch).
- Dequantizing full-attention K/V to FP16 once per batch, so that the kernel copies instead (about 2–3 ms per batch).
- The per-token norm and quantization passes (about 25 ms per batch).

## Read rates on the RX 7900 XTX

`bin/citri-bench memory` (see "Lane and stride measurements" in the Qwen4/RX7900XTX engine's benchmark.md) times one dispatch together with its submission and readback. Re-measured on 2026-12-19, its sequential vec4 layout gave 734.8 to 738.7 GB/s over four wave64 runs:

| Access pattern | Default wave64, GB/s | Requested wave32, GB/s |
|---|---:|---:|
| Sequential vec4 reads | 739 | 751 |
| Contiguous scalar reads | 773 | 764 |
| Eight 64 MiB regions, consecutive lanes rotate between regions | 621 | 662 |
| Eight regions, 16 adjacent lanes read each region | 669 | 755 |
| Eight regions, 32 adjacent lanes read each region | 725 | 756 |
| Eight regions, 64 adjacent lanes read each region | 775 | 696 |
| Four active lanes per wave, adjacent words | 213 | 214 |
| Sixteen active lanes per wave, adjacent words | 554 | 574 |

The card itself streams faster: with eight reads per submission (`diagnostics/bench-read-bandwidth --repeat 8`) and 30-150 MB per dispatch, a plain read kernel reaches 880-913 GB/s, about 1 us per dispatch plus 885 GB/s per byte. The decode and DFlash2 sections use 885 GB/s; the prefill roofline above predates this and uses 737.
