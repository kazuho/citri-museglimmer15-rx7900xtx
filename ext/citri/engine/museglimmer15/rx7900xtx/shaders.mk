.DEFAULT_GOAL := all
.PHONY: all
CFLAGS ?= -O2 -Wall -Wextra

build:
	mkdir -p $@

LLAMA_SRC = deps/llama.cpp
all: build/iq-tables.bin

build/iq-tables: ext/citri/engine/museglimmer15/rx7900xtx/iq-tables.c $(LLAMA_SRC)/ggml/src/ggml-common.h | build
	$(CC) $(CFLAGS) -I$(LLAMA_SRC)/ggml/src $< -o $@

build/iq-tables.bin: build/iq-tables
	$< > $@

# The kernels Muse Glimmer loads (see lib/citri/engine/museglimmer15/rx7900xtx).
SHADERS = decode_muse decode_muse_prompt dflash2_top16 muse_attention muse_attention_prompt muse_features \
    muse_expand_codes muse_matrix_f16 muse_matrix_f16_swiglu muse_matrix_int8 muse_matrix_int8_64 muse_matrix_swiglu muse_matrix_swiglu_64 muse_matrix_int8_64u52 muse_matrix_int8_64u156 muse_matrix_swiglu_64u52 muse_move_rows muse_norm muse_norm_scalar muse_prompt_attention muse_prompt_attention4 muse_prompt_attention4_short \
    muse_prompt_attention_full muse_prompt_attention_full_short muse_prompt_attention_short muse_rows1 muse_rows2 muse_rows4 muse_rows8 muse_rows_swiglu1 muse_rows_swiglu2 muse_rows_swiglu4 muse_rows_swiglu8 muse_selector muse_verify_f16 muse_verify_int8 \
    muse_verify_rows2 muse_verify_rows4 muse_verify_rows8 muse_verify_rows_swiglu2 muse_verify_rows_swiglu4 muse_verify_rows_swiglu8 \
    muse_verify_swiglu prepare prepare_prompt prompt_attention qwen4_backbone_wmma qwen4_verify_partial \
    tile_matvec tile_prompt
all: $(addprefix build/,$(addsuffix .spv,$(SHADERS)))

# Verification and the drafter's block pass data through shared memory across
# barriers alone, and gain from saying so (see the script).
RUBY ?= ruby
RELAX = ext/citri/engine/museglimmer15/rx7900xtx/relax-shared-memory.rb

build/decode_muse.spv: shaders/decode.comp shaders/sampling_ops.glsl shaders/token_dispatch.glsl shaders/wave_sum64.glsl | build
	glslc --target-env=vulkan1.3 -DMUSE -O $< -o $@

build/decode_muse_prompt.spv: shaders/decode.comp shaders/sampling_ops.glsl shaders/token_dispatch.glsl shaders/wave_sum64.glsl | build
	glslc --target-env=vulkan1.3 -DMUSE -DPROMPT -O $< -o $@

build/dflash2_top16.spv: shaders/dflash2_top16.comp | build
	glslc --target-env=vulkan1.3 -O $< -o $@

build/muse_attention.spv: shaders/muse_attention.comp shaders/token_dispatch.glsl | build
	glslc --target-env=vulkan1.3 -O $< -o $@

build/muse_attention_prompt.spv: shaders/muse_attention.comp shaders/token_dispatch.glsl | build
	glslc --target-env=vulkan1.3 -DPROMPT -O $< -o $@

build/muse_features.spv: shaders/muse_features.comp | build
	glslc --target-env=vulkan1.3 -O $< -o $@

build/muse_expand_codes.spv: shaders/muse_expand_codes.comp | build
	glslc --target-env=vulkan1.3 -O $< -o $@

build/muse_matrix_f16.spv: shaders/muse_matrix_f16.comp shaders/compact_dot.glsl shaders/private_words.glsl shaders/qwen4_matrix_half.glsl shaders/tile_dot.glsl | build
	glslc --target-env=vulkan1.3 -O $< -o $@

build/muse_matrix_f16_swiglu.spv: shaders/muse_matrix_f16.comp shaders/compact_dot.glsl shaders/private_words.glsl shaders/qwen4_matrix_half.glsl shaders/tile_dot.glsl | build
	glslc --target-env=vulkan1.3 -DSWIGLU -O $< -o $@

build/muse_matrix_int8.spv: shaders/muse_matrix_int8.comp shaders/private_words.glsl | build
	glslc --target-env=vulkan1.3 -O $< -o $@

build/muse_matrix_swiglu.spv: shaders/muse_matrix_int8.comp shaders/private_words.glsl | build
	glslc --target-env=vulkan1.3 -DSWIGLU -O $< -o $@

# The 64-row tile for RADV from Mesa 25.3 (MuseGlimmer.matrix_rows).
build/muse_matrix_int8_64.spv: shaders/muse_matrix_int8.comp shaders/private_words.glsl | build
	glslc --target-env=vulkan1.3 -DROWS=64 -DFETCHOPT -DFETCHFIRST -DBANKSWIZ -O $< -o $@


build/muse_matrix_swiglu_64.spv: shaders/muse_matrix_int8.comp shaders/private_words.glsl | build
	glslc --target-env=vulkan1.3 -DSWIGLU -DROWS=64 -DFETCHOPT -DFETCHFIRST -DBANKSWIZ -O $< -o $@

build/muse_move_rows.spv: shaders/muse_move_rows.comp | build
	glslc --target-env=vulkan1.3 -O $< -o $@

build/muse_norm.spv: shaders/muse_norm.comp | build
	glslc --target-env=vulkan1.3 -O $< -o $@

build/muse_norm_scalar.spv: shaders/muse_norm_scalar.comp | build
	glslc --target-env=vulkan1.3 -O $< -o $@

build/muse_prompt_attention.spv: shaders/muse_prompt_attention.comp | build
	glslc --target-env=vulkan1.3 -O $< -o $@

build/muse_prompt_attention4.spv: shaders/muse_prompt_attention.comp | build
	glslc --target-env=vulkan1.3 -DWAVES=4 -O $< -o $@

build/muse_prompt_attention4_short.spv: shaders/muse_prompt_attention.comp $(RELAX) | build
	glslc --target-env=vulkan1.3 -DREGISTER_QUERIES -DWAVES=4 -O $< -o $@.strict
	$(RUBY) $(RELAX) $@.strict $@

build/muse_prompt_attention_full.spv: shaders/muse_prompt_attention.comp $(RELAX) | build
	glslc --target-env=vulkan1.3 -DROLES -DFULL_CACHE -O $< -o $@.strict
	$(RUBY) $(RELAX) $@.strict $@

build/muse_prompt_attention_full_short.spv: shaders/muse_prompt_attention.comp $(RELAX) | build
	glslc --target-env=vulkan1.3 -DREGISTER_QUERIES -DFULL_CACHE -O $< -o $@.strict
	$(RUBY) $(RELAX) $@.strict $@

build/muse_prompt_attention_short.spv: shaders/muse_prompt_attention.comp $(RELAX) | build
	glslc --target-env=vulkan1.3 -DREGISTER_QUERIES -O $< -o $@.strict
	$(RUBY) $(RELAX) $@.strict $@

build/muse_rows1.spv: shaders/muse_rows.comp | build
	glslc --target-env=vulkan1.3 -DTOKENS=1 -O $< -o $@

build/muse_rows2.spv: shaders/muse_rows.comp | build
	glslc --target-env=vulkan1.3 -DTOKENS=2 -O $< -o $@

build/muse_rows4.spv: shaders/muse_rows.comp | build
	glslc --target-env=vulkan1.3 -DTOKENS=4 -O $< -o $@

build/muse_rows8.spv: shaders/muse_rows.comp | build
	glslc --target-env=vulkan1.3 -DTOKENS=8 -O $< -o $@

build/muse_rows_swiglu1.spv: shaders/muse_rows.comp | build
	glslc --target-env=vulkan1.3 -DSWIGLU -DTOKENS=1 -O $< -o $@

build/muse_rows_swiglu2.spv: shaders/muse_rows.comp | build
	glslc --target-env=vulkan1.3 -DSWIGLU -DTOKENS=2 -O $< -o $@

build/muse_rows_swiglu4.spv: shaders/muse_rows.comp | build
	glslc --target-env=vulkan1.3 -DSWIGLU -DTOKENS=4 -O $< -o $@

build/muse_rows_swiglu8.spv: shaders/muse_rows.comp | build
	glslc --target-env=vulkan1.3 -DSWIGLU -DTOKENS=8 -O $< -o $@

build/muse_selector.spv: shaders/muse_selector.comp | build
	glslc --target-env=vulkan1.3 -O $< -o $@

build/muse_verify_f16.spv: shaders/muse_verify_f16.comp $(RELAX) | build
	glslc --target-env=vulkan1.3 -O $< -o $@.strict
	$(RUBY) $(RELAX) $@.strict $@

build/muse_verify_int8.spv: shaders/muse_verify_int8.comp shaders/private_words.glsl $(RELAX) | build
	glslc --target-env=vulkan1.3 -O $< -o $@.strict
	$(RUBY) $(RELAX) $@.strict $@

build/muse_verify_rows2.spv: shaders/muse_verify_rows.comp shaders/compact_dot.glsl shaders/private_words.glsl shaders/tile_dot.glsl | build
	glslc --target-env=vulkan1.3 -DTOKENS=2 -O $< -o $@

build/muse_verify_rows4.spv: shaders/muse_verify_rows.comp shaders/compact_dot.glsl shaders/private_words.glsl shaders/tile_dot.glsl | build
	glslc --target-env=vulkan1.3 -DTOKENS=4 -O $< -o $@

build/muse_verify_rows8.spv: shaders/muse_verify_rows.comp shaders/compact_dot.glsl shaders/private_words.glsl shaders/tile_dot.glsl | build
	glslc --target-env=vulkan1.3 -DTOKENS=8 -O $< -o $@

build/muse_verify_rows_swiglu2.spv: shaders/muse_verify_rows.comp shaders/compact_dot.glsl shaders/private_words.glsl shaders/tile_dot.glsl | build
	glslc --target-env=vulkan1.3 -DSWIGLU -DTOKENS=2 -O $< -o $@

build/muse_verify_rows_swiglu4.spv: shaders/muse_verify_rows.comp shaders/compact_dot.glsl shaders/private_words.glsl shaders/tile_dot.glsl | build
	glslc --target-env=vulkan1.3 -DSWIGLU -DTOKENS=4 -O $< -o $@

build/muse_verify_rows_swiglu8.spv: shaders/muse_verify_rows.comp shaders/compact_dot.glsl shaders/private_words.glsl shaders/tile_dot.glsl | build
	glslc --target-env=vulkan1.3 -DSWIGLU -DTOKENS=8 -O $< -o $@

build/muse_verify_swiglu.spv: shaders/muse_verify_int8.comp shaders/private_words.glsl $(RELAX) | build
	glslc --target-env=vulkan1.3 -DSWIGLU -O $< -o $@.strict
	$(RUBY) $(RELAX) $@.strict $@

build/prepare.spv: shaders/prepare.comp shaders/token_dispatch.glsl | build
	glslc --target-env=vulkan1.3 -O $< -o $@

build/prepare_prompt.spv: shaders/prepare.comp shaders/token_dispatch.glsl | build
	glslc --target-env=vulkan1.3 -DPROMPT -O $< -o $@

build/prompt_attention.spv: shaders/prompt_attention.comp | build
	glslc --target-env=vulkan1.3 -O $< -o $@

build/qwen4_backbone_wmma.spv: shaders/qwen4_dense_wmma.comp shaders/compact_dot.glsl shaders/private_words.glsl shaders/qwen4_matrix_half.glsl shaders/tile_dot.glsl | build
	glslc --target-env=vulkan1.3 -DCOMPACT_BACKBONE -O $< -o $@

build/qwen4_verify_partial.spv: shaders/tile_matvec.comp shaders/compact_dot.glsl shaders/private_words.glsl shaders/tile_dot.glsl | build
	glslc --target-env=vulkan1.3 -DTOKEN_TILE=8 -DPARTIAL_WINDOW -O $< -o $@

build/tile_matvec.spv: shaders/tile_matvec.comp shaders/compact_dot.glsl shaders/private_words.glsl shaders/tile_dot.glsl | build
	glslc --target-env=vulkan1.3 -O $< -o $@

build/tile_prompt.spv: shaders/tile_matvec.comp shaders/compact_dot.glsl shaders/private_words.glsl shaders/tile_dot.glsl | build
	glslc --target-env=vulkan1.3 -DTOKEN_TILE=8 -O $< -o $@

build/muse_matrix_int8_64u52.spv: shaders/muse_matrix_int8.comp shaders/private_words.glsl | build
	glslc --target-env=vulkan1.3 -DROWS=64 -DFETCHOPT -DFETCHFIRST -DBANKSWIZ -DSTAGES_CONST=52 -DUNROLL_GROUPS -O $< -o $@

build/muse_matrix_int8_64u156.spv: shaders/muse_matrix_int8.comp shaders/private_words.glsl | build
	glslc --target-env=vulkan1.3 -DROWS=64 -DFETCHOPT -DFETCHFIRST -DBANKSWIZ -DSTAGES_CONST=156 -DUNROLL_GROUPS -O $< -o $@

build/muse_matrix_swiglu_64u52.spv: shaders/muse_matrix_int8.comp shaders/private_words.glsl | build
	glslc --target-env=vulkan1.3 -DSWIGLU -DROWS=64 -DFETCHOPT -DFETCHFIRST -DBANKSWIZ -DSTAGES_CONST=52 -DUNROLL_GROUPS -O $< -o $@
