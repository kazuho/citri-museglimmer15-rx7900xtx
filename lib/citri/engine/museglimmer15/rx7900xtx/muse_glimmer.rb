require_relative 'base'
require_relative 'graph'
require_relative 'sampling'

class Citri::Engine::MuseGlimmer15::RX7900XTX
  # Single-sequence Muse Glimmer text decode: a dense trunk whose layers repeat
  # three sliding-window layers with rotary positions and one full-attention
  # layer without them. Quantized matrices use the compact tile layout,
  # except the formats that read GGUF blocks directly (a nil layout).
  class MuseGlimmer < Graph
    TILES = %w[IQ2_XXS IQ2_XS IQ2_S IQ3_XXS IQ3_S IQ4_XS Q8_0 Q4_K IQ1_S IQ1_M Q3_K Q2_K Q5_K Q6_K].to_h do |type|
      layout = %w[Q2_K Q3_K IQ1_S IQ1_M].include?(type) ? nil : :compact
      [type, [32 + GGUF::TYPES.index(type), layout]]
    end.freeze
    # Q4_K whose super-blocks each have one scale and minimum, in strips of
    # sixteen rows (Weights' :strips) that kernels of their own read:
    # muse_rows, muse_verify_int8 and muse_matrix_int8. GGUF's type 15 is
    # Q8_K, which files never hold.
    STRIP_FORMAT = 32 + 15
    # Formats whose blocks qwen4_backbone_wmma scales (prompt batches).
    BACKBONE_FORMATS = %w[Q4_K Q5_K Q6_K Q8_0 IQ4_XS IQ2_XXS IQ2_XS IQ2_S IQ3_XXS IQ3_S].map { |type| TILES.fetch(type).first }.freeze
    # llama.cpp normalizes the attention and FFN outputs with this epsilon.
    POST_NORM_EPS = 1e-8
    # Within a group, a layer's last norm unit also prepares the next layer's
    # input; between groups that takes more steps, and each group has its own
    # workspace. A group is one storage buffer, of at most 4 GiB: eight layers
    # take 2.8 GiB with a 1M context (3.0 when Q4_K is not recoded). The
    # drafter reads at most one layer's input per group; Meta's, every twelfth.
    LAYERS_PER_GROUP = 8
    # Sliding-window caches hold this many positions beyond the window, so
    # that rows written ahead (verification, prompt batches) overwrite none of
    # the positions an earlier row still sees.
    RING_SLACK = 512

    # Prompt attention tiles cover this many positions.
    PROMPT_TILE = 2048
    PROMPT_PARTIAL_BYTES = 64 * 1024**2

    # Layer groups run prompt batches of `batch` tokens; the head runs one.
    # The head returns the greedy token, `candidates` top-k pairs of token
    # and capped logit, or (with neither) the raw logits.
    def self.groups(model, capacity, greedy: true, batch: 1, candidates: 0)
      count = model.metadata.fetch('muse-glimmer.block_count')
      graphs = (0...count).step(LAYERS_PER_GROUP).map do |first|
        new(model, first...[first+LAYERS_PER_GROUP,count].min, capacity, batch: batch)
      end
      graphs << new(model, [], capacity, logits: true, greedy: greedy, candidates: candidates)
    end

    def initialize(model, layers, *args, batch: 1, candidates: 0, **kwargs)
      raise ArgumentError, "prompt batches must be at most #{RING_SLACK} tokens" if batch > RING_SLACK
      @last_layer = layers.to_a.last
      @session_layers = layers.to_a
      @candidates = candidates
      @norm_units = []
      @branch_ops = {}
      super(model, layers, *args, batch: batch, **kwargs)
      # Decode runs the fused sequence; prompt schedules keep the generic ops.
      @dispatches = fuse_norm_units(@dispatches, @resolve)
      mark_independent_projections
    end

    # The penalties and, for each row, the recent tokens they apply to: none
    # without a history. The head serves every request, so they are inputs.
    def write_penalties(arena, sampling, history, ids)
      penalties = [sampling&.presence_penalty || 0.0, sampling&.repetition_penalty || 1.0].pack('e2')
      unless history
        row = "\xff".b*(4*Sampling::HISTORY) + penalties
        arena[@penalty_input*4, row.bytesize*ids.size] = row*ids.size
        return
      end
      rows = ids.map do |id|
        history = (history + [id]).last(Sampling::HISTORY)
        unique = history.uniq
        unique.fill(0xffffffff, unique.size...Sampling::HISTORY).pack('L<*') + penalties
      end
      data = rows.join
      arena[@penalty_input*4,data.bytesize] = data
      history
    end

    private

    # Consecutive projections of one quantized input into separate outputs
    # need no barrier between them.
    def mark_independent_projections
      @dispatches.each_cons(2) do |a, b|
        next unless [a, b].all? { |kernel, _, _| kernel.is_a?(Integer) && kernel >= KERNELS.size }
        pa, pb = a[2], b[2]
        next unless pa[0, 2] == pb[0, 2] && pa[2] != pb[2] && pa[6].zero? && pb[6].zero?
        a[3] = true
      end
    end

    # Prompt projections of one input (Q/K/V/gate, FFN gate and up) run
    # without barriers between them, so that the small K and V products
    # share the GPU with the others.
    PROMPT_PROJECTIONS = %w[muse_matrix_int8 muse_matrix_int8_64 muse_matrix_swiglu muse_matrix_swiglu_64 muse_matrix_int8_64u52 muse_matrix_int8_64u156 muse_matrix_swiglu_64u52 muse_matrix_f16 muse_matrix_f16_swiglu muse_verify_int8 muse_verify_swiglu muse_verify_f16 qwen4_backbone_wmma tile_prompt qwen4_verify_partial muse_verify_rows2 muse_verify_rows4 muse_verify_rows8 muse_rows2 muse_rows4 muse_rows8].freeze
    def build_prompt_schedule
      # Each schedule (the prompt batch, verification widths) fuses its own.
      @fused_stats = {}
      @peak_of = {}
      @packed = packed_inputs
      @expanded_for = @expanded_until = nil
      @unjoined_ops = @dispatches.select { |kernel, _, _, unjoined| kernel == 0 && unjoined }.to_h { |_, _, a| [a.object_id, true] }
      super
      specialize_prompt_ops
      return if ENV['CITRI_JOIN_ALL'] == '1'
      @prompt_dispatches.each_cons(2) do |a, b|
        next unless [a, b].all? { |op| PROMPT_PROJECTIONS.include?(@prompt_kernels.key(op[0])&.first) }
        pa, pb = a[1].unpack('L16'), b[1].unpack('L16')
        next unless pa[0, 2] == pb[0, 2] && pa[2] != pb[2] && pa[6].zero? && pb[6].zero?
        next if [pb[0], pb[1], pb[6], pb[7]].include?(pa[2])
        a[4] = true
      end
    end

    # Each generic op runs in a pipeline of its own (decode_muse_prompt with
    # FIXED_OP), whose code is that op's alone: the first workgroups after a
    # weight stream fetch it from memory (CITRI_MUSE_FIXED_OPS=0 keeps one
    # pipeline for all).
    def specialize_prompt_ops
      return if ENV['CITRI_MUSE_FIXED_OPS'] == '0'
      generic = @prompt_kernels[['decode_muse_prompt', nil, nil]]
      return unless generic
      @prompt_dispatches.each do |op|
        next unless op[0] == generic
        start = op[1].unpack1('L')
        code = @shared_opcodes&.[](start) || @prompt_params.unpack1('L', offset: (start - @prompt_base/16)*64)
        op[0] = prompt_kernel('decode_muse_prompt', [code + 1, 0])
      end
    end

    # llama.cpp's defaults for keys some converters leave out: rotary width
    # the key width, sliding-window layers the full layers' rotary base.
    META_DEFAULTS = { 'rope.dimension_count' => 'attention.key_length', 'rope.freq_base_swa' => 'rope.freq_base' }.freeze
    def meta(key)
      @model.metadata.fetch("muse-glimmer.#{key}") do
        raise KeyError, "key not found: \"muse-glimmer.#{key}\"" unless META_DEFAULTS.key?(key)
        meta(META_DEFAULTS[key])
      end
    end
    def input_width = @emb
    def extra_inputs = @penalty_input ? [[@penalty_input, Sampling::HISTORY+2]] : []

    # Sampling sees the scaled and capped logits, as llama.cpp's sampler does.
    def select_output(greedy)
      if @candidates.positive?
        scale, cap = meta('logit_scale'), meta('final_logit_softcapping')
        record(0, (@output_size+63)/64, 23, @output, @output_size, bits(scale), bits(cap))
        @penalty_input = alloc(Sampling::HISTORY+2)
        record(0, 1, 42, @output, @penalty_input)
      end
      return super if @candidates.zero?
      n = @output_size
      pairs = 0
      loop do
        groups = (n+255)/256
        dest = alloc(groups*@candidates*2)
        record(0, groups, 32, @output, dest, n, @candidates, pairs)
        @output = dest
        n = groups*@candidates
        pairs = 1
        break if groups == 1
      end
      @output_size = @candidates*2
    end
    def decode_shader = 'decode_muse'
    def attention_shader = 'muse_attention'
    def tile_formats = TILES
    def weight_layout(tensor) = strips?(tensor) ? :strips : super
    def projection_format(tensor) = strips?(tensor) ? STRIP_FORMAT : super
    def projection_shader(first, second)
      return super unless first == STRIP_FORMAT
      raise 'gate and up need the same format' unless [0, first].include?(second)
      second.zero? ? 'muse_rows1' : 'muse_rows_swiglu1'
    end

    def projection_layout(cols, rows, first, second)
      if first != second && second.nonzero? && [first, second].include?(STRIP_FORMAT)
        raise ArgumentError, "#{@model.path} has Q4_K in only one of an FFN's gate and up, which share a kernel: it needs --disable-recode"
      end
      kernel, groups = super
      [kernel, first == STRIP_FORMAT ? rows/32 : groups]
    end

    # The kernels read strips in vectors of four words.
    def weight(name)
      @words = (@words + 15) & ~15 unless @owner || @weights.key?(@layer ? "blk.#{@layer}.#{name}" : name)
      super
    end
    WAVE32 = (%w[tile_matvec qwen4_backbone_wmma muse_matrix_int8 muse_matrix_int8_64 muse_matrix_swiglu muse_matrix_swiglu_64 muse_matrix_int8_64u52 muse_matrix_int8_64u156 muse_matrix_swiglu_64u52 muse_matrix_f16 muse_matrix_f16_swiglu muse_verify_int8 muse_verify_swiglu muse_verify_f16 muse_prompt_attention muse_prompt_attention4 muse_prompt_attention_full muse_prompt_attention_short muse_prompt_attention4_short muse_prompt_attention_full_short] + [1, 2, 4, 8].flat_map { |t| %w[muse_verify_rows muse_verify_rows_swiglu muse_rows muse_rows_swiglu].map { |name| "#{name}#{t}" } }).freeze
    def variant_loader(shader) = WAVE32.include?(shader) ? :add_wave32_variant : super
    # Matrix prompt attention stages each K/V chunk for this many query heads.
    def prompt_attention_waves = 8
    def prompt_attention_kernel = 'muse_prompt_attention'
    def noncausal? = false

    PROMPT_SHADERS = %w[decode_muse_prompt muse_attention_prompt prepare_prompt].freeze
    def prompt_shader(kernel) = PROMPT_SHADERS.fetch(kernel)

    # Op 10 reads the residual, the weighted branch and the branch's RMS factor.
    # Op 10 reads the residual, the weighted branch and the branch's RMS
    # factor; the head ops read and write their own rows.
    HEAD_FIELDS = { 10 => [1,2,3,4], 11 => [1,2,3,6], 23 => [1], 24 => [1,2,4,6], 26 => [1,2,3,4,6], 27 => [1,2,3,5,6], 34 => [1,2,3,5,6], 30 => [1,2], 31 => [1,2,3,5], 33 => [1,2,3,5,6,10],
                    28 => [1,3], 29 => [1,3], 32 => [1,2], 42 => [1,2] }.freeze
    def token_fields(op) = HEAD_FIELDS.fetch(op) { super }

    # Attention advances q, the partials and the position.
    def prompt_fields(kernel, args)
      return [0,3,4] if kernel == 1
      super
    end

    # The kernels that fuse a gate and up pair's SwiGLU and the statistics of
    # its quantization.
    SWIGLU_KERNELS = { 'muse_matrix_int8' => 'muse_matrix_swiglu', 'muse_matrix_int8_64' => 'muse_matrix_swiglu_64', 'muse_matrix_int8_64u52' => 'muse_matrix_swiglu_64u52', 'muse_matrix_f16' => 'muse_matrix_f16_swiglu' }.freeze

    # A projection's path in prompt schedules: :verify_f16, :verify
    # (schedule_verify_projection), :partial, :tile (the generic tiles), or
    # the matrix shader of 128-token panels. prepare_prompt_workspace reserves
    # the buffers of the path that schedule_projection takes.
    def projection_route(first, second, args)
      rows = args[9]
      # The drafter's BF16 tensors, expanded to FP16 at load.
      if @batch.between?(2, 16) && first == 1 && second.zero? && (args[3] % 64).zero? && (rows % 16).zero? &&
         args[6].zero? && args[7].zero? && ENV['CITRI_MUSE_VERIFY_TILE'] != '1'
        return :verify_f16
      end
      # Strips have kernels for 2 to 16 rows and for whole panels.
      if first == STRIP_FORMAT
        raise 'gate and up need the same format' unless [0, first].include?(second)
        return :verify if @batch.between?(2, 16)
        raise ArgumentError, "prompt batches must be at most 16 tokens or a multiple of 128, not #{@batch}" unless (@batch % 128).zero? && (rows % 128).zero?
        if MuseGlimmer.matrix_rows == 64
          # Hand-scheduled prefetch: constant stages + unrolled group loop
          # removes the loop phi ACO copies prefetched registers at.
          if ENV['CITRI_PF_UNROLL'] != '0' && [6656, 19968].include?(args[3])
            return "muse_matrix_int8_64u#{args[3]/128}"
          end
          return 'muse_matrix_int8_64'
        end
        return 'muse_matrix_int8'
      end
      # muse_verify_rows reads every compact format (gate and up sharing
      # one) for up to eight rows.
      if @batch.between?(2, 8) && first >= 32 && [0, first].include?(second) && (args[3] % 256).zero? &&
         (rows % 32).zero? && args[7].zero? && ENV['CITRI_MUSE_VERIFY_TILE'] != '1' && ENV['CITRI_MUSE_VERIFY_ROWS'] != '0'
        return :verify
      end
      # Verification widths under eight read each weight once for all rows.
      return :partial if @batch < 8
      unless (@batch % 128).zero? && (rows % 128).zero? && (args[3] % 64).zero? &&
             BACKBONE_FORMATS.include?(first) && [0, first].include?(second)
        return :tile
      end
      # FP16 products of the weights expanded with their block scales
      # (CITRI_MUSE_BACKBONE=1 selects qwen4_backbone_wmma for comparison).
      if ENV['CITRI_MUSE_BACKBONE'] || (args[3] % 128).nonzero? then 'qwen4_backbone_wmma'
      else 'muse_matrix_f16'
      end
    end

    # The op 26 after a gate and up pair (the statistics of its SwiGLU
    # output's quantization) when the pair's matrix shader fuses them, else
    # nil. Temporaries recur across layers: pair the projection with the op
    # 26 that follows it.
    def swiglu_stats_op(shader, args)
      return unless SWIGLU_KERNELS.key?(shader) && ENV['CITRI_MUSE_SWIGLU'] != '0'
      sequence = prompt_operations
      at = sequence.index { |op| op[2].equal?(args) }
      stats_op = at && sequence[at+1..].find { |k, _, a| k.is_a?(Integer) && k.zero? && a[1] == args[2] }
      stats_op if stats_op && stats_op[2][0] == 26 && stats_op[2][2..5].all?(&:zero?)
    end

    # RADV_ID: VK_DRIVER_ID_MESA_RADV. From Mesa 25.3, RADV runs shaders that
    # use shared memory in CU mode (dd2f34c7772) instead of WGP mode.
    RADV_ID = 3
    CU_MODE_MESA = (25 << 22) | (3 << 12)

    # Whether this process's Vulkan driver, which is the same for every AMD
    # GPU it opens, runs prompt kernels in CU mode.
    def self.cu_mode?
      return @cu_mode unless @cu_mode.nil?
      @cu_mode = begin
        id, version = Compute.driver(nil)
        id == RADV_ID && version >= CU_MODE_MESA
      rescue ArgumentError, RuntimeError
        false
      end
    end

    # The int8 matrix kernel's rows per workgroup. In CU mode the 64-row tile
    # with its staging options is faster, else the 128-row tile (Python
    # prefill on an RX 7900 XTX, 64 against 128 rows: 879 against 1,308
    # tokens/s on Mesa 25.2.8, 1,181 against 1,167 on 25.3.0, 1,192 against
    # 1,171 on 26.2.4).
    def self.matrix_rows = @matrix_rows ||= cu_mode? ? 64 : 128

    # Whether prompt batches of more than 16 tokens build their sliding-window
    # attention queries in registers too (the _short kernels, REGISTER_QUERIES), as #2
    # does: in CU mode, prefill was 2.0% faster with them, and before 25.3,
    # 1.1% slower (Mesa 26.2.4 and 25.2.8 on an RX 7900 XTX).
    def self.register_queries? = cu_mode?

    # Projections of 128-token panels use matrix cores (int8 for Q4_K with
    # one scale per super-block, else FP16). Gate and up run as two products
    # whose rows are then combined.
    def schedule_projection(kernel, groups, args)
      first, second = @variants.key(kernel)
      rows = args[9]
      route = projection_route(first, second, args)
      case route
      when :verify_f16
        params = args.dup
        params[12] = @batch
        @prompt_dispatches << [prompt_kernel('muse_verify_f16', [first, 0]), params.pack('L16'), rows/16, 1]
        return
      when :verify then return schedule_verify_projection(first, second, args)
      when :partial
        params = args.dup
        params[14] = @batch
        @prompt_dispatches << [prompt_kernel('qwen4_verify_partial', [first, second]), params.pack('L16'), groups, 1]
        return
      when :tile then return super
      end
      shader = route
      matrix = prompt_kernel(shader, [first, 0])
      op_args = args
      if shader == 'muse_matrix_f16'
        args = args.dup
        args[0] = expanded_codes(args[1], args[3])
      end
      tile = shader.start_with?('muse_matrix_int8_64') ? 64 : 128
      if second.zero?
        @prompt_dispatches << [matrix, args.pack('L16'), rows/tile, @batch/128]
        @expanded_until = @prompt_dispatches.size
        return
      end
      # The FFN's gate and up products, SwiGLU and the statistics of its
      # quantization run as one kernel; the op 26 that follows is dropped.
      # Placement sees op 26's statistics live from op 26 on, so the kernel
      # writes them to a prompt-only buffer, which the op 30 after op 26
      # reads instead.
      if (stats_op = swiglu_stats_op(shader, op_args))
        stats = @swiglu_stats.fetch(rows)
        params = args.dup
        params[10], params[11] = stats, @strides.fetch(stats)
        @prompt_dispatches << [prompt_kernel(SWIGLU_KERNELS.fetch(shader), [first, 0]), params.pack('L16'), rows/(tile/2), @batch/128]
        @expanded_until = @prompt_dispatches.size
        @fused_stats[stats_op[2].object_id] = [stats_op[2][6], stats]
        return
      end
      gate, up = @gate_up_rows.fetch(rows)
      [[gate, args[4]], [up, args[5]]].each do |out, weight|
        params = args.dup
        params[2], params[4], params[5] = out, weight, 0
        @prompt_dispatches << [matrix, params.pack('L16'), rows/tile, @batch/128]
      end
      @expanded_until = @prompt_dispatches.size
      prompt_op(0, (rows + 63) / 64, [3, gate, up, args[2], rows] + [0]*11, 0, @batch)
    end

    # muse_matrix_f16's activations: the codes of the Q8 blocks at qx as
    # binary16 in one buffer, which projections right after the expansion
    # that read the same blocks share (each dispatch has a barrier after it
    # unless the next one reads none of its output).
    def expanded_codes(qx, cols)
      return @expanded if @expanded_for == qx && @expanded_until == @prompt_dispatches.size
      @prompt_dispatches << [prompt_kernel('muse_expand_codes'), ([qx, @expanded, cols/32] + [0]*13).pack('L16'), (cols/32+63)/64, @batch]
      @expanded_for = qx
      @expanded
    end

    # Verification widths and the drafter's block: muse_verify_int8 reads
    # each weight once for up to 16 token rows. Gate and up run as one
    # SwiGLU dispatch that also writes the statistics of the op 26 after it.
    def schedule_verify_projection(first, second, args)
      rows = args[9]
      params = args.dup
      params[12] = @batch
      strips = first == STRIP_FORMAT
      packed = @packed.fetch(args[1], 0)
      # Verification widths: muse_rows (muse_verify_rows for the other
      # formats) runs decode's arithmetic for the smallest of its token
      # counts that covers the batch. Its integer dot products run on
      # the vector units, which bind at 16 rows (the drafter's block), where
      # muse_verify_int8's matrix products are faster. CITRI_MUSE_VERIFY_ROWS=0
      # selects muse_verify_int8 throughout.
      rows_kernel = rows_tokens && "#{strips ? 'muse_rows' : 'muse_verify_rows'}#{'_swiglu' unless second.zero?}#{rows_tokens}"
      rows_groups = rows/(strips ? 32 : 8)
      if second.zero?
        params[10] = @peak_of.fetch(args[1], 0)
        if rows_kernel
          @prompt_dispatches << [prompt_kernel(rows_kernel, [first, packed]), params.pack('L16'), rows_groups, 1]
          return
        end
        @prompt_dispatches << [prompt_kernel('muse_verify_int8', [first, packed]), params.pack('L16'), rows/16, 1]
        return
      end
      sequence = prompt_operations
      at = sequence.index { |op| op[2].equal?(args) }
      stats_op = at && sequence[at+1..].find { |k, _, a| k.is_a?(Integer) && k.zero? && a[1] == args[2] }
      stats_op = nil unless stats_op && stats_op[2][0] == 26 && stats_op[2][2..5].all?(&:zero?)
      raise 'expected the quantization statistics of the SwiGLU output' unless stats_op
      # The quantization after it (no norm) needs only each token's absolute
      # maximum, which the workgroups combine with an atomic maximum; op 34
      # then quantizes from it, and the projection that reads the result
      # clears it for the next layer.
      peaks = @verify_peaks.fetch(rows)
      params[10] = peaks
      @prompt_dispatches << [prompt_kernel(rows_kernel || 'muse_verify_swiglu', [first, packed]), params.pack('L16'), rows_kernel ? rows_groups : rows/8, 1]
      @fused_stats[stats_op[2].object_id] = [stats_op[2][6], peaks, :peak]
    end

    def pack_fields(qx, width) = @packed.key?(qx) ? [qx, @packed[qx], width] : []

    # The token count of the muse_rows or muse_verify_rows kernel for the
    # batch, or nil where muse_verify_int8 runs.
    def rows_tokens = @batch <= 8 && ENV['CITRI_MUSE_VERIFY_ROWS'] != '0' ? [2, 4, 8].find { |t| t >= @batch } : nil

    # For the verification widths, the quantized inputs that only strip
    # projections read, each with the number of tokens whose activations lie
    # together there (see muse_rows): the kernels load them in fewer, larger
    # pieces. They fit where the tokens' Q8 blocks would go.
    def packed_inputs
      return {} unless @batch.between?(2, 16) && ENV['CITRI_MUSE_PACK'] != '0'
      readers = @dispatches.select { |kernel, _, _| kernel.is_a?(Integer) && kernel >= KERNELS.size }.group_by { |_, _, args| args[1] }
      direct = @dispatches.select { |kernel, _, _| kernel == :direct }.flat_map { |_, _, args| args[1].unpack('L*') }
      readers.select do |qx, ops|
        size = @strides.fetch(qx)*@batch
        direct.none? { |word| word >= qx && word < qx+size } &&
          ops.all? { |kernel, _, args| (key = @variants.key(kernel)) && key.first == STRIP_FORMAT && projection_route(*key, args) == :verify }
      end.transform_values { rows_tokens || 16 }
    end

    def prompt_op(kernel, groups, args, first, count)
      # Op 33 reduces a token's statistics in every workgroup, which is
      # cheap for one token; prompt batches run op 30 once per token, then
      # op 27.
      if kernel.zero? && args[0] == 33
        x, b, factor, norm_weight, stats, qx, blocks, eps, width, scale = args[1, 10]
        if @redirected_stats&.first == stats && @redirected_stats.last == :peak
          peaks = @redirected_stats[1]
          @redirected_stats = nil
          @peak_of[qx] = peaks
          prompt_op(0, groups, [34, x, b, factor, norm_weight, peaks, qx, *pack_fields(qx, width)].then { |a| a + [0]*(16-a.size) }, first, count)
          return
        end
        prompt_op(0, 1, [30, stats, scale, blocks, eps, width] + [0]*10, first, count)
        prompt_op(0, groups, [27, x, b, factor, norm_weight, scale, qx, *pack_fields(qx, width)].then { |a| a + [0]*(16-a.size) }, first, count)
        return
      end
      if kernel.zero? && (fused = @fused_stats&.[](args.object_id))
        @redirected_stats = fused
        return
      end
      if kernel.zero? && args[0] == 30 && @redirected_stats&.first == args[1]
        _, stats, blocks = @redirected_stats
        args = args.dup
        args[1] = stats
        args[3] = blocks if blocks
        @redirected_stats = nil
      end
      before = @prompt_dispatches.size
      super
      # Ops decode runs without a barrier after them (the V cache write and
      # the query rotation, whose outputs the next ops do not read) run so in
      # prompt schedules too.
      @prompt_dispatches.last[4] = true if @unjoined_ops&.key?(args.object_id) && @prompt_dispatches.size == before+1
    end

    # Matrix prompt attention covers a sliding-window ring in one split and
    # a full cache in splits of FULL_SPLIT slots. Batches of up to 16 rows
    # (verification, the drafter's block) split the cache SHORT_SPLITS ways,
    # so that enough workgroups share the work; shorter ones pad to 16 rows.
    # The RX 7900 XTX holds 144 of these workgroups at a time. A full cache
    # gets 192 (96 for up to eight rows, whose workgroups take twice the
    # heads): 32 splits left processors idle, and 72 cost more to merge.
    FULL_SPLIT = 8192
    SHORT_SPLITS = 32
    SHORT_FULL_SPLITS = 48
    # A full cache longer than FULL_SPLITS fixed splits (262,144 positions)
    # splits the positions a batch has written instead, as short batches do:
    # fixed splits there would mostly be empty, and their partials would
    # leave room for fewer prompt rows per pass.
    FULL_SPLITS = 32
    def matrix_prompt_attention? = (@batch % 16).zero? || @batch < 16
    def written_splits?(args) = args[10].zero? && @batch > 16 && matrix_prompt_attention? &&
                                (@capacity + FULL_SPLIT - 1) / FULL_SPLIT > FULL_SPLITS
    def prompt_split(args)
      positions = args[10].zero? ? @capacity : args[10]
      short = args[10].zero? ? SHORT_FULL_SPLITS : SHORT_SPLITS
      return ((positions + short - 1) / short + 31) / 32 * 32 if @batch <= 16
      return args[10] unless args[10].zero?
      matrix_prompt_attention? ? FULL_SPLIT : PROMPT_TILE
    end
    def prompt_tiles(args)
      return FULL_SPLITS if written_splits?(args)
      ((args[10].zero? ? @capacity : args[10]) + prompt_split(args) - 1) / prompt_split(args)
    end
    def prompt_partial_stride(args) = args[6] * args[7] * prompt_tiles(args) * (args[5] + 2)

    # The prompt rows whose attention partials one buffer holds at a time.
    def prompt_partial_slots(stride)
      slots = (PROMPT_PARTIAL_BYTES / (stride * 4)).clamp(1, @batch)
      matrix_prompt_attention? ? [slots / 16 * 16, 16].max : slots
    end

    # The prompt parameters follow the arena's last reservation, so reserve
    # the prompt-only buffers before scheduling.
    def prepare_prompt_workspace
      # muse_matrix_f16's activations (reserved before the prompt parameters,
      # which follow the arena's words).
      if (@batch % 128).zero? && @weights.each_value.any? { |_, t, _| t.dims.size == 2 && BACKBONE_FORMATS.include?(TILES[t.type]&.first) && !strips?(t) }
        @expanded ||= reserve(@batch * [meta('feed_forward_length'), @emb].max / 2)
      end
      @gate_up_rows = {}
      @swiglu_stats = {}
      @verify_peaks = {}
      # Attention partials outlive this schedule's preparation: schedules
      # with the same stride and slot count (the verification widths, all
      # at sixteen slots) share them, as only one runs at a time. A buffer
      # per width took 1.2 GiB more over the layer groups.
      @prompt_partials ||= {}
      @dispatches.each do |kernel, _, args|
        next unless kernel.is_a?(Integer)
        if kernel == 1
          stride = prompt_partial_stride(args)
          slots = prompt_partial_slots(stride)
          @prompt_partials[[stride, slots]] ||= begin
            buffer = reserve(stride * slots)
            @strides[buffer] = stride
            @partial_slots[buffer] = slots
            buffer
          end
        elsif kernel >= KERNELS.size && !args[5].zero?
          # Only the buffers of the pair's path (projection_route).
          rows = args[9]
          route = projection_route(*@variants.key(kernel), args)
          if route == :verify
            # Zero at setup; muse_verify_int8 clears them after each use.
            @verify_peaks[rows] ||= reserve(64*@batch).tap { |b| @strides[b] = 64; @zero << [b, 64*@batch] }
          elsif route.is_a?(String) && swiglu_stats_op(route, args)
            @swiglu_stats[rows] ||= reserve(rows/16*@batch).tap { |b| @strides[b] = rows/16 }
          elsif route.is_a?(String)
            @gate_up_rows[rows] ||= [reserve(rows*@batch), reserve(rows*@batch)].each { |b| @strides[b] = rows }
          end
        end
      end
    end

    # Each prompt token reads its own cache prefix in tiles of PROMPT_TILE
    # positions, for as many tokens at a time as the partials allow.
    def schedule_prompt_attention(groups, args, heads, merge)
      tiles = prompt_tiles(args)
      stride = prompt_partial_stride(args)
      partial = @prompt_partials.fetch([stride, prompt_partial_slots(stride)])
      slots = @partial_slots.fetch(partial)
      if matrix_prompt_attention?
        q, k, v, _, pos, _, kvheads, repeat, _, _, ring, window = args
        heads_total = kvheads * repeat
        split = prompt_split(args)
        kernel = ring.zero? ? 'muse_prompt_attention_full' : prompt_attention_kernel
        # Short batches build the queries in registers.
        # The drafter's 4-wave kernels keep #2's measured scope (8 waves).
        # Prompt batches over a full cache use one kernel with every driver.
        short = @batch <= 16 || (MuseGlimmer.register_queries? && prompt_attention_waves == 8 && !ring.zero?)
        kernel = prompt_kernel(short ? "#{kernel}_short" : kernel, [0, 0])
        collect = merge.dup
        collect[1], collect[6], collect[7] = partial, tiles, split
        if @batch <= 16 || written_splits?(args)
          # Short batches, and long full caches, size their splits from the
          # batch's last position.
          split = 0
          collect[7], collect[11], collect[12], collect[13] = 1, 1, pos+@batch-1, ring
        end
        (0...@batch).step(slots) do |first|
          count = [slots, @batch-first].min
          params = [q, k, v, partial, pos, heads_total, kvheads, tiles, split, ring, window, first, @batch, noncausal? ? 1 : 0, *branch_words]
          # Up to eight tokens, a short kernel's wave covers two query heads.
          head_groups = heads_total/prompt_attention_waves/(@batch <= 8 ? 2 : 1)
          @prompt_dispatches << [kernel, params.fill(0, params.size...16).pack('L16'), [tiles, head_groups], (count+15)/16]
          # Op 31 merges a head's few splits in one workgroup. Short batches
          # (verification, the drafter) split 16 ways and keep op 13.
          if collect[0] == 13 && @batch > 16
            prompt_op(0, heads_total, [31, *collect.drop(1)], first, count)
          else
            prompt_op(0, heads, collect, first, count)
          end
        end
        return
      end
      chunks = (prompt_split(args) + 31) / 32
      tiled = args.dup
      tiled[3], tiled[8], tiled[9] = partial, tiles, chunks
      collect = merge.dup
      collect[1], collect[6], collect[7] = partial, tiles, 32*chunks
      (0...@batch).step(slots) do |first|
        count = [slots, @batch-first].min
        prompt_op(1, [tiles, groups.last], tiled, first, count)
        prompt_op(0, heads, collect, first, count)
      end
    end

    # Whether a matrix is recoded to strips: all the Q4_K ones of a model
    # are, unless it was opened with recode: false. Their super-blocks must
    # each share one scale and one minimum (as in Muse Glimmer's INT4
    # checkpoints); loading checks that.
    def strips?(t)
      return false unless t.type == 'Q4_K' && weight_model(t).recode?
      return true if (t.dims[0] % 256).zero? && (t.dims[1] % 32).zero?
      raise Weights::RecodeError.new(weight_model(t).path, t, "its size is #{t.dims.join('x')}")
    end

    # The model that a matrix comes from.
    def weight_model(_tensor) = @model

    def weight_row_bytes(t, expand)
      raise "unsupported weight format #{t.type} in #{t.name}" if expand
      strips?(t) ? Weights.strip_row_size(t) : Weights.row_size(t)
    end

    def upload_extra_parameters(arena)
      arena[@ones*4, @emb*4] = [1.0].pack('e') * @emb if @ones
    end

    # A branch normalized with its weight for the residual stream: block sums
    # of squares in parallel, then one RMS factor. Returns [weighted, factor].
    def branch_norm(x, name)
      blocks = @emb / 32
      weighted, qx, sums, inv = alloc(@emb), alloc(10 * blocks), alloc(blocks), alloc(1)
      branch_weight = weight(name + '.weight').first
      record(2, blocks, x, 0, 0, branch_weight, weighted, qx, sums)
      record(0, 1, 12, sums, inv, blocks, @emb, bits(POST_NORM_EPS))
      @branch_ops[weighted] = [@dispatches[-2], x, branch_weight]
      [weighted, inv]
    end

    # The model's activation quantization (int8, one scale per token) of a
    # norm's output, after adding a normalized branch to the residual stream
    # (op 26 block statistics, then op 33: in prompt batches op 30 the
    # token's scale and op 27 quantization). Returns [residual, Q8 input];
    # the Q8 input stands for the normalized vector in the projections.
    def input_norm(x, branch, name)
      raise ArgumentError, "quantized widths must be multiples of 256, not #{@emb}" unless (@emb % 256).zero?
      blocks = @emb / 32
      h = branch ? alloc(@emb) : 0
      stats, qx = alloc(2 * blocks), alloc(10 * blocks)
      b, factor = branch || [0, 0]
      norm_weight = weight(name + '.weight').first
      record(0, @emb / 256, 26, x, b, factor, h, norm_weight, stats)
      record(0, @emb / 256, 33, x, b, factor, norm_weight, stats, qx, blocks, @eps, @emb, alloc(2))
      @quantized[qx] = qx
      # Decode runs the branch norm, the residual addition and quantization
      # as one workgroup (muse_norm_scalar) when its four ops are consecutive
      # in this graph.
      first, branch_x, branch_weight = @branch_ops[b] if branch
      if first && @dispatches[-4].equal?(first) && @emb <= NORM_UNIT_WIDTH
        @norm_units << [first, @dispatches.last, 4, [branch_x, branch_weight, x, h, norm_weight, qx, bits(POST_NORM_EPS), @eps, @emb]]
      elsif !branch && @emb <= NORM_UNIT_WIDTH
        # Without a branch, the norm and its quantization as one unit.
        @norm_units << [@dispatches[-2], @dispatches.last, 2, [0, 0, x, 0, norm_weight, qx, 0, @eps, @emb]]
      end
      [branch ? h : x, qx]
    end

    # The widest row muse_norm_scalar handles.
    NORM_UNIT_WIDTH = 8192

    # OPS with each norm unit's run of generic ops replaced by its
    # muse_norm_scalar dispatch (addresses through RESOLVE, once placed).
    # ROWS > 1: verification windows and the drafter's block, as direct
    # dispatches with one workgroup row per token row.
    def fuse_norm_units(ops, resolve = nil, rows: 1)
      return ops if @norm_units.empty?
      starts = @norm_units.to_h { |first, last, count, params| [first.object_id, [last, count, params]] }
      kernel = prompt_kernel('muse_norm_scalar')
      result = []
      i = 0
      while i < ops.size
        last, count, params = starts[ops[i].object_id]
        unless last
          result << ops[i]
          i += 1
          next
        end
        raise 'norm unit ops were rewritten' unless ops[i+count-1].equal?(last)
        params = params.map(&resolve) if resolve
        if rows == 1
          result << [kernel, 1, params + Array.new(16 - params.size, 0)]
        else
          # Token-local operands: the branch, residual, sum and Q8 out.
          strides = [params[0], params[2], params[3], params[5]].map { |addr| addr.zero? ? 0 : @strides.fetch(addr) }
          result << [:direct, nil, [kernel, (params + strides + [@packed.fetch(params[5], 0)]).fill(0, 14...16).pack('L16'), 1, rows]]
        end
        i += count
      end
      result
    end

    # Verification windows, the drafter's block and prompt batches run the
    # norm units too (in prompt batches, from #2: about 2% faster prefill
    # with Mesa 25.2 and 26.2 on an RX 7900 XTX).
    def prompt_operations
      return super unless @batch.between?(2, 16) || @batch >= 64
      fuse_norm_units(super, rows: @batch)
    end

    def extra_placement_schedules
      fused = fuse_norm_units(@dispatches)
      fused.equal?(@dispatches) ? [] : [['decode', fused]]
    end

    # The model's activation quantization of a projection input.
    def quantize_input(x, cols)
      raise ArgumentError, "quantized widths must be multiples of 256, not #{cols}" unless (cols % 256).zero?
      stats, qx = alloc(2 * cols / 32), alloc(10 * cols / 32)
      record(0, cols / 256, 26, x, 0, 0, 0, 0, stats)
      record(0, cols / 256, 33, x, 0, 0, 0, stats, qx, cols / 32, 0, cols, alloc(2))
      # One workgroup reading a wider row (the FFN's 19,968) takes longer than
      # the two ops.
      @norm_units << [@dispatches[-2], @dispatches.last, 2, [0, 0, x, 0, 0, qx, 0, 0, cols]] if cols <= NORM_UNIT_WIDTH
      qx
    end

    def add_normalized(residual, branch)
      weighted, inv = branch
      y = alloc(@emb)
      record(0, (@emb + 63) / 64, 10, residual, weighted, y, inv, @emb)
      # The branch norm and the residual addition as one unit, which writes
      # the sum only (no qx).
      first, branch_x, branch_weight = @branch_ops[weighted]
      if first && @dispatches[-3].equal?(first) && @emb <= NORM_UNIT_WIDTH
        @norm_units << [first, @dispatches.last, 3, [branch_x, branch_weight, residual, y, 0, 0, bits(POST_NORM_EPS), 0, @emb]]
      end
      y
    end

    # llama.cpp RMS-normalizes the token embeddings without a weight.
    def embedding_norm(x)
      @ones ||= reserve(@emb)
      out = alloc(@emb)
      record(0, 1, 0, x, @ones, out, @emb, @eps)
      out
    end

    def sliding?(layer) = meta('attention.sliding_window_pattern').fetch(layer) == 1

    # A layer leaves its normalized FFN branch pending, so that the next
    # layer's attention norm also adds it. The group's last layer adds it.
    def build_layer(x, layer)
      @layer = layer
      x = embedding_norm(x) if layer.zero?
      h, y = input_norm(x, @pending, 'attn_norm')
      layer_input(h, layer)
      h, y = input_norm(h, branch_norm(attention(y), 'post_attention_norm'), 'ffn_norm')
      ffn = fused_projection(y, weight('ffn_gate.weight'), second: weight('ffn_up.weight'))
      @pending = branch_norm(matrix('ffn_down', ffn), 'post_ffw_norm')
      return h unless layer == @last_layer
      @checkpoints[layer] = add_normalized(h, @pending)
    end

    # The model's cache formats. Sliding-window rings of `ring` slots hold
    # values rounded to BF16 as FP16 (op 28): keys key-major, values in
    # blocks of 16 slots, channel-major within a block, zeroed at setup so
    # that unwritten slots weigh nothing. Full caches hold 4-bit asymmetric
    # groups of 32 channels, five words each (op 29), at every position for
    # prompt-cache transfers.
    def write_attention_cache(vec, blocks, ring, value: false)
      if ring.zero?
        cache = reserve_session(@capacity * blocks * 5)
        @kv_layout << [cache, blocks * 5, 1]
        record(0, (blocks + 1) / 2, 29, vec, cache, @position, blocks)
      else
        cache = ring_cache(vec, blocks*32, ring, @position, value)
      end
      cache
    end

    # What belongs to a session (the K/V and the rings) lies together, in whole
    # pages, so that it can be bound to other memory (SessionSlots): the words
    # first...last. Its parts are 16-byte aligned.
    attr_reader :session_span
    public :session_span
    PAGE_WORDS = 1024

    def reserve_session(words)
      @session_span ||= begin
        @words = (@words + PAGE_WORDS-1) / PAGE_WORDS * PAGE_WORDS
        first = reserve(session_parts.sum { |part| (part + 3) & ~3 })
        @words = (@words + PAGE_WORDS-1) / PAGE_WORDS * PAGE_WORDS
        @session_next = first
        [first, @words]
      end
      offset = @session_next
      @session_next += (words + 3) & ~3
      raise 'more session memory than session_parts gives' if @session_next > @session_span.last
      offset
    end

    def session_state(words)
      reserve_session(words).tap { |offset| @zero << [offset, words] }
    end

    # The words of each allocation that reserve_session will make.
    def session_parts
      blocks = meta('attention.head_count_kv') * meta('attention.key_length') / 32
      @session_layers.flat_map do |layer|
        size = sliding?(layer) ? ring_words(blocks*32, window_ring) : @capacity*blocks*5
        [size, size]
      end
    end

    def window_ring = [@capacity, meta('attention.sliding_window') + RING_SLACK].min
    def ring_words(values, ring) = (ring + 31) / 32 * 32 * values / 2

    # Allocations round up to whole 32-slot chunks, which prompt attention
    # loads as tiles.
    def ring_cache(vec, values, ring, position, value, cache = nil)
      cache ||= session_state(ring_words(values, ring))
      record(0, (values + 63) / 64, 28, vec, cache, position, values, ring, value ? 1 : 0)
      cache
    end

    # The words that give each row of a short batch its position in the text
    # and the batch's rows it sees, for subclasses whose rows may branch.
    def branch_words = []

    # The residual stream entering a layer, for subclasses that read it.
    def layer_input(h, layer); end

    def head_input(x) = input_norm(x, nil, 'output_norm').last
    def rms_eps = meta('attention.layer_norm_rms_epsilon')

    def attention(x)
      dim, heads, kvheads = %w[key_length head_count head_count_kv].map { |k| meta("attention.#{k}") }
      raise 'unsupported attention geometry' unless dim == 128 && meta('attention.value_length') == dim && heads % kvheads == 0 && (heads/kvheads) % 8 == 0
      q = matrix('attn_q', x)
      k = matrix('attn_k', x)
      v = matrix('attn_v', x)
      gate = matrix('attn_gate', x)
      sliding = sliding?(@layer)
      window = sliding ? meta('attention.sliding_window') : 0
      ring = sliding ? window_ring : 0
      rot = sliding ? meta('rope.dimension_count') : 0
      freq = sliding ? meta('rope.freq_base_swa') : meta('rope.freq_base')
      blocks = kvheads * dim / 32
      # Only the K cache write depends on another of these four ops.
      vc = write_attention_cache(v, blocks, ring, value: true)
      @dispatches.last[3] = true
      qrot, krot = [[q, heads, 'q'], [k, kvheads, 'k']].map do |vec, n, name|
        y = alloc(dim * n)
        record(0, n, 5, vec, weight("attn_#{name}_norm.weight").first, y, dim, dim, rot, rope_position, @eps, bits(freq))
        y
      end
      @dispatches[-2][3] = true
      kc = write_attention_cache(krot, blocks, ring)
      # Longer caches give each workgroup more 32-position chunks, which keeps
      # the merge short while about 96 tiles per group of eight query heads
      # stay busy.
      positions = sliding ? ring : @capacity
      chunks = ((positions + 31) / 32 / 96.0).ceil.clamp(1, 8)
      tiles = (positions + 32*chunks - 1) / (32*chunks)
      stride = heads * tiles * (dim + 2)
      # Layers run in order, so a group's layers share one workspace per size.
      partial = (@attention_workspaces ||= {})[stride] ||= attention_workspace(stride, 1)
      @strides[partial] = stride
      @partial_slots[partial] = 1
      out = alloc(dim * heads)
      record(1, [tiles, heads/8], qrot, kc, vc, partial, @position, dim, kvheads, heads/kvheads, tiles, chunks, ring, window)
      record(0, heads * (dim/16), 13, partial, gate, out, dim, @position, tiles, 32*chunks)
      matrix('attn_output', out)
    end
  end
end
