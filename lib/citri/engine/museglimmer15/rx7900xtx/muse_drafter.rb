require_relative 'base'
require_relative 'muse_glimmer'

class Citri::Engine::MuseGlimmer15::RX7900XTX
  # Meta's DFlash2 drafter for Muse Glimmer, as llama.cpp's dflash2 graph
  # runs it, recorded as one sixteen-row prompt schedule. The schedule first
  # injects up to sixteen committed rows (target features, gathered from the
  # target's tap groups on the GPU, through fc and the encoder norm into
  # each layer's K/V), then forecasts the block: the
  # anchor and fifteen mask tokens through five non-causal layers with
  # block convolutions, the target's output head, top-16 candidates per
  # proposal row and the selector's transition scores. Injected rows past
  # the committed count repeat a position, which writes no K/V. The block's
  # provisional K/V sit at the positions that committed rows later overwrite.
  class MuseDrafter < MuseGlimmer
    BLOCK = 16
    CANDIDATES = 16
    RANK = 256
    LAYERS = 5
    # Each layer's K/V ring holds the window plus the block and an injection.
    RING_EXTRA = 2*BLOCK
    LATTICE_WORDS = CANDIDATES + CANDIDATES*CANDIDATES
    # A forecast scores the first seven proposals, which with the anchor fill
    # the widest fast verification (eight rows). Another run (REST_MODE)
    # scores the other eight, for a verification of sixteen rows.
    PROPOSALS = 7
    REST = BLOCK-1-PROPOSALS
    attr_reader :gather, :inject_position, :anchor, :taps, :mask, :sources

    # sources: the word offsets of the five target taps (in tap order) in
    # the arenas bound at bindings 1 to 5.
    def initialize(draft, target, capacity, sources:)
      meta = draft.metadata
      expected = { 'block_count' => LAYERS, 'block_size' => BLOCK, 'attention.causal' => 0, 'conv_kernel_size' => 2,
                   'selector_rank' => RANK, 'selector_top_k' => CANDIDATES, 'attention.key_length' => 128,
                   'embedding_length' => target.metadata.fetch('muse-glimmer.embedding_length') }
      unless meta['general.architecture'] == 'dflash' && expected.all? { |k, v| meta["dflash.#{k}"] == v } &&
             meta.fetch('dflash.target_layers').size == LAYERS && meta['dflash.attention.sliding_window_pattern'] == [1]*LAYERS
        raise ArgumentError, 'expected a Muse Glimmer DFlash2 drafter'
      end
      other = draft.tensors.each_value.find { |t| TILES.key?(t.type) && t.type != 'Q4_K' }
      raise ArgumentError, "the drafter's quantized matrices must be Q4_K: #{other.name} of #{draft.path} is #{other.type}" if other
      @target = target
      @sources = sources
      raise ArgumentError, 'expected five tap sources' unless sources.size == LAYERS
      @taps = meta.fetch('dflash.target_layers')
      @mask = meta.fetch('tokenizer.ggml.mask_token_id')
      @vocab = target.tensors.fetch('output.weight').dims.last
      super(draft, 0...LAYERS, capacity, batch: BLOCK)
    end

    def lattice_bytes = PROPOSALS*LATTICE_WORDS*4
    def rest_bytes = REST*LATTICE_WORDS*4
    def window = meta('attention.sliding_window')

    # The device memory of the target's feature rings (MuseVerifier ring:)
    # for this drafter's window: one per tap.
    def ring_bytes = LAYERS * window * @emb * 4

    # The mode that only injects committed rows (a backlog's runs before
    # the last): fc, the encoder norm and each layer's K/V, without the
    # block's forecast.
    INJECT_MODE = 2
    # The mode that scores the REST proposals of the forecast just run.
    REST_MODE = 3

    private

    # Prompt schedules: the forecast, and the injection's ops and the other
    # proposals' alone.
    def build_prompt_schedule
      @part = :forecast
      super
      main = [@prompt_base, @prompt_params, @prompt_dispatches]
      @part_schedules = {INJECT_MODE => :inject, REST_MODE => :rest}.transform_values do |part|
        @part = part
        super()
        [@prompt_base, @prompt_params, @prompt_dispatches]
      end
      @prompt_base, @prompt_params, @prompt_dispatches = main
    end

    # A prompt kernel's id counts the tile variants registered before it, so
    # direct dispatches name their kernels until the graph is complete.
    def prompt_operations
      ops = super
      ops.each { |kernel, _, args| args[0] = prompt_kernel(*args[0]) if kernel == :direct && args[0].is_a?(Array) }
      last = ops.index { |op| op.equal?(@inject_last) } or raise 'injection ops were rewritten'
      rest = ops.index { |op| op.equal?(@rest_first) } or raise 'proposal ops were rewritten'
      case @part
      when :inject then ops.first(last+1)
      when :rest then ops.drop(rest)
      else ops.first(rest)
      end
    end

    def relocate_extra_schedules(resolve)
      super
      @part_schedules.each_value do |schedule|
        schedule[1] = schedule[1].unpack('L*').map(&resolve).pack('L*')
        schedule.last.each { |op| op[1] = op[1].unpack('L*').map(&resolve).pack('L*') }
      end
    end

    def record_extra_schedules(ctx, previous, readback)
      super
      Compute.check(Compute.begin_extra(ctx, INJECT_MODE-2))
      record_prompt_rows(ctx, previous, @batch, @part_schedules.fetch(INJECT_MODE).last)
      Compute.check(Compute.finish(ctx))
      # The inputs' memory may hold the forecast's results by now: no copies.
      Compute.check(Compute.begin_extra(ctx, REST_MODE-2))
      Compute.inputs(ctx, [])
      record_grids(ctx, @part_schedules.fetch(REST_MODE).last)
      Compute.output(ctx, @output*4+lattice_bytes, rest_bytes)
      Compute.check(Compute.finish(ctx))
    end

    def meta(key) = @model.metadata.fetch("dflash.#{key}")
    def extra_inputs = [[@gather, 1], [@inject_position, 1], [@anchor, 1]]

    # Each run copies the anchor's embedding (the mask rows after it are
    # uploaded once), the positions, the gathered rows and the anchor.
    def record_prompt_rows(ctx, previous, width, dispatches)
      raise 'the drafter has no previous group' if previous
      Compute.inputs(ctx, [[@input*4, @emb*4], [@position*4, width*4], [@gather*4, 8], [@inject_position*4, width*4], [@anchor*4, 4]])
      record_grids(ctx, dispatches)
    end

    def record_grids(ctx, dispatches)
      dispatches.each { |kernel, params, groups, n, independent| record_grid(ctx, kernel, params, groups, n, independent) }
    end

    def noncausal? = true
    def prompt_attention_waves = meta('attention.head_count') / meta('attention.head_count_kv')
    def prompt_attention_kernel = "muse_prompt_attention#{prompt_attention_waves}"
    # Only the prompt schedule runs.
    def record_scalar_grids(ctx); end

    def record_aux_outputs(ctx, width)
      Compute.output(ctx, @output*4, lattice_bytes)
    end

    def weight_row_bytes(t, expand) = expand ? t.dims.first*2 : super

    # The output head is the target's.
    def weight(name)
      return super unless name == 'output.weight' && @layer.nil?
      @head ||= begin
        t = @target_head = @target.tensors.fetch(name)
        @words = (@words + 15) & ~15
        [reserve((weight_row_bytes(t, false)*@vocab+3)/4), t, false]
      end
    end

    def weight_model(tensor) = tensor.equal?(@target_head) ? @target : super

    def upload_extra_parameters(arena)
      super
      rows = Weights::MappedRows.new(@target.path, @target.tensors.fetch('token_embd.weight'))
      begin
        mask = rows.gather([@mask])
      ensure
        rows.close
      end
      arena[(@input+@emb)*4, mask.bytesize*(BLOCK-1)] = mask*(BLOCK-1)
      @part_schedules.each_value { |base, params, _| arena[base*4, params.bytesize] = params }
      offset, t, = @head
      File.open(@target.path, 'rb') { |io| Weights.load(io, t, arena+offset*4, false, tile_words: weight_layout(t)) }
      File.open(@model.path, 'rb') do |io|
        [[@predecessor, 'selector_predecessor.weight'], [@successor, 'selector_successor.weight']].each do |at, name|
          Weights.load(io, @model.tensors.fetch(name), arena+at*4, false)
        end
      end
    end

    def caches(layer)
      @caches ||= {}
      @caches[layer] ||= begin
        blocks = meta('attention.head_count_kv') * meta('attention.key_length') / 32
        ring = meta('attention.sliding_window') + RING_EXTRA
        [session_state(ring*blocks*16), session_state(ring*blocks*16), blocks, ring]
      end
    end

    def session_parts
      values = meta('attention.head_count_kv') * meta('attention.key_length')
      [(meta('attention.sliding_window') + RING_EXTRA) * values / 2] * (2*LAYERS)
    end

    def rotate(vec, name, heads, position)
      dim = meta('attention.key_length')
      y = alloc(dim * heads)
      record(0, heads, 5, vec, weight(name + '.weight').first, y, dim, dim, dim, position, @eps, bits(meta('rope.freq_base')), 1)
      y
    end

    # Writes each [layer, K, V] to its ring, kept as the target's
    # sliding-window layers keep theirs, and returns the rotated queries q of
    # the current layer (nil without). Only a K write depends on another of
    # these ops, its rotation: the others run without barriers between them.
    def write_kv(entries, position, q = nil)
      from = @dispatches.size
      rotated = entries.map do |layer, k, v|
        @layer = layer
        _, vc, blocks, ring = caches(layer)
        ring_cache(v, blocks*32, ring, position, true, vc)
        rotate(k, 'attn_k_norm', meta('attention.head_count_kv'), position)
      end
      queries = q && rotate(q, 'attn_q_norm', meta('attention.head_count'), position)
      unjoin(from)
      from = @dispatches.size
      entries.zip(rotated) do |(layer, _, _), k|
        kc, _, blocks, ring = caches(layer)
        ring_cache(k, blocks*32, ring, position, false, kc)
      end
      unjoin(from)
      queries
    end

    # The ops from index FROM on run without barriers between them.
    def unjoin(from) = @dispatches[from...-1].each { |op| op[3] = true }

    # Committed rows' target features become each layer's context K/V.
    def inject
      @gather = alloc(2)
      @inject_position = alloc(1)
      @anchor = alloc(1)
      @layer = nil
      features = alloc(LAYERS*@emb)
      direct('muse_features', [@gather, features, @emb, *@sources], [(@emb+127)/128, LAYERS], BLOCK)
      g = input_norm(matrix('fc', features), nil, 'enc.output_norm').last
      # All layers' projections read the same input and run together.
      entries = LAYERS.times.map do |layer|
        @layer = layer
        [layer, matrix('attn_k', g), matrix('attn_v', g)]
      end
      write_kv(entries, @inject_position)
      @inject_last = @dispatches.last
    end

    # Op 0 in one workgroup per row (muse_norm), with the same results.
    def norm(x, name, dim, heads = 1)
      raise ArgumentError, "unsupported norm width #{dim}" unless heads == 1 && dim == @emb && (dim % 64).zero? && dim <= 8192
      out = alloc(dim)
      direct('muse_norm', [x, weight(name + '.weight').first, out, dim, @eps], 1, BLOCK)
      out
    end

    # muse_verify_f16 reads the BF16 matrices' FP32 inputs, which need no
    # quantization.
    def matrix(name, x)
      return super unless weight(name + '.weight')[1].type == 'BF16'
      raise "#{name}'s input is quantized for another matrix" if @quantized.key?(x)
      @quantized[x] = x
      super.tap { @quantized.delete(x) }
    end

    def convolution(x, dynamic, side, residual = 0)
      y = alloc(@emb)
      record(0, (@emb+63)/64, 24, x, dynamic, weight(@conv_base).first, y, side, residual, @emb, meta('conv_group_size'))
      y
    end

    def block_attention(q, layer)
      dim, heads, kvheads = %w[key_length head_count head_count_kv].map { |k| meta("attention.#{k}") }
      kc, vc, _, ring = caches(layer)
      out = alloc(dim * heads)
      record(1, [1, heads/prompt_attention_waves], q, kc, vc, 0, @position, dim, kvheads, heads/kvheads, 1, 1, ring,
             meta('attention.sliding_window'))
      record(0, heads * (dim/16), 13, 0, 0, out, dim, @position, 1, 32)
      out
    end

    def build_layer(x, layer)
      inject if layer.zero?
      @layer = layer
      n = norm(x, 'attn_norm', @emb)
      dynamic = matrix('attn_conv_proj', n)
      @conv_base = 'attn_conv_base'
      c = convolution(n, dynamic, 0)
      q, k, v = %w[attn_q attn_k attn_v].map { |name| matrix(name, c) }
      out = matrix('attn_output', block_attention(write_kv([[layer, k, v]], @position, q), layer))
      h = convolution(out, dynamic, 1, x)
      n = norm(h, 'ffn_norm', @emb)
      dynamic = matrix('ffn_conv_proj', n)
      @conv_base = 'ffn_conv_base'
      c = convolution(n, dynamic, 0)
      ffn = matrix('ffn_down', fused_projection(c, weight('ffn_gate.weight'), second: weight('ffn_up.weight')))
      out = convolution(ffn, dynamic, 1, h)
      layer == LAYERS-1 ? lattice(out) : out
    end

    def direct(kernel, params, groups, rows) = direct_variant(kernel, nil, params, groups, rows)

    def direct_variant(kernel, formats, params, groups, rows)
      @dispatches << [:direct, nil, [[kernel, formats], params.pack('L*').ljust(64, "\0"), groups, rows]]
    end

    # Top-16 candidates of the proposal rows (block rows 1 to 15) and their
    # transition scores, the first PROPOSALS and the REST as separate ops.
    def lattice(x)
      @layer = nil
      y = input_norm(x, nil, 'output_norm').last
      # The BF16 selector projection reads FP32 inputs.
      gate = matrix('selector_hidden', norm(x, 'output_norm', @emb))
      offset, t, = weight('output.weight')
      cols, = t.dims
      logits = reserve(8*@vocab)
      tables = %w[selector_predecessor selector_successor].map { |name| @model.tensors.fetch(name + '.weight') }
      tables.each { |table| raise ArgumentError, "#{table.name} of #{@model.path} must be BF16, not #{table.type}" unless table.type == 'BF16' }
      @predecessor, @successor = Array.new(2) { reserve(@vocab*RANK/2) }
      result = alloc(@emb)
      before = 0
      [[0, PROPOSALS], [PROPOSALS, REST]].each do |first, rows|
        # One kernel reads the head once for up to eight rows, as
        # verification does.
        params = [0, @quantized.fetch(y)+(first+1)*10*cols/32, logits, cols, offset, 0, 0, 0, @table_offset, @vocab, 0, 0, rows]
        kernel, group_rows = strips?(t) ? ['muse_rows8', 32] : ['muse_verify_rows8', 8]
        direct_variant(kernel, [projection_format(t), 0], params, @vocab/group_rows, 1)
        @rest_first = @dispatches.last if first.positive?
        lists = Array.new(2) { reserve(rows*((@vocab+255)/256)*CANDIDATES*2) }
        input, count, pass = logits, @vocab, 0
        loop do
          groups = (count+255)/256
          out = lists[pass%2]
          direct('dflash2_top16', [input, out, count, pass.zero? ? 0 : 1], groups, rows)
          input = out
          break if groups == 1
          count, pass = groups*CANDIDATES, pass+1
        end
        direct('muse_selector', [input, result+first*LATTICE_WORDS, @predecessor, @successor, gate, @anchor, first, before],
               CANDIDATES*CANDIDATES, rows)
        before = input + (rows-1)*2*CANDIDATES
      end
      result
    end
  end
end
