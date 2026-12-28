require_relative 'base'
require_relative 'muse_glimmer'

class Citri::Engine::MuseGlimmer15::RX7900XTX
  # Muse Glimmer target groups for DFlash2. Besides prompt batches, each group
  # records verification widths 2 to 8 and 16 as extra modes, up to 8 numbered
  # as Qwen4's (and as CITRI_PROFILE_VERIFY_WIDTH selects them). The
  # residual stream entering each tapped layer is the drafter's feature.
  # Rows that fail verification leave K/V beyond the committed position,
  # which later rows overwrite: the sliding-window rings hold RING_SLACK
  # positions past the window for that.
  class MuseVerifierGraph < MuseGlimmer
    WIDTH_MODES = {2=>2, 3=>16, 4=>3, 5=>17, 6=>18, 7=>19, 8=>4, 16=>20}.freeze
    # Smaller prompt-batch tails recorded in the backbone; the head graph has 16 rows.
    TAIL_MODES = {128=>26, 256=>27, 384=>28}.freeze
    # Moves the accepted rows of a verification that branched (muse_move_rows).
    MOVE_MODE = 5
    # Linear prompt tails use modes 6..12, separate from speculative trees.
    FUSED_MODES = (2..8).zip(6..12).to_h.freeze
    attr_reader :tap

    def verification_times(ctx, width) = prompt_times(ctx, *@verify.fetch([width, WIDTH_MODES.fetch(width)]))

    # Whether sixteen rows read each weight once (muse_verify_int8, for Q4_K
    # with one scale per super-block); other formats take the generic tiles.
    def wide? = !@tiled
    def tail_supported? = @tail_supported && wide?

    def self.groups(model, capacity, taps:, batch:, candidates: Sampling::CANDIDATES, split_temporaries: false)
      body(model, capacity, taps: taps, batch: batch, split_temporaries: split_temporaries) +
        [head(model, capacity, candidates: candidates)]
    end

    # The layer groups.
    def self.body(model, capacity, taps:, batch:, split_temporaries: false)
      count = model.metadata.fetch('muse-glimmer.block_count')
      (0...count).step(LAYERS_PER_GROUP).map do |first|
        new(model, first...[first+LAYERS_PER_GROUP,count].min, capacity, batch: batch, taps: taps,
            split_temporaries: split_temporaries)
      end
    end

    # The output head: the likeliest candidates after the penalties, of which
    # each request takes its top-k.
    def self.head(model, capacity, candidates: Sampling::CANDIDATES)
      new(model, [], capacity, batch: 16, logits: true, greedy: false, candidates: candidates)
    end

    def initialize(model, layers, capacity, taps: [], **kwargs)
      @tap_layers = taps
      super(model, layers, capacity, **kwargs)
    end

    private

    def projection_route(...)
      super.tap { |route| @tiled = true if @batch == 16 && route == :tile }
    end

    # In verification windows (up to sixteen token rows), the attention gate's
    # projection runs beside attention instead of with Q, K and V: only the
    # merge after attention reads the gate.
    # It precedes attention here, without a barrier, so that placement keeps
    # the operands of both apart; schedule_prompt_attention swaps the two.
    def prompt_operations
      @gates_beside_attention = {}
      return super unless @batch.between?(2, 16)
      ops = super.dup
      ops.select { |kernel, _, _| kernel == 1 }.each do |attention|
        at = ops.index { |op| op.equal?(attention) }
        gate = ops[at+1][2][2]
        from = ops[0...at].rindex { |kernel, _, args| kernel.is_a?(Integer) && kernel >= KERNELS.size && args[2] == gate }
        raise 'expected the attention gate projection' unless from
        kernel, groups, args = ops.delete_at(from)
        # The projection before it now ends the group.
        ops[from-1] = ops[from-1].first(3)
        ops.insert(at-1, [kernel, groups, args, true])
        @gates_beside_attention[attention[2].object_id] = true
      end
      ops
    end

    # A few rows over a sliding window are little work, of which 96-position
    # splits leave each workgroup too small a part.
    SHORT_RING_SPLITS = 12
    def prompt_tiles(args)
      return super if @batch > 16 || args[10].zero?
      [super, SHORT_RING_SPLITS].min
    end

    # Attention is recorded first: it starts at once, and the gate's
    # workgroups fill the GPU around it.
    def schedule_prompt_attention(groups, args, heads, merge)
      return super unless @gates_beside_attention.key?(args.object_id)
      gate = @prompt_dispatches.pop
      at = @prompt_dispatches.size
      if @tail_schedule
        # Keep the prefill rows on their original attention schedule. The
        # last row uses the same tiles and FP32 attention as step().
        width = @batch
        @batch -= 1
        if @batch == 1
          prompt_op(1, groups, args, 0, 1)
          prompt_op(0, heads, merge, 0, 1)
        else
          super
        end
        @batch = width
        prompt_op(1, groups, args, width-1, 1)
        prompt_op(0, heads, merge, width-1, 1)
      else
        super
      end
      @prompt_dispatches[at][4] = true
      @prompt_dispatches.insert(at+1, gate)
    end

    def layer_input(h, layer)
      return unless @tap_layers.include?(layer)
      raise 'multiple feature taps in one group' if @tap
      @tap = h
    end

    def pinned_temporaries = super + [@tap].compact

    # Rows may branch: a row's cache slot is the run's first position plus its
    # row, its position in the text a word of its own, and it sees the run's
    # rows whose bits it has set. The words of a run that does not branch say
    # what the slots do.
    def rope_position = @rope ||= alloc(1)
    def seen_rows = @seen ||= alloc(1)
    def branch_words = @batch <= 16 ? [rope_position, seen_rows] : []
    def moves = @moves ||= alloc(4)
    def extra_inputs = super + [[@rope, 1], [@seen, 1], [@moves, 4]].select(&:first)
    public def branch_inputs = [@rope, @seen, @moves]

    def attention(x)
      seen_rows
      moves
      super
    end

    def write_attention_cache(vec, blocks, ring, value: false)
      super.tap do |cache|
        (@row_caches ||= []) << (ring.zero? ? [cache, blocks*5, 0, 1] : [cache, blocks*32, ring, value ? 3 : 2])
      end
    end

    def record_moves(ctx)
      Compute.check(Compute.begin_extra(ctx, MOVE_MODE-2))
      Compute.inputs(ctx, [[@moves*4, 4*16*4]])
      rows = @row_caches + (@tap ? [[@tap, meta('embedding_length'), 0, 0]] : [])
      rows.each_with_index do |(at, size, ring, kind), i|
        params = [@moves, at, size, ring, kind].pack('L*').ljust(64, "\0")
        record_grid(ctx, @move_kernel, params, (size+63)/64, 1, i < rows.size-1)
      end
      Compute.check(Compute.finish(ctx))
    end

    def relocate_extra_inputs(resolve)
      super
      @tap = resolve.call(@tap) if @tap
      @rope, @seen, @moves = [@rope, @seen, @moves].map { |words| words && resolve.call(words) }
    end

    # The prefill schedule's own workspace and parameters (words first...last),
    # which nothing else reads: the shared region's range in this arena.
    attr_reader :prefill_span

    def build_prompt_schedule
      widest = @batch
      @move_kernel = prompt_kernel('muse_move_rows') if @moves
      @param_prefixes = {}
      super
      prefill_first = @last_prompt_span.first
      main = [@prompt_base, @prompt_params, @prompt_dispatches]
      @tails = {}
      TAIL_MODES.each_key do |width|
        next if width >= widest
        @batch = width
        super
        @tails[[width, TAIL_MODES.fetch(width)]] = [@prompt_base, @prompt_params, @prompt_dispatches]
      end
      @param_prefixes = nil
      @prefill_span = [prefill_first, @words]
      @verify = {}
      @tail_supported = !@split_temporaries && @model.recode? && ENV['CITRI_MUSE_VERIFY_ROWS'] != '0' &&
                        ENV['CITRI_MUSE_VERIFY_TILE'] != '1'

      [WIDTH_MODES, FUSED_MODES].each do |modes|
        @tail_schedule = modes == FUSED_MODES
        next if @tail_schedule && !tail_supported?
        modes.each do |width, mode|
          @batch = width
          super
          @verify[[width, mode]] = [@prompt_base, @prompt_params, @prompt_dispatches]
        end
      end
      @tail_schedule = false
      @batch = widest
      @prompt_base, @prompt_params, @prompt_dispatches = main
    end

    # What only the prefill schedule reads, as words first...last: its span
    # and, with split temporaries, the batch-wide temporaries.
    def prefill_ranges = [@prefill_span, prefill_temporaries].compact

    # Raises unless only the prefill schedule reads prefill_ranges: the
    # decode step's dispatches and the verification schedules must not.
    def check_prefill_ranges
      ranges = prefill_ranges
      words = @dispatches.flat_map { |_, _, args| args } +
              @verify.each_value.flat_map { |_, data, ops| data.unpack('L*') + ops.flat_map { |op| op[1].unpack('L*') } }
      word = words.find { |w| ranges.any? { |first, last| w >= first && w < last } }
      raise format('decoding reads the prefill workspace (word %d of %p)', word, ranges) if word
    end

    # The byte ranges of the span to restore before prefilling: the prefill
    # parameters and the buffers that start zeroed.
    def prefill_image_ranges
      first, last = @prefill_span
      zero = @zero.select { |offset, words| offset >= first && offset+words <= last }
      params = ([[@prompt_base, @prompt_params]] + @tails.values).filter_map do |base, data, _|
        [base*4, data.bytesize] unless data.empty?
      end
      params + zero.map { |offset, words| [offset*4, words*4] }
    end
    public :prefill_span, :prefill_ranges, :check_prefill_ranges, :prefill_image_ranges

    def relocate_extra_schedules(resolve, prefill: resolve)
      super(resolve, prefill: prefill)
      relocate_schedules(@verify, resolve)
      relocate_schedules(@tails, prefill)
    end

    def relocate_schedules(schedules, resolve)
      schedules.each_value do |schedule|
        schedule[1] = schedule[1].unpack('L*').map(&resolve).pack('L*')
        schedule.last.each { |op| op[1] = op[1].unpack('L*').map(&resolve).pack('L*') }
      end
    end

    def upload_extra_parameters(arena)
      super
      @verify.merge(@tails).each_value { |base, data, _| arena[base*4, data.bytesize] = data unless data.empty? }
    end

    def record_extra_schedules(ctx, previous, readback)
      super
      @verify.merge(@tails).each do |(width, mode), (_, _, dispatches)|
        Compute.check(Compute.begin_extra(ctx, mode-2))
        record_prompt_rows(ctx, previous, width, dispatches)
        Compute.output(ctx, @output*4, width*@output_size*4) if readback
        Compute.check(Compute.finish(ctx))
      end
      record_moves(ctx) if @moves
    end
  end

  # The target side of DFlash2: prompt batches, scalar steps and verification,
  # and the feature rows of the last run. With a lifetime (the server's), the
  # contexts outlive the block, and the verifier tracks the tokens whose K/V
  # it holds so that the prompt cache can save, restore and rewind them:
  # full-attention K/V by absolute position, the sliding-window rings as
  # state snapshots.
  class MuseVerifier
    attr_reader :device, :batch

    # The encoder whose image tokens (negative IDs, see Images) prompts may
    # contain, and the token that stands for them in the penalty history.
    # Muse Glimmer gives image tokens consecutive positions, as text.
    def set_images(images, token)
      @images, @image_token = images, token
    end

    # graphs: MuseVerifierGraph.groups, when the caller built them (for a
    # SharedRegion, region:). ring: positions of the feature ring that keeps
    # the taps' rows for a later injection (see ring_store). slots: the
    # SessionSlots, if there are several.
    def self.open(model, capacity, taps:, batch:, candidates: Sampling::CANDIDATES, gpu_index: nil, lifetime: nil, graphs: nil,
                  region: nil, ring: nil, slots: nil)
      graphs ||= MuseVerifierGraph.groups(model, capacity, taps: taps, batch: batch, candidates: candidates)
      rows = Weights::MappedRows.new(model.path, model.tensors.fetch('token_embd.weight'))
      lifetime&.defer { rows.close }
      bind = lambda do |active, device|
        if active.size == graphs.size
          yield new(active, rows, model, candidates, batch, device, capacity, track: !!lifetime, ring: ring, slots: slots)
        else
          graph = graphs.fetch(active.size)
          previous = [active.last[1], active.last[0].output] unless active.empty?
          graph.run(resident: true, previous: previous, gpu_index: gpu_index, readback: graph == graphs.last,
                    lifetime: lifetime, region: [region, slots]) do |ctx, arena, name|
            bind.call(active + [[graph, ctx, arena]], name)
          end
        end
      end
      bind.call([], nil)
    ensure
      rows&.close unless lifetime
    end

    def initialize(active, rows, model, candidates, batch, device, capacity, track: false, ring: nil, slots: nil)
      @active, @rows, @candidates, @batch, @device = active, rows, candidates, batch, device
      @width = model.metadata.fetch('muse-glimmer.embedding_length')
      @capacity = capacity
      @chain = active.map { |_, ctx, _| ctx }
      @taps = active.filter_map { |g, ctx, _| [ctx, g.tap] if g.tap }
      raise 'expected five feature taps or none' unless @taps.empty? || @taps.size == 5
      @ring = ring
      @taps.each { |ctx, _| Compute.check(Compute.side_create(ctx, ring*@width*4)) } if ring
      @tokens = [] if track
      @position = 0
      @away = {}
      (@slots = slots)&.join(self)
    end

    # What a session has here, beside its slot on the device.
    SESSION = %i[@tokens @position @history @sampling @pending].freeze

    def leave_slot(slot) = @away[slot] = SESSION.map { |name| instance_variable_get(name) }

    def enter_slot(slot)
      SESSION.zip(@away.delete(slot) || [[], 0]) { |name, value| instance_variable_set(name, value) }
    end

    # slot: of a SessionSlots; without it, the one in use.
    def tokens(slot: nil) = in_use?(slot) ? @tokens : (@away[slot] ||= [[], 0])[0]
    def position(slot: nil) = in_use?(slot) ? @position : @away[slot]&.at(1) || 0
    def in_use?(slot) = slot.nil? || !@slots || slot == @slots.current
    def use(slot) = in_use?(slot) || @slots.use(slot)
    private :in_use?, :use

    def state_bytes = @active[0...-1].sum { |g, _, _| g.state_ranges.sum { |_, words| words*4 } }
    def kv_bytes(tokens) = @active.sum { |g, _, _| g.kv_bytes(tokens) }

    def transfer_kv(tokens, kv, stored_tokens = nil, from: 0, slot: nil)
      use(slot)
      pos = 0
      @active.each { |g, ctx, _| pos = g.transfer_kv(ctx, tokens, kv, stored_tokens, pos, from) }
    end

    # The sliding-window rings (and the groups' other state) at the current
    # position, as [states, nil] for the prompt cache.
    def snapshot(slot: nil) = begin_snapshot(slot: slot).call

    # The state in staging, which stays until the next snapshot or rewind, and
    # what copies it from there, on any thread.
    def begin_snapshot(slot: nil)
      use(slot)
      Compute.check(Compute.run_chain(@chain, @active.size-1, Compute::SAVE_STATE))
      states = @active[0...-1].map { |g, _, arena| [arena, g.state_ranges] }
      -> { [states.flat_map { |arena, ranges| Compute.read_state(arena, ranges) }, nil] }
    end

    # Back to `position`, whose snapshot holds the rings there (nil resets
    # them at position 0). Full-attention K/V past the position stay hidden
    # by the causal bound until new tokens overwrite them.
    def rewind(position, snapshot, slot: nil)
      use(slot)
      raise ArgumentError, "missing checkpoint at #{position}" if position.positive? && !snapshot
      if snapshot
        reader = snapshot.first.each
        @active[0...-1].each do |g, _, arena|
          ranges = g.state_ranges
          Compute.write_state(arena, ranges, Array.new(ranges.size) { reader.next })
        end
      end
      Compute.check(Compute.run_chain(@chain, @active.size-1, snapshot ? Compute::LOAD_STATE : Compute::CLEAR_STATE))
      @tokens.slice!(position..)
      @position = position
      @history = plain(@tokens.last(Sampling::HISTORY)) if @history
      @pending = nil
    end

    # The request's sampling settings, whose penalties apply to the tokens
    # so far and those that follow.
    def sampling=(sampling)
      @sampling = sampling
      @history = sampling.penalties? ? plain((@tokens || []).last(Sampling::HISTORY)) : nil
    end

    # Prompt batches of the full width, the last one padded by repeating
    # its last position, which writes no K/V. With tails: true, a batched
    # remainder takes the narrowest tail batch (TAIL_MODES) that covers it,
    # and one shorter than TAIL_BATCH runs as verification-width rows (widest
    # at a time, then the rest, padding nine to fifteen rows to sixteen).
    # Yields each run's position and token count before the next run replaces
    # its features.
    TAIL_BATCH = 64
    def prefill(ids, tails: false)
      raise RangeError, 'prompt exceeds context' if @position+ids.size > @capacity
      short = widest
      offset = 0
      while offset < ids.size
        rest = ids.size-offset
        batched = !tails || rest >= TAIL_BATCH
        n = [rest, batched ? @batch : short].min
        slice = ids.slice(offset, n)
        if batched
          width = tails && MuseVerifierGraph::TAIL_MODES.keys.find { |w| n <= w && w < @batch }
          forward(slice, width ? MuseVerifierGraph::TAIL_MODES.fetch(width) : 1, false, pad: width || @batch)
        else
          width = n > 8 ? 16 : n
          forward(slice, width == 1 ? 0 : MuseVerifierGraph::WIDTH_MODES.fetch(width), false, pad: width)
        end
        @tokens&.concat(slice)
        @history = (@history + plain(slice)).last(Sampling::HISTORY) if @history
        yield @position-n, n if block_given?
        offset += n
      end
    end

    # Before prefilling after the drafter used the shared region: the
    # groups' prefill parameters and zeroed buffers.
    def restore_prefill_images
      @active.each { |g, ctx, _| Compute.check(Compute.restore_image(ctx)) if g.shared_spans }
    end

    # Rows row...row+count of the last run (positions position...) into the
    # feature ring, at each position modulo its size.
    def ring_store(position, row, count) = ring_copy(position, count, true) { |i| row+i }

    # The ring's positions position...position+count into rows 0...count of
    # the taps, where the drafter gathers them (count at most the batch).
    def ring_load(position, count)
      raise RangeError, 'more rows than a run holds' if count > @batch
      ring_copy(position, count, false) { |i| i }
    end

    # The first group's context, on the device all the groups share.
    def context = @chain.first

    # The five tap groups' contexts and the word offsets of their feature
    # rows (row i of the last run at offset+i*width), in tap order.
    def tap_sources = @taps

    # The widest verification that costs about as much as one row.
    def widest = @active.all? { |g, _, _| g.wide? } ? 16 : 8

    def verification_times(width)
      sums = Hash.new(0.0)
      @active.each { |g, ctx, _| g.verification_times(ctx, width).each { |name, ms| sums[name] += ms } }
      sums
    end

    def tail_supported? = @active.all? { |g, _, _| g.tail_supported? }

    def step_tail(ids)
      row = forward(ids, MuseVerifierGraph::FUSED_MODES.fetch(ids.size), true).last
      @tokens&.concat(ids)
      row
    end

    def step(id)
      row = forward([id], 0, true).first
      @tokens&.push(id)
      row
    end

    # Rows describe the distribution after each input (anchor first). Nine to
    # fifteen inputs run as sixteen rows, which repeat the last position.
    # parents: for rows that branch, each row's parent row (nil for the
    # anchor's); without it each row follows the one before.
    def verify(ids, parents: nil)
      raise ArgumentError, 'verification widths are 1 to 16' unless ids.size.between?(1, 16)
      @pending = [@position, ids.dup]
      width = ids.size > 8 ? 16 : ids.size
      rows = forward(ids, width == 1 ? 0 : MuseVerifierGraph::WIDTH_MODES.fetch(width), true, pad: width, parents: parents)
      @position = @pending.first
      rows
    end

    # Keeps the last verification's first count rows, or the rows of an array,
    # which starts with the anchor's and follows a branch. Those rows' K/V and
    # features then lie as a run of theirs alone would have left them.
    def commit(rows)
      rows = (0...rows).to_a if rows.is_a?(Integer)
      position, ids = @pending
      unless rows.first == 0 && rows.last < ids.size && rows.each_cons(2).all? { |a, b| a < b }
        raise RangeError, 'invalid accepted rows'
      end
      moves = rows.each_with_index.reject { |from, to| from == to }
      move_rows(position, moves) unless moves.empty?
      kept = ids.values_at(*rows)
      @position = position + rows.size
      @history = (@history + kept).last(Sampling::HISTORY) if @history
      @tokens&.concat(kept)
      @pending = nil
    end

    private

    def plain(ids) = ids.map { |id| id.negative? ? @image_token : id }

    def move_rows(position, moves)
      words = [moves.size, position, *moves.flatten].pack('L<*')
      @active[0...-1].each { |g, _, arena| arena[g.branch_inputs.last*4, words.bytesize] = words }
      Compute.check(Compute.run_chain(@chain, @active.size-1, MuseVerifierGraph::MOVE_MODE, true))
    end

    # The rows a run's rows see, as bits; only runs of up to 16 rows read them.
    def chain_words(count, pad)
      count > 16 ? "\0"*(pad*4) : (0...pad).map { |i| (2 << [i, count-1].min)-1 }.pack('L<*')
    end

    # Each row's position in the text and the rows it sees, from its parent.
    def branch_words(count, pad, parents)
      return unless parents
      raise ArgumentError, 'a parent precedes its row' unless parents.size == count && parents.first.nil? && parents.each_with_index.all? { |up, i| i.zero? || up&.between?(0, i-1) }
      depths, seen = [], []
      parents.each_with_index { |up, i| depths << (up ? depths[up]+1 : 0); seen << (1 << i | (up ? seen[up] : 0)) }
      [depths.map { |d| @position+d }, seen].map { |words| (words+[words.last]*(pad-count)).pack('L<*') }
    end

    def ring_copy(position, count, to_ring)
      raise RangeError, 'more positions than the ring holds' if count > @ring
      row_bytes = @width*4
      pieces = []
      i = 0
      while i < count
        slot = (position+i) % @ring
        n = [count-i, @ring-slot].min
        pieces << [yield(i), slot, n]
        i += n
      end
      @taps.each do |ctx, tap|
        triples = pieces.flat_map { |row, slot, n| [(tap*4)+row*row_bytes, slot*row_bytes, n*row_bytes] }
        Compute.check(Compute.side_copy(ctx, triples.pack('Q*'), to_ring))
      end
    end

    def forward(ids, mode, head, pad: ids.size, parents: nil)
      graph, _, arena = @active.first
      images = ids if ids.any?(&:negative?)
      ids = plain(ids) if images
      @rows.gather(ids) { |bytes| arena.pointer(graph.input*4, bytes) }
      images&.each_with_index do |id, i|
        next unless id.negative?
        raise ArgumentError, 'image tokens need an image encoder' unless @images
        image, = @images.fetch(id)
        raise 'Muse Glimmer images take one position per token' unless image.n_pos == image.count
        arena[(graph.input+i*@width)*4, @width*4] = @images.row(id)
      end
      positions = ((@position...@position+ids.size).to_a + [@position+ids.size-1]*(pad-ids.size)).pack('L<*')
      text_positions, seen_words = branch_words(ids.size, pad, parents) || [positions, chain_words(ids.size, pad)]
      if pad > ids.size
        padding = (pad-ids.size)*@width*4
        arena[(graph.input+ids.size*@width)*4, padding] = "\0" * padding
      end
      @active.each do |g, _, a|
        next if !head && g == @active.last.first
        a[g.position*4, positions.bytesize] = positions
        rope, seen = g.branch_inputs
        next unless rope
        a[rope*4, text_positions.bytesize] = text_positions
        a[seen*4, seen_words.bytesize] = seen_words
      end
      if head && @candidates.positive?
        g, _, a = @active.last
        history = g.write_penalties(a, @sampling, @history, ids)
        @history = history unless @pending
      end
      # Prompt batches take long enough to wait for asleep.
      Compute.check(Compute.run_chain(@chain, head ? @active.size : @active.size-1, mode, pad <= 16))
      @position += ids.size
      return unless head
      g, _, a = @active.last
      bytes = @candidates*8
      ids.size.times.map { |i| a[g.output*4+i*bytes, bytes] }
    end
  end
end
