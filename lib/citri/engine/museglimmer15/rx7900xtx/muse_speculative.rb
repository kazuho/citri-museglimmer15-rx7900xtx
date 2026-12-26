require_relative 'base'
require_relative 'muse_verifier'
require_relative 'muse_drafter'
require_relative 'muse_sampling'
require_relative 'dflash2'

class Citri::Engine::MuseGlimmer15::RX7900XTX
  # Runs the Muse Glimmer drafter on the target's device. Committed rows
  # stay in the target's tap groups: the drafter gathers them on the GPU, so
  # they must be injected before the target's next run replaces them.
  # Deferred rows (at most sixteen) run with the next forecast; others run
  # at once, sixteen at a time, without a forecast.
  class MuseDraft
    # With a lifetime (the server's), the drafter outlives the block and can
    # save and restore its K/V rings.
    # graph: the MuseDrafter, when the caller built it (for a SharedRegion,
    # region:). slots: the SessionSlots, if there are several.
    def self.open(draft, target, capacity, verifier, lifetime: nil, graph: nil, region: nil, slots: nil)
      contexts, offsets = verifier.tap_sources.transpose
      graph ||= MuseDrafter.new(draft, target, capacity, sources: offsets)
      raise ArgumentError, "the drafter's sources are not the verifier's taps" unless graph.sources == offsets
      embedding = Weights::MappedRows.new(target.path, target.tensors.fetch('token_embd.weight'))
      lifetime&.defer { embedding.close }
      graph.run(resident: true, shared: contexts, lifetime: lifetime, region: [region, slots]) do |ctx, arena, _|
        yield new(graph, ctx, arena, embedding, slots)
      end
    ensure
      embedding&.close unless lifetime
    end

    def state_bytes = @graph.state_ranges.sum { |_, words| words*4 }

    # The arena as uploaded, after another user of the shared region.
    def restore_image = Compute.check(Compute.restore_image(@ctx))

    # The K/V rings after the committed rows, including a deferred set, as
    # [ranges, nil] for the prompt cache.
    def snapshot(slot: nil)
      @slots&.use(slot) if slot
      wait_async_inject
      flush_injection
      Compute.check(Compute.run_chain([@ctx], 1, Compute::SAVE_STATE))
      [Compute.read_state(@arena, @graph.state_ranges), nil]
    end

    def begin_snapshot(slot: nil)
      @slots&.use(slot) if slot
      flush_injection
      arena, ranges, ctx = @arena, @graph.state_ranges, @ctx
      if ENV['CITRI_ASYNC_SNAPSHOT'] == '1'
        Compute.check(Compute.run_chain_async([ctx], 1, Compute::SAVE_STATE))
        return -> { Compute.check(Compute.wait_async(ctx)); [Compute.read_state(arena, ranges), nil] }
      end
      Compute.check(Compute.run_chain([ctx], 1, Compute::SAVE_STATE))
      -> { [Compute.read_state(arena, ranges), nil] }
    end

    # Wait for an inject submitted without waiting (see forecast async:).
    def wait_async_inject
      return unless @async_inject
      @async_inject = false
      Compute.check(Compute.wait_async(@ctx))
    end

    # Rings from a snapshot, or cleared (nil): a cleared drafter sees no
    # context until rows are injected again.
    def rewind(snapshot, slot: nil)
      @slots&.use(slot) if slot
      wait_async_inject
      @pending = nil
      Compute.write_state(@arena, @graph.state_ranges, snapshot&.first)
      Compute.check(Compute.run_chain([@ctx], 1, Compute::LOAD_STATE))
    end

    # Injects a deferred set now, while the target's last run still holds
    # its rows.
    def flush_injection
      pending, @pending = @pending, nil
      forecast(pending, pending[0], 0, MuseDrafter::INJECT_MODE) if pending
    end

    # The rows to inject are in memory that all sessions use.
    def leave_slot(_slot) = flush_injection
    def enter_slot(_slot); end

    def initialize(graph, ctx, arena, embedding, slots = nil)
      (@slots = slots)&.join(self)
      @graph, @ctx, @arena, @embedding = graph, ctx, arena, embedding
      @seconds = Hash.new(0.0)
      @pending = nil
    end

    # Rows first...first+count of the target's last run hold the features of
    # positions position... .
    def inject(position, first, count, defer: false)
      @seconds ||= Hash.new(0.0)
      # A deferred set that no forecast took (past the context's end) is
      # stale once the target has run again.
      @pending = nil
      (0...count).step(MuseDrafter::BLOCK) do |i|
        n = [count-i, MuseDrafter::BLOCK].min
        if defer && n == count
          @pending = [position, first, n]
        else
          last = i + MuseDrafter::BLOCK >= count
          forecast([position+i, first+i, n], position+i, 0, MuseDrafter::INJECT_MODE,
                   async: last && ENV['CITRI_ASYNC_INJECT'] == '1')
        end
      end
    end

    # The forecast for the block at pos..pos+15 that starts with the anchor,
    # as dflash2.comp's lattice rows: sixteen candidates and 256 scores per
    # proposal row.
    attr_reader :seconds

    def lattice(pos, anchor)
      @seconds ||= Hash.new(0.0)
      forecast(@pending, pos, anchor)
      @pending = nil
      t = Process.clock_gettime(Process::CLOCK_MONOTONIC)
      result = @arena[@graph.output*4, @graph.lattice_bytes]
      @seconds[:read] += Process.clock_gettime(Process::CLOCK_MONOTONIC)-t
      result
    end

    # The lattice rows of the block's other proposals, after lattice.
    def rest_lattice
      t = Process.clock_gettime(Process::CLOCK_MONOTONIC)
      Compute.check(Compute.run_chain([@ctx], 1, MuseDrafter::REST_MODE, true))
      @seconds[:rest] += Process.clock_gettime(Process::CLOCK_MONOTONIC)-t
      @seconds[:rests] += 1
      @arena[@graph.output*4+@graph.lattice_bytes, @graph.rest_bytes]
    end

    # GPU times of the last run, by kernel.
    def times = @graph.prompt_times(@ctx)

    private

    def forecast(rows, pos, anchor, mode = 1, async: false)
      wait_async_inject
      position, first, count = rows || [pos+MuseDrafter::BLOCK-1, 0, 0]
      # Without rows, row 0 writes into a block slot the forecast overwrites.
      # Rows past the count repeat the last position, which writes no K/V.
      injected = (position...position+[count, 1].max).to_a
      injected += [injected.last]*(MuseDrafter::BLOCK-injected.size)
      @arena[@graph.gather*4, 8] = [count, first].pack('L<2')
      @arena[@graph.inject_position*4, 4*MuseDrafter::BLOCK] = injected.pack('L<*')
      @arena[@graph.position*4, 4*MuseDrafter::BLOCK] = (pos...pos+MuseDrafter::BLOCK).to_a.pack('L<*')
      if mode == 1
        @embedding.gather([anchor]) { |bytes| @arena.pointer(@graph.input*4, bytes) }
        @arena[@graph.anchor*4, 4] = [anchor].pack('L<')
      end
      t = Process.clock_gettime(Process::CLOCK_MONOTONIC)
      if async
        Compute.check(Compute.run_chain_async([@ctx], 1, mode))
        @async_inject = true
      else
        Compute.check(Compute.run_chain([@ctx], 1, mode, true))
      end
      key = mode == 1 ? :run : :inject
      @seconds[key] += Process.clock_gettime(Process::CLOCK_MONOTONIC)-t
      @seconds[mode == 1 ? :runs : :injections] += 1
    end
  end

  # The DFlash2 rounds after the first sampled token (the anchor): the
  # drafter forecasts a block after each anchor, and the target verifies
  # the anchor and a tree of the likeliest tokens after it in one pass (seven
  # tokens or fifteen, up to width-1: see DFlash2.tree). Yields each emitted
  # token, at most limit, and stops at an end-of-generation token. The
  # anchor's deferred injection must be pending in the drafter. between is
  # called between rounds, and may save the state of both and restore it.
  module MuseDFlash
    def self.decode(v, d, vocab, anchor, limit, capacity, width, sampling, rng, draft_rng, min_survival, between: nil)
      clock = -> { Process.clock_gettime(Process::CLOCK_MONOTONIC) }
      rounds = emitted = proposed = accepted = 0
      elapsed = Hash.new(0.0)
      emit = lambda do |id|
        break false if Vocab.eog?(vocab, id)
        yield id
        emitted += 1
        emitted < limit
      end
      pace = DFlash2::Pace.new
      live = emit.call(anchor)
      while live
        sampling = sampling.after_token(anchor)
        pos = v.position
        t = clock.call
        fits = [width, 8].find { |w| w <= width && pos+w <= capacity }
        proposals, ids, parents = [], [], nil
        if fits && sampling.penalties?
          # Penalties count the tokens before each row, for a chain of rows.
          proposals = DFlash2.propose(d, pos, anchor, fits, sampling, draft_rng, min_survival)
          ids = proposals.map(&:first)
        elsif fits
          ids, parents, ms = DFlash2.tree(d, pos, anchor, fits, sampling, pace)
        end
        elapsed[:draft] += clock.call-t
        t = clock.call
        rows = v.verify([anchor]+ids, parents: parents)
        elapsed[:verify_run] += clock.call-t
        good, next_id, sampling = DFlash2.accept(proposals, rows.first(1+proposals.size), sampling, rng)
        path = (1..good).to_a
        if parents
          more, next_id, sampling = DFlash2.follow(ids, parents, rows, good, next_id, sampling, rng)
          path += more
          pace.add(path.size+1, ms)
        end
        v.commit([0]+path)
        good = path.size
        t = clock.call
        d.inject(pos, 0, 1+good, defer: true)
        elapsed[:features] += clock.call-t
        rounds += 1
        if rounds == 20 && ENV['CITRI_PROFILE_DRAFT']
          d.times.sort_by { |_, ms| -ms }.each { |name, ms| warn 'draft GPU %-50s %8.3f ms' % [name, ms] }
          if ids.size == width-1
            v.verification_times(width).sort_by { |_, ms| -ms }.each { |name, ms| warn "verify #{width} GPU %-50s %8.3f ms" % [name, ms] }
          end
        end
        accepted += good
        proposed += ids.size
        path.each { |row| live = emit.call(ids[row-1]); break unless live }
        anchor = next_id
        live = emit.call(anchor) if live
        between&.call if live
      end
      [rounds, emitted, proposed, accepted, elapsed]
    end
  end
end
