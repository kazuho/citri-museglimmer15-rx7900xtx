require 'digest'
require_relative 'base'
require_relative 'core'
require_relative 'muse_glimmer'
require_relative 'muse_sampling'
require_relative 'muse_speculative'
require_relative 'shared_region'

class Citri::Engine::MuseGlimmer15::RX7900XTX
  # The prompt cache for Muse Glimmer: the target (MuseVerifier) and, with a
  # drafter, DFlash2 decoding. Sessions, parking and checkpoints are the
  # core's; a checkpoint holds the sliding-window rings of the target and the
  # drafter's K/V rings.
  class MusePromptCache < Citri::PromptCache

    # The graphs of a capacity: the verifier's layer groups, its output head
    # and the drafter, split for a shared region when share.
    Build = Struct.new(:capacity, :share, :body, :head, :drafter) do
      # The device memory they take: with a shared region, the arenas' own
      # memory, the region and the drafter's feature rings. Without one, the
      # memory of one session is in it.
      def bytes
        total = body.sum(&:arena_bytes) + head.arena_bytes
        return total + (drafter ? drafter.arena_bytes : 0) - shared_ranges.sum(&:saved_bytes) unless share
        total + SharedRegion.extra_bytes(body, drafter) + drafter.ring_bytes
      end

      # What the arenas have in common, without a shared region: the groups'
      # workspaces and the output head.
      def shared_ranges = share ? [] : [shared_workspace, shared_head]
      def shared_workspace = SharedRanges.new(body.to_h { |g| [g, g.workspace_span] })
      def shared_head = SharedRanges.new([head, drafter].compact.to_h { |g| [g, g.head_span] })
    end

    def self.build(model, draft_model, capacity, share: false)
      taps = draft_model ? draft_model.metadata.fetch('dflash.target_layers') : []
      body = MuseVerifierGraph.body(model, capacity, taps: taps, batch: MuseGlimmer::RING_SLACK, split_temporaries: share)
      drafter = MuseDrafter.new(draft_model, model, capacity, sources: body.filter_map(&:tap)) if draft_model
      Build.new(capacity, share, body, MuseVerifierGraph.head(model, capacity), drafter)
    end

    # Memory left free when the context size or the number of sessions is
    # chosen here: the driver's and this process's allocations beside the
    # arenas (about 32 MiB on an RX 7900 XTX) and some room for other processes.
    MARGIN = 100 * 2**20
    # Chosen context sizes are multiples of this, and at least this.
    STEP = 4096

    # The graphs that fit, and how they were chosen: :resident (all of it fits),
    # :shared (the drafter shares memory with prefill) or :reduced
    # (sharing, at a smaller context than requested; only when not
    # explicit). An explicit size gets no margin and is never reduced.
    # Raises when nothing fits.
    def self.plan(model, draft_model, requested, explicit:, available:)
      limit = explicit ? available : available-MARGIN
      resident = build(model, draft_model, requested)
      return [resident, :resident] if resident.bytes <= limit
      top = draft_model ? build(model, draft_model, requested, share: true) : resident
      return [top, :shared] if draft_model && top.bytes <= limit
      largest = largest_fit(model, draft_model, requested, top, limit)
      mib = ->(bytes) { bytes / 2**20 }
      hint = draft_model ? ' (or pass --disable-draft)' : ''
      if explicit
        detail = largest ? "up to #{largest.capacity} tokens fit" : 'no context fits'
        raise "GPU memory is full: a context of #{requested} tokens needs #{mib.(top.bytes)} MiB and " \
              "#{mib.(available)} MiB are free; #{detail}#{hint}"
      end
      unless largest
        raise "GPU memory is full: #{mib.(available)} MiB are free, too little for a context of #{STEP} tokens#{hint}"
      end
      [largest, :reduced]
    end

    # The largest multiple of STEP below requested whose graphs fit in limit
    # bytes: first where the line through the sizes at STEP and at requested
    # (top) meets the limit, then down a step at a time.
    def self.largest_fit(model, draft_model, requested, top, limit)
      share = !!draft_model
      return if requested <= STEP
      low = build(model, draft_model, STEP, share: share)
      low_bytes, top_bytes = low.bytes, top.bytes
      return unless low_bytes <= limit
      per_token = (top_bytes-low_bytes).fdiv(requested-STEP)
      capacity = per_token.positive? ? STEP + ((limit-low_bytes)/per_token).floor : requested
      capacity = (capacity/STEP*STEP).clamp(STEP, requested-STEP)
      while capacity > STEP
        candidate = build(model, draft_model, capacity, share: share)
        return candidate if candidate.bytes <= limit
        capacity -= STEP
      end
      low
    end

    # share_drafter: the drafter's arena and the target's prefill workspaces
    # share device memory (SharedRegion); the drafter's features then wait
    # in a ring until decoding. build: graphs (from build) for the first
    # bind, if its capacity and sharing match. gpu_sessions: the sessions that
    # the GPU holds, by default as many as fit beside the image encoder; one
    # if the drafter shares memory.
    def initialize(model, vocab, capacity, draft: nil, gpu_index: nil, images: nil, image_token: nil, share_drafter: false,
                   build: nil, gpu_sessions: nil, graphics_queue: false, wrap_drafter: :itself.to_proc, **options)
      super(capacity, **options)
      @gpu_sessions, @graphics_queue = gpu_sessions, graphics_queue
      @model, @vocab, @gpu_index, @images, @image_token = model, vocab, gpu_index, images, image_token
      @draft_model = GGUF.new(draft) if draft
      @share_drafter = share_drafter && !!draft
      @build = build
      @wrap_drafter = wrap_drafter
    end

    def resident_sessions = @slots&.count || 1

    # The bytes of each session in GPU memory.
    def session_bytes = @slots&.bytes

    # Without images (when the image encoder cannot fit).
    def disable_images
      @images = nil
      @target&.set_images(nil, nil)
    end

    # The VRAM that the image encoder could have, moving the drafter out.
    def room_for_images = Compute.vram_available(@gpu_index) + (@region && !@released ? @region.bytes : 0)

    # What a saved session (Citri::PromptCache#save_session) depends on: the
    # model files, by name, size and a digest of their first 4 MiB (the
    # metadata and the tensor layout), the options and the layer groups, which
    # change the state's layout, and the state's size.
    def fingerprint
      @files ||= [@model.path, @draft_model&.path].compact.map do |path|
        "#{File.basename(path)} #{File.size(path)} #{Digest::SHA256.hexdigest(File.binread(path, 4 << 20))}"
      end
      (['MuseGlimmer15/RX7900XTX'] + @files + [('drafter shares memory' if @share_drafter)].compact + ["#{MuseGlimmer::LAYERS_PER_GROUP} layers per group", "state #{state_bytes}"]).join('; ')
    end

    # The bytes the shared region saves (nil without one).
    def shared_bytes = @region&.saved_bytes

    # Allocates the device state, so that a context the card cannot hold fails
    # before the first request.
    def allocate(sampling) = bind(prepare_sampling(sampling, []), 0)

    private

    def prepare_sampling(sampling, ids) = sampling.for_generation(@vocab, ids)
    def begin_prompt
      @drafter&.flush_injection
      @encode_images = !!@images
    end

    def release_device
      @image_closer&.kill&.join
      @image_closer = nil
      @lifetime&.close
      @lifetime = nil
    end

    def bind(sampling, _prompt_tokens, slot: 0)
      open_graphs unless @target
      @slots&.use(slot)
      @target.sampling = sampling
    end

    def open_graphs
      # The new graphs allocate their memory anew, so the encoder gives it up.
      @images.close_gpu if @released
      @released = false
      release_graph
      @lifetime = Compute::Lifetime.new
      build, @build = @build, nil
      unless build && build.capacity == @capacity && build.share == @share_drafter
        build = self.class.build(@model, @draft_model, @capacity, share: @share_drafter)
      end
      graphs = build.body + [build.head]
      # With images encoded on the GPU, the drafter and the output head stay in
      # a region of their own when the drafter does not share one, so that the
      # encoder can take their memory (make_room).
      @slots = SessionSlots.new(build.body + [build.drafter].compact) unless @share_drafter
      @region = if @share_drafter
                  SharedRegion.new(graphs, build.drafter)
                elsif build.drafter && @images
                  SharedRegion.new([], build.drafter, slots: true, head: build.head)
                end
      common = [(build.shared_workspace unless @share_drafter), (build.shared_head unless @region)]
      taps = @draft_model ? @draft_model.metadata.fetch('dflash.target_layers') : []
      MuseVerifier.open(@model, @capacity, taps: taps, batch: MuseGlimmer::RING_SLACK,
                        gpu_index: @gpu_index, graphics_queue: @graphics_queue, lifetime: @lifetime, graphs: graphs, region: [@region, *common],
                        ring: (window if @share_drafter), slots: @slots) do |target|
        @target = target
        target.set_images(@images, @image_token) if @images
        if @draft_model
          MuseDraft.open(@draft_model, @model, @capacity, target, lifetime: @lifetime, graph: build.drafter, region: [@region, *common], slots: @slots) do |d|
            @drafter = @region ? ResidentDrafter.new(d, rings_stay: !!@slots) : d
          end
        end
      end
      add_sessions if @slots
      # The upload clears the first one.
      (1...resident_sessions).each do |slot|
        @target.rewind(0, nil, slot: slot)
        @drafter&.rewind(nil, slot: slot)
      end
      @slots&.use(0)
      if @images
        @vram = VRAMCounter.new(Compute.pci_address(@gpu_index))
        @images.gpu_address = @vram.address
        @images.gate = method(:make_room)
      end
    end

    # The sessions after the first. The number stays the same if the graphs are
    # opened again.
    def add_sessions
      if @gpu_sessions
        while @slots.count < @gpu_sessions
          next if @slots.add
          raise ArgumentError, "GPU memory is full: with a context of #{@capacity} tokens, #{@slots.count} of the #{@gpu_sessions} " \
                               "--gpu-sessions fit, at #{@slots.bytes / 2**20} MiB each"
        end
      else
        needed = @slots.bytes + MARGIN + (@images ? @images.gpu_bytes : 0)
        nil while Compute.vram_available(@gpu_index) >= needed && @slots.add
        @gpu_sessions = @slots.count
      end
    end

    # Before the image encoder opens on the GPU (Images#gate): leaves bytes
    # of VRAM free, giving the encoder the region's memory (the drafter's,
    # and with sharing the prefill workspaces') when needed. Refuses the
    # image when it cannot.
    def make_room(bytes)
      close_images_later
      available = Compute.vram_available(@gpu_index)
      return if available >= bytes
      unless @region && !@released && available + @region.bytes >= bytes
        raise ArgumentError, "GPU memory is full: an image needs #{bytes / 2**20} MiB and #{available / 2**20} MiB are free"
      end
      warn 'moving the drafter out of GPU memory for the image encoder'
      @drafter.evict
      used = @vram.used
      Compute.check(Compute.release_region(@region.region))
      @released = true
      @vram.wait { |now| now <= used - @region.bytes + VRAMCounter::SLACK }
      @before_encoder = @vram.used
    end

    # The encoder keeps its memory (1.7 GiB) for the images that follow one,
    # and gives it up when none has come for this long (seconds).
    IMAGES_IDLE = 120

    def close_images_later
      return if @image_closer&.alive?
      images = @images
      @image_closer = Thread.new do
        wait = IMAGES_IDLE
        loop do
          sleep wait
          # Nothing to do if restore_text has closed it.
          break unless images.gpu_open?
          left = IMAGES_IDLE - images.idle
          if left.positive?
            wait = left
            next
          end
          wait = 1
          closed = false
          @gpu.synchronize do
            left = IMAGES_IDLE - images.idle
            if left <= 0 && !@released
              images.close_gpu
              closed = true
            elsif left.positive?
              wait = left
            end
          end
          break if closed
        end
      rescue StandardError => e
        warn "closing the image encoder failed: #{e.full_message}"
      end
    end

    # Before the text model runs again: the encoder closes and the region
    # gets memory back; without sharing, the drafter comes back too (with
    # sharing, decode brings it back after prefill).
    def restore_text(timings)
      return unless @released
      excluded(timings) do
        @images.close_gpu
        @vram.wait { |now| now <= @before_encoder + VRAMCounter::SLACK }
        Compute.check(Compute.acquire_region(@region.region))
        @released = false
        unless @share_drafter
          warn 'reloading the drafter'
          @drafter.restore
        end
      end
    end

    def window = @draft_model&.metadata&.fetch('dflash.attention.sliding_window')

    # Moving the drafter is neither prefill nor decode.
    def excluded(timings, &work) = timings ? timings.excluded(&work) : yield

    # The drafter needs the features of the last positions of its window.
    def prefill_segment(ids, pos, stop, timings, slot: 0)
      @slots&.use(slot)
      # The images prefill will reach, encoded before it starts, since the
      # encoder may take the drafter's memory (make_room). Encoding is
      # neither prefill nor decode.
      if @encode_images
        @encode_images = false
        excluded(timings) { @images.encode(ids, pos) }
      end
      restore_text(timings)
      return prefill_shared(ids, pos, stop, timings) if @share_drafter
      window = self.window
      # Everything before this suffix falls out of the drafter's sliding window.
      @drafter.rewind(nil) if @drafter && stop-pos > window
      # A checkpoint at the stop holds the drafter's window. Where the cache
      # will keep none (or has no room, --cache-size 0), only decode needs it.
      kept = state_bytes <= @budget && checkpoint_plan[stop]
      tail = (kept ? stop : ids.size-1)-(window || 0)
      @target.prefill(ids.slice(pos, stop-pos), tails: true) do |first, n|
        begin
          timings&.advance_prompt(n)
        rescue Cancelled
          # The drafter may have skipped the prefix of this segment.
          if @drafter
            @target.rewind(0, nil)
            @drafter.rewind(nil)
            self.checkpoints = {}
          end
          raise
        end
        if @drafter
          from = [tail, first].max
          @drafter.inject(from, from-first, first+n-from) if first+n > from
        end
        take_turns
      end
    end

    # Lets another request use the GPU, and goes on in the slot that this one
    # has then.
    def take_turns
      slot = yield_generation
      @slots&.use(slot)
    end

    # With a shared region the drafter is out: the segment's rows that its
    # window will need go to the feature ring, injected at the end of
    # the system message and of the prompt.
    def prefill_shared(ids, pos, stop, timings)
      window = self.window
      excluded(timings) do
        @drafter.evict
        @target.restore_prefill_images
      end
      unless @drafter.deferred&.last == pos
        @drafter.forget_rings if @drafter.deferred
        @drafter.deferred = [pos, pos]
      end
      tail = stop-window
      @target.prefill(ids.slice(pos, stop-pos), tails: true) do |first, n|
        begin
          timings&.advance_prompt(n)
        rescue Cancelled
          @target.rewind(0, nil)
          @drafter.rewind(nil)
          self.checkpoints = {}
          raise
        end
        from = [tail, first].max
        @target.ring_store(from, from-first, first+n-from) if first+n > from
      end
      from = @drafter.deferred.first
      if stop-from > window
        @drafter.forget_rings
        from = stop-window
      end
      @drafter.deferred = [from, stop]
      # The checkpoints after the prompt's last segment and the system message
      # must hold a current drafter (see Citri::PromptCache), so the drafter
      # comes back now.
      restore_drafter(stop, timings) if stop == ids.size-1 || stop == @system_end
    end

    # The drafter back in the region, with the features the prompt left.
    def restore_drafter(boundary, timings)
      unless @drafter.resident?
        warn 'reloading the drafter'
        excluded(timings) { @drafter.restore }
      end
      from, to = @drafter.deferred
      @drafter.deferred = nil
      return unless from
      raise "deferred features end at #{to}, not #{boundary}" unless to == boundary
      (from...to).step(@target.batch) do |position|
        n = [to-position, @target.batch].min
        @target.ring_load(position, n)
        @drafter.inject(position, 0, n)
      end
    end

    def decode(ids, boundary, limit, sampling, seed, timings, slot: 0, &emit)
      @slots&.use(slot)
      restore_text(timings)
      restore_drafter(boundary, timings) if @share_drafter
      seed &= 2**64-1
      token = sampling.sample(@target.step(ids.last), seed, position = ids.size) { @target.logits(0) }
      @drafter&.inject(boundary, 0, 1, defer: true)
      timings&.finish_prompt
      if @drafter
        _, _, drafted, accepted, = MuseDFlash.decode(@target, @drafter, @vocab, token, limit, @capacity, @target.widest, sampling, seed,
                                                     between: method(:take_turns), drafter: @wrap_drafter.call(DFlash2::Drafter.new(@drafter, seed)), &emit)
        timings&.record_drafts(drafted, accepted)
      else
        limit.times do |i|
          break if Vocab.eog?(@vocab, token)
          yield token
          sampling = sampling.after_token(token)
          next unless i+1 < limit
          token = sampling.sample(@target.step(token), seed, position += 1) { @target.logits(0) }
          take_turns
        end
      end
    end
  end
end
