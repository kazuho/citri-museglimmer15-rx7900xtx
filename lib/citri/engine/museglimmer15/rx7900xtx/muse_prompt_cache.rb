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

    # The graphs of a capacity, but for the output head (which depends on
    # the sampling settings): the verifier's layer groups and the drafter,
    # split for a shared region when share.
    Build = Struct.new(:capacity, :share, :body, :drafter) do
      # The device memory they take with this head: with a shared region,
      # the arenas' own memory, the region and the drafter's feature rings.
      def bytes(head)
        total = body.sum(&:arena_bytes) + head.arena_bytes
        return total + (drafter ? drafter.arena_bytes : 0) unless share
        total + SharedRegion.extra_bytes(body, drafter) + drafter.ring_bytes
      end
    end

    def self.configuration(sampling)
      candidates = sampling.greedy_throughout? ? 1 : sampling.top_k
      [candidates, sampling.presence_penalty, sampling.repetition_penalty]
    end

    def self.build(model, draft_model, capacity, share: false)
      taps = draft_model ? draft_model.metadata.fetch('dflash.target_layers') : []
      body = MuseVerifierGraph.body(model, capacity, taps: taps, batch: MuseGlimmer::RING_SLACK, split_temporaries: share)
      drafter = MuseDrafter.new(draft_model, model, capacity, sources: body.filter_map(&:tap)) if draft_model
      Build.new(capacity, share, body, drafter)
    end

    # The settings with the largest output head that a request can ask for:
    # the most candidates, and penalties (whose values do not change sizes).
    WIDEST = Sampling.new(top_k: 64, presence_penalty: 1.0, repetition_penalty: 1.1)

    def self.head(model, capacity, sampling)
      MuseVerifierGraph.head(model, capacity, candidates: configuration(sampling).first, sampling: sampling)
    end

    # The memory of a build with the widest head, which the plan must fit.
    def self.widest_bytes(model, build) = build.bytes(head(model, build.capacity, WIDEST))

    # Memory left free when the context size is chosen here: the driver's
    # and this process's allocations beside the arenas (about 32 MiB on an
    # RX 7900 XTX) and some room for other processes.
    MARGIN = 100 * 2**20
    # Chosen context sizes are multiples of this, and at least this.
    STEP = 4096

    # The graphs that fit with any request's sampling settings (bind adds
    # the head), and how they were chosen: :resident (all of it fits),
    # :shared (the drafter shares memory with prefill) or :reduced
    # (sharing, at a smaller context than requested; only when not
    # explicit). An explicit size gets no margin and is never reduced.
    # Raises when nothing fits.
    def self.plan(model, draft_model, requested, explicit:, available:)
      limit = explicit ? available : available-MARGIN
      resident = build(model, draft_model, requested)
      return [resident, :resident] if widest_bytes(model, resident) <= limit
      top = draft_model ? build(model, draft_model, requested, share: true) : resident
      return [top, :shared] if draft_model && widest_bytes(model, top) <= limit
      largest = largest_fit(model, draft_model, requested, top, limit)
      mib = ->(bytes) { bytes / 2**20 }
      hint = draft_model ? ' (or pass --disable-draft)' : ''
      if explicit
        detail = largest ? "up to #{largest.capacity} tokens fit" : 'no context fits'
        raise "GPU memory is full: a context of #{requested} tokens needs #{mib.(widest_bytes(model, top))} MiB and " \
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
      low_bytes, top_bytes = widest_bytes(model, low), widest_bytes(model, top)
      return unless low_bytes <= limit
      per_token = (top_bytes-low_bytes).fdiv(requested-STEP)
      capacity = per_token.positive? ? STEP + ((limit-low_bytes)/per_token).floor : requested
      capacity = (capacity/STEP*STEP).clamp(STEP, requested-STEP)
      while capacity > STEP
        candidate = build(model, draft_model, capacity, share: share)
        return candidate if widest_bytes(model, candidate) <= limit
        capacity -= STEP
      end
      low
    end

    # share_drafter: the drafter's arena and the target's prefill workspaces
    # share device memory (SharedRegion); the drafter's features then wait
    # in a ring until decoding. build: graphs (from build) for the first
    # bind, if its capacity and sharing match.
    def initialize(model, vocab, capacity, draft: nil, gpu_index: nil, images: nil, image_token: nil, share_drafter: false,
                   build: nil, header_checkpoint: false, **options)
      super(capacity, **options)
      @model, @vocab, @gpu_index, @images, @image_token = model, vocab, gpu_index, images, image_token
      @draft_model = GGUF.new(draft) if draft
      @share_drafter = share_drafter && !!draft
      @build = build
      @header_checkpoint = header_checkpoint
    end

    def generate(ids, limit, reuse:, header_position: nil, **options, &emit)
      @header_scheduled = false
      @header_position = if @header_checkpoint && reuse && !@file_backed && header_position &&
                            header_position.between?(512, Citri::PromptCache::SPACING - 1) && header_position < ids.size - 1
                           header_position
                         end
      super(ids, limit, reuse: reuse, **options, &emit)
    end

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

    # Allocates the device state of requests with these sampling settings,
    # so that a context the card cannot hold fails before the first request.
    def allocate(sampling) = bind(prepare_sampling(sampling, []), 0)

    private

    def next_stop(pos)
      stop = super
      return stop unless @header_position && pos.zero? && @header_position < stop
      # Reserve room for every ordinary stop even if thinning could later
      # discard some. The extra snapshot must fit alongside parked sessions.
      ordinary = (@checkpoint_boundary - 1) / Citri::PromptCache::SPACING + 1
      ordinary += 1 if @question_edge
      return stop if (ordinary + 1) * state_bytes + parked_bytes > @budget
      @header_scheduled = true
      @header_position
    end

    def checkpoint_plan
      plan = super
      plan[@header_position] = true if @header_scheduled
      plan
    end

    # Give the common header one extra checkpoint when the usual checkpoints
    # and parked sessions leave enough host memory.
    def checkpoint(position)
      header = @checkpoints[@header_position] if @header_position
      super
      return unless header && !@checkpoints.key?(@header_position)
      return if (@checkpoints.size + 1) * state_bytes + parked_bytes > @budget
      self.checkpoints = { @header_position => header }.merge(@checkpoints)
    end

    def prepare_sampling(sampling, ids) = sampling.for_generation(@vocab, ids)
    def begin_prompt
      @drafter&.flush_injection
      @encode_images = !!@images
    end

    def release_device
      @lifetime&.close
      @lifetime = nil
    end

    def bind(sampling, _prompt_tokens)
      key = self.class.configuration(sampling)
      return if key == @configuration
      park(@session_limit) if @target
      # The new graphs allocate their memory anew, so the encoder gives it up.
      @images.close_gpu if @released
      @released = false
      release_graph
      @lifetime = Compute::Lifetime.new
      build, @build = @build, nil
      unless build && build.capacity == @capacity && build.share == @share_drafter
        build = self.class.build(@model, @draft_model, @capacity, share: @share_drafter)
      end
      graphs = build.body + [self.class.head(@model, @capacity, sampling)]
      # With images encoded on the GPU, the drafter stays in a region of its
      # own when it does not share one, so that the encoder can take its
      # memory (make_room).
      @region = if @share_drafter
                  SharedRegion.new(graphs, build.drafter)
                elsif build.drafter && @images
                  SharedRegion.new([], build.drafter)
                end
      taps = @draft_model ? @draft_model.metadata.fetch('dflash.target_layers') : []
      MuseVerifier.open(@model, @capacity, taps: taps, batch: MuseGlimmer::RING_SLACK, candidates: key.first, sampling: sampling,
                        gpu_index: @gpu_index, lifetime: @lifetime, graphs: graphs, region: (@region if @share_drafter),
                        ring: (window if @share_drafter)) do |target|
        @target = target
        target.set_images(@images, @image_token) if @images
        if @draft_model
          MuseDraft.open(@draft_model, @model, @capacity, target, lifetime: @lifetime, graph: build.drafter, region: @region) do |d|
            @drafter = @region ? ResidentDrafter.new(d) : d
          end
        end
      end
      @configuration = key
      if @images
        @vram = VRAMCounter.new(Compute.pci_address(@target.context))
        @images.gpu_address = @vram.address
        @images.gate = method(:make_room)
      end
    end

    # Before the image encoder opens on the GPU (Images#gate): leaves bytes
    # of VRAM free, giving the encoder the region's memory (the drafter's,
    # and with sharing the prefill workspaces') when needed. Refuses the
    # image when it cannot.
    def make_room(bytes)
      available = Compute.vram_available(@gpu_index)
      return if available >= bytes
      unless @region && !@released && available + @region.bytes >= bytes
        message = "GPU memory is full: an image needs #{bytes / 2**20} MiB and #{available / 2**20} MiB are free"
        warn "error: refusing an image: #{message}"
        raise ArgumentError, message
      end
      warn 'moving the drafter out of GPU memory for the image encoder'
      @drafter.evict
      used = @vram.used
      Compute.check(Compute.release_region(@region.region))
      @released = true
      @vram.wait { |now| now <= used - @region.bytes + VRAMCounter::SLACK }
      @before_encoder = @vram.used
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
    def prefill_segment(ids, pos, stop, timings)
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
        next unless @drafter
        from = [tail, first].max
        @drafter.inject(from, from-first, first+n-from) if first+n > from
      end
    end

    # With a shared region the drafter is out: the segment's rows that its
    # window will need go to the feature ring, injected once the prompt's
    # last segment is done.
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
      # The prompt tip and the reusable header need current drafter rings.
      restore_drafter(stop, timings) if stop == ids.size-1 || (stop == @header_position && checkpoint_plan[stop])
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

    def decode(ids, boundary, limit, sampling, seed, timings, &emit)
      restore_text(timings)
      restore_drafter(boundary, timings) if @share_drafter
      rng = Random.new(seed)
      token = sampling.sample(@target.step(ids.last), rng)
      @drafter&.inject(boundary, 0, 1, defer: true)
      timings&.finish_prompt
      if @drafter
        _, _, drafted, accepted, = MuseDFlash.decode(@target, @drafter, @vocab, token, limit, @capacity, @target.widest, sampling, rng,
                                                     Random.new(seed ^ 0x85ebca6b), DFlash2::MIN_SURVIVAL, &emit)
        timings&.record_drafts(drafted, accepted)
      else
        limit.times do |i|
          break if Vocab.eog?(@vocab, token)
          yield token
          sampling = sampling.after_token(token)
          token = sampling.sample(@target.step(token), rng) if i+1 < limit
        end
      end
    end
  end
end
