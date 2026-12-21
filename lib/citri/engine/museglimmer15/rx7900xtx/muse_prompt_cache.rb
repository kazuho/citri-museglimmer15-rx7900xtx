require_relative 'base'
require_relative 'core'
require_relative 'muse_generation'

class Citri::Engine::MuseGlimmer15::RX7900XTX
  # The prompt cache for Muse Glimmer: the target (MuseVerifier) and, with a
  # drafter, DFlash2 decoding. Sessions, parking and checkpoints are the
  # core's; a checkpoint holds the sliding-window rings of the target and the
  # drafter's K/V rings.
  class MusePromptCache < Citri::PromptCache
    WIDTH = 8
    CONFIDENCE = 0.35

    def initialize(model, vocab, capacity, draft: nil, gpu_index: nil, images: nil, image_token: nil, **options)
      super(capacity, **options)
      @model, @vocab, @gpu_index, @images, @image_token = model, vocab, gpu_index, images, image_token
      @draft_model = GGUF.new(draft) if draft
    end

    # Allocates the device state of requests with these sampling settings,
    # so that a context the card cannot hold fails before the first request.
    def allocate(sampling) = bind(prepare_sampling(sampling, []), 0)

    private

    def prepare_sampling(sampling, ids) = sampling.for_generation(@vocab, ids)
    def begin_prompt = @drafter&.flush_injection

    def release_device
      @lifetime&.close
      @lifetime = nil
    end

    def bind(sampling, _prompt_tokens)
      candidates = sampling.greedy_throughout? ? 1 : sampling.top_k
      key = [candidates, sampling.presence_penalty, sampling.repetition_penalty]
      return if key == @configuration
      park(@session_limit) if @target
      release_graph
      @lifetime = Compute::Lifetime.new
      taps = @draft_model ? @draft_model.metadata.fetch('dflash.target_layers') : []
      MuseVerifier.open(@model, @capacity, taps: taps, batch: MuseGlimmer::RING_SLACK, candidates: candidates,
                        sampling: sampling, gpu_index: @gpu_index, lifetime: @lifetime) do |target|
        @target = target
        target.set_images(@images, @image_token) if @images
        MuseDraft.open(@draft_model, @model, @capacity, target, lifetime: @lifetime) { |d| @drafter = d } if @draft_model
      end
      @configuration = key
    end

    # The drafter needs the features of the last positions of its window.
    def prefill_segment(ids, pos, stop, timings)
      window = @draft_model&.metadata&.fetch('dflash.attention.sliding_window')
      # Everything before this suffix falls out of the drafter's sliding window.
      @drafter.rewind(nil) if @drafter && stop-pos > window
      tail = stop-(window || 0)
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

    def decode(ids, boundary, limit, sampling, seed, timings, &emit)
      rng = Random.new(seed)
      token = sampling.sample(@target.step(ids.last), rng)
      @drafter&.inject(boundary, 0, 1, defer: true)
      timings&.finish_prompt
      if @drafter
        _rounds, _emitted, proposed, accepted, _elapsed =
          MuseDFlash.decode(@target, @drafter, @vocab, token, limit, @capacity, WIDTH, sampling, rng,
                            Random.new(seed ^ 0x85ebca6b), CONFIDENCE, &emit)
        timings&.record_drafts(proposed, accepted)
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
