require 'minitest/autorun'
require_relative '../lib/citri/engine/museglimmer15/rx7900xtx'

class MusePromptCacheTest < Minitest::Test
  Engine = Citri::Engine::MuseGlimmer15::RX7900XTX
  WINDOW = 32

  class Probe < Engine::MusePromptCache
    class Target
      attr_reader :tokens

      def initialize = @tokens = []
      def position = @tokens.size
      def snapshot = @tokens.dup
      def rewind(position, state) = @tokens.replace(state || [])
      def batch = 512
      def restore_prefill_images; end
      def ring_store(*); end
      def ring_load(*); end

      def prefill(ids, tails:)
        first = position
        @tokens.concat(ids)
        yield first, ids.size
      end
    end

    class Draft
      def initialize = @rows = []
      def rewind(rows) = @rows = rows&.dup || []
      def snapshot = @rows.dup
      def flush_injection; end
      def restore_image; end

      def inject(position, _row, count)
        @rows = (@rows + (position...position + count).to_a).last(WINDOW)
      end
    end

    attr_reader :segments, :checkpoints, :parked

    def initialize(header_checkpoint: true, budget: 2, storage: :ram, shared: false, sessions: 1)
      super(nil, nil, 32_768, header_checkpoint: header_checkpoint, storage: storage, sessions: sessions)
      @budget = budget
      @target = Target.new
      @segments = []
      @share_drafter = shared
      @drafter = Engine::ResidentDrafter.new(Draft.new) if shared
    end

    private

    def bind(*) = nil
    def prepare_sampling(*) = nil
    def state_bytes = 1
    def snapshot(defer:) = [nil, [@target.snapshot, @drafter&.snapshot]]
    def window = WINDOW

    def prefill_segment(ids, pos, stop, _timings)
      @segments << [pos, stop]
      return super if @share_drafter
      @target.tokens.concat(ids.slice(pos, stop - pos))
    end
  end

  def generate(cache, ids, reuse: true, key: :same)
    marker = ids.index(42)
    cache.generate(ids, 0, sampling: nil, seed: nil, reuse: reuse, key: key, header_position: (marker + 1 if marker))
  end

  def test_extending_a_matching_header_across_turns
    cache = Probe.new
    header = [0] * 778 + [42]
    generate(cache, header + [1] * 21)
    assert_equal [[0, 779], [779, 799]], cache.segments
    assert_equal [779, 799], cache.checkpoints.keys

    generate(cache, header + [2] * 21)
    assert_equal [779, 799], cache.segments.last
    assert_equal [779, 799], cache.checkpoints.keys

    generate(cache, [3] + header.drop(1) + [2] * 21)
    assert_equal [[0, 779], [779, 799]], cache.segments.last(2)

    generate(cache, [3] + header.drop(1) + [2] * 21, key: :other)
    assert_equal [[0, 779], [779, 799]], cache.segments.last(2)
  end

  def test_header_checkpoint_requirements
    header = [0] * 778 + [42]
    [
      [Probe.new(header_checkpoint: false), header + [1] * 21, true],
      [Probe.new(budget: 1), header + [1] * 21, true],
      [Probe.new(storage: :file), header + [1] * 21, true],
      [Probe.new, header + [1] * 21, false],
      [Probe.new, [42] + [1] * 799, true],
      [Probe.new, [1] * 800, true]
    ].each do |cache, ids, reuse|
      generate(cache, ids, reuse: reuse)
      assert_equal [[0, 799]], cache.segments
      assert_equal [799], cache.checkpoints.keys
    end
  end

  def test_header_and_question_checkpoints_coexist_in_a_long_prompt
    cache = Probe.new(budget: 5)
    prompt = [0] * 778 + [42] + [1] * (20_000 - 779)
    generate(cache, prompt)
    assert_equal [779, 8192, 16_384, 19_456, 19_999], cache.checkpoints.keys

    generate(cache, prompt.first(19_900) + [2] * 100)
    assert_equal [19_456, 19_999], cache.segments.last
    assert_includes cache.checkpoints, 779
  end

  def test_shared_drafter_snapshots_hold_the_window_at_the_header_and_tip
    cache = Probe.new(shared: true)
    header = [0] * 778 + [42]
    assert_output(nil, /reloading the drafter/) { generate(cache, header + [1] * 21) }
    assert_equal [779, 799], cache.checkpoints.keys
    cache.checkpoints.each do |position, (_, snapshots)|
      assert_equal (position - WINDOW...position).to_a, snapshots.fetch(1)
    end

    assert_output(nil, /reloading the drafter/) { generate(cache, header + [2] * 21) }
    assert_equal [779, 799], cache.segments.last
    assert_equal (799 - WINDOW...799).to_a, cache.checkpoints.fetch(799).last.last
  end

  def test_header_does_not_displace_a_parked_session
    cache = Probe.new(sessions: 2)
    parked = Citri::PromptCache::Parked.new(:parked, [], nil, nil, {}, 1)
    cache.parked << parked
    generate(cache, [0] * 778 + [42] + [1] * 21)
    assert_equal [[0, 799]], cache.segments
    assert_equal [799], cache.checkpoints.keys
    assert_equal [parked], cache.parked
  end

  def test_header_is_skipped_when_long_prompt_needs_its_budget
    cache = Probe.new(budget: 4)
    prompt = [0] * 778 + [42] + [1] * (20_000 - 779)
    generate(cache, prompt)
    assert_equal [0, 8192], cache.segments.first
    assert_equal [8192, 16_384, 19_456, 19_999], cache.checkpoints.keys
  end

  def test_engine_only_schedules_a_header_for_chat
    ids = [0] * 778 + [42] + [1] * 21
    [nil, Engine::MuseChat.new([{'role' => 'user', 'content' => 'Hi'}], [], 'auto', reasoning: 'low')].each do |conversation|
      cache = Probe.new
      engine = Engine.allocate
      engine.instance_variable_set(:@cache, cache)
      engine.instance_variable_set(:@system_end_token, 42)
      prepared = Engine::Prepared.new(ids, nil, conversation, {})
      request = Citri::OpenAI::Request.new(stops: [], reuse: true)
      engine.complete(prepared, request, 0, Citri::OpenAI::Timings.new) {}
      expected = conversation ? [779, 799] : [799]
      assert_equal expected, cache.checkpoints.keys
    end
  end
end
