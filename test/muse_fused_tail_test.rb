require 'minitest/autorun'
require_relative '../lib/citri/engine/museglimmer15/rx7900xtx'

class MuseFusedTailTest < Minitest::Test
  Engine = Citri::Engine::MuseGlimmer15::RX7900XTX

  def setup
    @cache = Engine::MusePromptCache.allocate
    @target = Object.new
    def @target.tail_supported? = true
    def @target.widest = 16
    @cache.instance_variable_set(:@target, @target)
  end

  def tail(count, pos: 0)
    @cache.send(:fused_tail, Array.new(pos + count, 42), pos, pos + count - 1)
  end

  def test_keep_complete_prefill_groups_and_padded_batches
    (1..64).each do |count|
      rest = (count - 1) % 16
      assert_equal (rest < 8 ? rest : 0), tail(count, pos: 100)
    end
    [65, 66, 127, 512, 514].each { |n| assert_equal 0, tail(n) }
  end

  def test_boundaries_and_unsupported_schedules
    assert_equal 0, tail(4, pos: Citri::PromptCache::SPACING - 2)
    @cache.instance_variable_set(:@system_end, 2)
    assert_equal 0, tail(4)
    assert_equal 3, tail(4, pos: 2)
    @cache.instance_variable_set(:@images, true)
    assert_equal 0, @cache.send(:fused_tail, [1, 2, 3, -1, 5], 2, 4)
    @cache.instance_variable_set(:@share_drafter, true)
    assert_equal 0, tail(4, pos: 2)
    @cache.instance_variable_set(:@share_drafter, false)
    def @target.tail_supported? = false
    assert_equal 0, tail(4, pos: 2)
  end

  def test_fused_progress_and_handoff
    events = []
    timing = Object.new
    timing.define_singleton_method(:advance_prompt) { |n| events << [:progress, n] }
    @cache.define_singleton_method(:restore_text) { |_| }
    @cache.define_singleton_method(:checkpoint) { |pos| events << [:checkpoint, pos] }
    @cache.define_singleton_method(:take_turns) { events << :handoff }
    @target.define_singleton_method(:step_tail) { |_| [12, 1.0].pack('L<e') }
    sampling = Engine::Sampling.new(temperature: 0)
    catch(:done) do
      timing.define_singleton_method(:finish_prompt) { events << :finish; throw :done }
      @cache.send(:decode, [10, 11, 12], 0, 1, sampling, 1, timing)
    end
    assert_equal [[:progress, 2], [:checkpoint, 2], :handoff, :finish], events
  end

  def test_cancelled_progress_resets_both_states
    events = []
    timing = Object.new
    def timing.advance_prompt(_) = raise(Citri::Cancelled)
    drafter = Object.new
    @cache.instance_variable_set(:@drafter, drafter)
    @target.define_singleton_method(:rewind) { |pos, state| events << [pos, state] }
    drafter.define_singleton_method(:rewind) { |state| events << state }
    @cache.define_singleton_method(:checkpoints=) { |table| events << table }
    assert_raises(Citri::Cancelled) { @cache.send(:advance_prefill, timing, 3) }
    assert_equal [[0, nil], nil, {}], events
  end
end
