require 'minitest/autorun'
require_relative '../lib/citri/engine/museglimmer15/rx7900xtx/muse_verifier'

class MuseFullAttentionTest < Minitest::Test
  class Schedule < Citri::Engine::MuseGlimmer15::RX7900XTX::MuseVerifierGraph
    def initialize(batch, capacity)
      @batch, @capacity = batch, capacity
      @q16 = [2000, 1_048_576]
      @prompt_dispatches = []
      @prompt_kernels = {}
      @prompt_partials = {}
      @partial_slots = {}
      @gates_beside_attention = {}
      @rope, @seen = 700, 701
      @ops = []
      @kernels = []
    end

    attr_reader :prompt_dispatches, :ops

    def prompt_kernel(name, formats = nil)
      @prompt_kernels[[name, formats]] ||= begin
        id = @kernels.size
        @kernels << [name, formats]
        id
      end
    end

    def kernel_name(id) = @kernels.fetch(id).first

    def prompt_op(kernel, groups, args, first, count)
      @ops << [kernel, groups, args, first, count]
    end

    def run_schedule(args, heads:, merge:)
      stride = prompt_partial_stride(args)
      slots = prompt_partial_slots(stride)
      partial = 50_000
      @prompt_partials[[stride, slots]] = partial
      @partial_slots[partial] = slots
      schedule_prompt_attention([1, heads / 8], args, heads, merge)
    end
  end

  def attention_args(kvheads: 2, repeat: 16, ring: 0)
    [100, 200, 300, 0, 400, 128, kvheads, repeat, 1, 1, ring, 0]
  end

  def merge_args
    [13, 0, 500, 600, 128, 400, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
  end

  def test_full64_selected_for_16_to_1_gqa_prefill_batches_only
    s512 = Schedule.new(512, 70_000)
    assert s512.send(:full64_attention?, attention_args(kvheads: 2, repeat: 16, ring: 0))
    refute s512.send(:full64_attention?, attention_args(kvheads: 2, repeat: 16, ring: 2560))
    refute s512.send(:full64_attention?, attention_args(kvheads: 4, repeat: 8, ring: 0))

    [8, 16].each do |w|
      sw = Schedule.new(w, 70_000)
      refute sw.send(:full64_attention?, attention_args(kvheads: 2, repeat: 16, ring: 0))
    end
    [128, 256, 384, 512].each do |w|
      sw = Schedule.new(w, 70_000)
      assert sw.send(:full64_attention?, attention_args(kvheads: 2, repeat: 16, ring: 0))
    end
  end

  def test_prefill_dispatches_pack_q16_before_full64_with_16_heads_per_wg
    s = Schedule.new(512, 70_000)
    s.run_schedule(attention_args, heads: 32, merge: merge_args)

    names = s.prompt_dispatches.map { |d| s.kernel_name(d[0]) }
    assert_equal %w[muse_pack_q16 muse_prompt_attention_full64], names

    pack, attn = s.prompt_dispatches
    pack_params = pack[1].unpack('L5')
    assert_equal [100, 2000, 32, 512, 512], pack_params
    assert_equal [32, 32], pack[2, 2]

    attn_params = attn[1].unpack('L14')
    assert_equal 2000, attn_params[0]
    assert_equal [3, 2], attn[2]
    assert_equal 32, attn[3]
    assert_equal 1, s.ops.size
    assert_equal 31, s.ops.first[2][0]
  end

  def test_short_verification_keeps_full_short_without_q16_pack
    s = Schedule.new(16, 70_000)
    s.run_schedule(attention_args, heads: 32, merge: merge_args)

    names = s.prompt_dispatches.map { |d| s.kernel_name(d[0]) }
    assert_equal %w[muse_prompt_attention_full_short], names
    assert_equal 100, s.prompt_dispatches.first[1].unpack1('L')
    assert_equal [48, 4], s.prompt_dispatches.first[2]
  end
end
