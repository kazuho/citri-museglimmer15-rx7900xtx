require 'minitest/autorun'
require_relative '../lib/citri/engine/museglimmer15/rx7900xtx/dflash2'
require_relative '../lib/citri/engine/museglimmer15/rx7900xtx/sampling'

class DFlash2Test < Minitest::Test
  M = Citri::Engine::MuseGlimmer15::RX7900XTX

  # A drafter whose proposal i is token 100+i, with the given confidences.
  class Drafter
    attr_reader :rests
    def initialize(confidences)
      @confidences, @rests = confidences, 0
    end

    def lattice(*) = rows(0...7)
    def rest_lattice = (@rests += 1; rows(7...15))

    private

    # Row i's candidates are 100+i and fifteen others that share the rest of
    # the probability; every predecessor scores them alike.
    def rows(range)
      range.map do |i|
        p = @confidences.fetch(i)
        ids = [100+i, *(1000...1015)]
        scores = [Math.log(p), *[Math.log((1-p)/15)]*15]
        (ids + scores*16).pack('e*')
      end.join
    end
  end

  def propose(confidences, width: 16)
    drafter = Drafter.new(confidences)
    greedy = M::Sampling.new(temperature: 0)
    ids = M::DFlash2.propose(drafter, 0, 1, width, greedy, Random.new(1), M::DFlash2::MIN_SURVIVAL).map(&:first)
    [ids, drafter.rests]
  end

  def test_a_long_round_needs_seven_likely_proposals
    assert_equal [(100...115).to_a, 1], propose([0.95]*15)
    # 0.95**7 is above LONG_SURVIVAL and 0.9**7 below it.
    assert_equal [(100...107).to_a, 0], propose([0.9]*15)
    assert_equal [(100...107).to_a, 0], propose([0.95]*15, width: 8)
  end

  def test_a_round_ends_when_a_proposal_is_unlikely_to_count
    # 0.5**3 is above MIN_SURVIVAL and 0.5**4 below it.
    assert_equal [(100...103).to_a, 0], propose([0.5]*15)
    assert_equal [(100...107).to_a, 0], propose([0.9]*3 + [0.3] + [0.9]*11)
    # A long round's rows cost the same whether they hold proposals or not.
    assert_equal [(100...115).to_a, 1], propose([0.95]*9 + [0.2]*6)
  end
end
