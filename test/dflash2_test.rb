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

  # Rounds over a toy target whose next token depends on the two before it.
  # Its drafter's scores are unrelated to it.
  class Toy
    TOKENS = 16
    def initialize
      rng = Random.new(11)
      @target = Hash.new { |h, k| h[k] = Array.new(TOKENS) { |t| t < 4 ? 1.5*rng.rand : -30.0 } }
      @lattice = 7.times.map do
        (0...TOKENS).to_a.concat(Array.new(TOKENS*TOKENS) { |i| i%TOKENS < 4 ? 2*rng.rand : -30.0 }).pack('e*')
      end.join
      16.times { |a| 16.times { |b| @target[[a, b]] } }
    end

    def lattice(*) = @lattice
    def rest_lattice = raise('no long round')
    def row(before) = (0...TOKENS).zip(@target[before.last(2)]).flatten.pack('L<e'*TOKENS)

    # The emitted tokens of one round from the anchor.
    def round(anchor, sampling, rng, draft_rng, wide)
      proposals = M::DFlash2.propose(self, 0, anchor, 8, sampling, draft_rng, 0.1)
      ids, parents = M::DFlash2.branch(@lattice, proposals, sampling, wide)
      texts = [[0, anchor]]
      ids.each_with_index { |id, i| texts << texts[parents[i+1]]+[id] }
      rows = texts.map { |text| row(text) }
      good, id, sampling = M::DFlash2.accept(proposals, rows.first(1+proposals.size), sampling, rng)
      path, id, = M::DFlash2.follow(ids, parents, rows, good, id, sampling, rng)
      @followed = @followed.to_i + path.size
      ids.first(good)+path.map { |r| ids[r-1] }+[id]
    end

    attr_reader :followed
  end

  def test_branches_keep_the_distribution
    toy = Toy.new
    sampling = M::Sampling.new(temperature: 1.0, top_p: 1.0)
    [false, true].each do |wide|
      rng, draft_rng = Random.new(3), Random.new(4)
      n = 10_000
      counts = Hash.new(0)
      n.times do
        text = toy.round(1, sampling, rng, draft_rng, wide)
        # Rounds end after any number of tokens: complete the text to three
        # tokens from the target itself.
        text << sampling.sample(toy.row([0, 1]+text), rng) while text.size < 3
        counts[text.first(3)] += 1
      end
      chance = lambda do |text|
        before = [0, 1]
        text.reduce(1.0) { |p, id| q = p*sampling.target(toy.row(before)).fetch(id); before += [id]; q }
      end
      texts = [0, 1, 2, 3].product([0, 1, 2, 3], [0, 1, 2, 3])
      chi = texts.sum { |t| e = n*chance.(t); (counts[t]-e)**2/e }
      # 63 degrees of freedom: 103 is passed once in a thousand.
      assert_operator chi, :<, 103, "wide: #{wide}"
    end
    assert_operator toy.followed, :>, 1_000
  end

  def test_branches_fill_the_empty_rows
    drafter = Drafter.new([0.5]*7)
    greedy = M::Sampling.new(temperature: 0)
    raw = drafter.lattice
    proposals = M::DFlash2.propose(drafter, 0, 1, 16, greedy, Random.new(1), 0.1)
    ids, parents = M::DFlash2.branch(raw, proposals, greedy, false)
    assert_equal [100, 101, 102], ids.first(3)
    assert_equal [nil, 0, 1, 2], parents.first(4)
    assert_equal [7, 8], [ids.size, parents.size]
    # The drawn path goes on (0.0625), then come the anchor's other tokens (0.033).
    assert_equal [[103, 1000, 1001], [3, 0, 0]], [ids[3, 3], parents[4, 3]]
    full = M::DFlash2.propose(Drafter.new([0.95]*15), 0, 1, 8, greedy, Random.new(1), 0.1)
    assert_equal full.map(&:first), M::DFlash2.branch(raw, full, greedy, true).first
  end
end
