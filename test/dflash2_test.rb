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

  # Rounds over a toy target whose next token depends on the two before it.
  # Its drafter's scores are unrelated to it.
  class Toy
    TOKENS = 16
    def initialize
      rng = Random.new(11)
      @target = Hash.new { |h, k| h[k] = Array.new(TOKENS) { |t| t < 4 ? 1.5*rng.rand : -30.0 } }
      @lattice = 15.times.map do
        (0...TOKENS).to_a.concat(Array.new(TOKENS*TOKENS) { |i| i%TOKENS < 4 ? 2*rng.rand : -30.0 }).pack('e*')
      end.join
      16.times { |a| 16.times { |b| @target[[a, b]] } }
    end

    def lattice(*) = @lattice.byteslice(0, 7*1088)
    def rest_lattice = (@rests = @rests.to_i+1; @lattice.byteslice(7*1088..))
    def row(before) = (0...TOKENS).zip(@target[before.last(2)]).flatten.pack('L<e'*TOKENS)

    # The emitted tokens of one round from the anchor, at position 0.
    def round(anchor, sampling, seed, wide)
      pace = M::DFlash2::Pace.new
      pace.add(0, 1e9) if wide # any extra token pays
      ids, parents = M::DFlash2.tree(self, 0, anchor, wide ? 16 : 8, sampling, seed, pace)
      @widths = (@widths || []) | [ids.size]
      texts = [[0, anchor]]
      ids.each_with_index { |id, i| texts << texts[parents[i+1]]+[id] }
      rows = texts.map { |text| row(text) }
      path, id, = M::DFlash2.follow(ids, parents, rows, sampling, seed, 0)
      @followed = @followed.to_i + path.size
      path.map { |r| ids[r-1] }+[id]
    end

    attr_reader :followed, :widths, :rests
  end

  def test_trees_keep_the_distribution
    toy = Toy.new
    sampling = M::Sampling.new(temperature: 1.0, top_p: 1.0)
    [false, true].each do |wide|
      n = 10_000
      counts = Hash.new(0)
      n.times do |seed|
        text = toy.round(1, sampling, seed, wide)
        # Rounds end after any number of tokens: complete the text to three
        # tokens from the target itself.
        text << sampling.sample(toy.row([0, 1]+text), seed, text.size+1) while text.size < 3
        counts[text.first(3)] += 1
        # The drafts change how many tokens a round brings, not which.
        alone = []
        alone << sampling.sample(toy.row([0, 1]+alone), seed, alone.size+1) while alone.size < text.size
        assert_equal alone, text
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
    assert_equal [7, 15], toy.widths
    assert_operator toy.rests, :>, 100 # some of them reach deeper
  end

  def tree(confidences, pace: M::DFlash2::Pace.new, width: 16)
    drafter = Drafter.new(confidences)
    ids, parents, = M::DFlash2.tree(drafter, 0, 1, width, M::Sampling.new(temperature: 0), 1, pace)
    [ids, parents, drafter.rests]
  end

  def test_a_tree_takes_the_likeliest_token_that_follows_it
    # Chances: 0.30 for 100, then 0.19, 0.13, 0.08 and 0.053 for those after it;
    # 105 has 0.034, less than the anchor's other tokens with 0.047 each.
    ids, parents, = tree([0.4]+[0.8]*6, width: 8)
    assert_equal [[100, 101, 102, 103, 104, 1000, 1001], [nil, 0, 1, 2, 3, 4, 0, 0]], [ids, parents]
    # Every token follows a row before its own.
    ids, parents, = tree([0.3]*7, width: 8)
    assert_equal 7, ids.size
    parents.drop(1).each_with_index { |parent, i| assert_operator parent, :<=, i }
  end

  # With the same scores as the target's, a draft that did not know the draws
  # could be right half of the time at most.
  def test_a_tree_follows_the_draws
    logits = [0.5, 0.3, 0.2].map { |p| Math.log(p) }+[-30.0]*13
    lattice = ([*0...16]+logits*16).pack('e*')
    row = [*0...16].zip(logits).flatten.pack('L<e'*16)
    sampling = M::Sampling.new(temperature: 1.0, top_p: 1.0)
    hits = (0...10_000).count do |seed|
      M::Race.tree(lattice, 1, 1.0, seed, 5).first[1] == sampling.sample(row, seed, 5)
    end
    assert_operator hits, :>, 8_000
    # Greedy requests draw nothing.
    assert_equal 1, (0...100).map { |seed| M::Race.tree(lattice, 3, 0.0, seed, 5) }.uniq.size
  end

  def test_sixteen_rows_must_pay_for_their_time
    ids, parents, rests = tree([0.99]*15)
    assert_equal [(100...115).to_a, [nil, *0...15], 1], [ids, parents, rests]
    assert_equal 7, tree([0.99]*15, width: 8).first.size
    # At a pace that few tokens reach, they do not pay.
    fast = M::DFlash2::Pace.new
    fast.add(1e9, 1e8)
    assert_equal [7, 0], tree([0.99]*15, pace: fast).values_at(0, 2).then { |a, b| [a.size, b] }
  end
end
