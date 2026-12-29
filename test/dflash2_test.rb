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
    def round(anchor, sampling, rng, wide)
      pace = M::DFlash2::Pace.new
      pace.add(0, 1e9) if wide # any extra token pays
      ids, parents = M::DFlash2.tree(self, 0, anchor, wide ? 16 : 8, sampling, pace)
      @widths = (@widths || []) | [ids.size]
      texts = [[0, anchor]]
      ids.each_with_index { |id, i| texts << texts[parents[i+1]]+[id] }
      rows = texts.map { |text| row(text) }
      _, id, sampling = M::DFlash2.accept([], rows.first(1), sampling, rng)
      path, id, = M::DFlash2.follow(ids, parents, rows, 0, id, sampling, rng)
      @followed = @followed.to_i + path.size
      path.map { |r| ids[r-1] }+[id]
    end

    attr_reader :followed, :widths
  end

  def test_trees_keep_the_distribution
    toy = Toy.new
    sampling = M::Sampling.new(temperature: 1.0, top_p: 1.0)
    [false, true].each do |wide|
      rng = Random.new(3)
      n = 10_000
      counts = Hash.new(0)
      n.times do
        text = toy.round(1, sampling, rng, wide)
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
    assert_equal [7, 15], toy.widths
  end

  def tree(confidences, pace: M::DFlash2::Pace.new, width: 16)
    drafter = Drafter.new(confidences)
    ids, parents, = M::DFlash2.tree(drafter, 0, 1, width, M::Sampling.new(temperature: 0), pace)
    [ids, parents, drafter.rests]
  end

  def test_a_tree_takes_the_likeliest_token_that_follows_it
    # Trusted chances: 0.26 for 100, then 0.12 for 101 and 0.055 for 102; 103
    # has 0.025, less than the anchor's other tokens with 0.050 each.
    ids, parents, = tree([0.4]+[0.8]*6, width: 8)
    assert_equal [[100, 101, 102, 1000, 1001, 1002, 1003], [nil, 0, 1, 2, 0, 0, 0, 0]], [ids, parents]
    # Every token follows a row before its own.
    ids, parents, = tree([0.3]*7, width: 8)
    assert_equal 7, ids.size
    parents.drop(1).each_with_index { |parent, i| assert_operator parent, :<=, i }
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

  def test_write_penalties_tracks_each_tree_branch_and_linear_chains
    require_relative '../lib/citri/engine/museglimmer15/rx7900xtx/muse_glimmer'
    graph = M::MuseGlimmer.allocate
    graph.instance_variable_set(:@penalty_input, 0)
    sampling = M::Sampling.new(temperature: 0.0, presence_penalty: 0.25, repetition_penalty: 1.1)
    row_words = M::Sampling::HISTORY + 2
    write = lambda do |history, ids, parents|
      captured = nil
      arena = Object.new
      arena.define_singleton_method(:[]=) { |_at, _size, data| captured = data }
      returned = graph.write_penalties(arena, sampling, history, ids, parents)
      rows = captured.bytesize.fdiv(row_words * 4).to_i.times.map do |i|
        slice = captured.byteslice(i * row_words * 4, row_words * 4)
        [slice.byteslice(0, M::Sampling::HISTORY * 4).unpack('L<*'), slice.byteslice(M::Sampling::HISTORY * 4, 8).unpack('e2')]
      end
      [rows, returned]
    end

    history = (100...164).to_a
    ids = [1, 2, 3, 4, 5, 2, 7, 1]
    parents = [nil, 0, 1, 2, 1, 0, 5, 4]
    paths = []
    ids.each_with_index { |id, i| paths << ((i.zero? ? [] : paths[parents[i]]) + [id]) }

    tree_rows, = write.call(history, ids, parents)
    linear_rows, linear_last = write.call(history, ids, nil)
    assert_equal (history + ids).last(M::Sampling::HISTORY), linear_last
    paths.each_with_index do |path, i|
      expected_rows, = write.call(history, path, nil)
      assert_equal expected_rows.last, tree_rows[i], "row #{i} must match its exact branch history"
    end
    refute_equal linear_rows, tree_rows

    # Without history, every row gets 0xffffffff sentinels and the configured penalties.
    empty_rows, ret = write.call(nil, ids.first(3), [nil, 0, 0])
    assert_nil ret
    assert_equal 3, empty_rows.size
    assert_equal [0xffffffff] * M::Sampling::HISTORY, empty_rows.first.first
    assert_in_delta 0.25, empty_rows.first.last[0], 1e-6
    assert_in_delta 1.1, empty_rows.first.last[1], 1e-6
  end

  def test_penalty_tree_requires_explicit_opt_in
    old = ENV['CITRI_PENALTY_TREE']
    begin
      [nil, '0', '1'].each do |flag|
        ENV['CITRI_PENALTY_TREE'] = flag
        [0.0, 0.7].each do |temperature|
          parents = penalty_rounds(temperature)
          refute_empty parents
          if flag == '1'
            assert parents.all? { |p| p.is_a?(Array) && p.first.nil? }
          else
            assert parents.all?(&:nil?)
          end
        end
      end
    ensure
      ENV['CITRI_PENALTY_TREE'] = old
    end
  end

  private

  def penalty_rounds(temperature)
    require_relative '../lib/citri/engine/museglimmer15/rx7900xtx/muse_speculative'
    seen_parents = []
    tokens = [10, 11]
    v = Object.new
    v.define_singleton_method(:position) { tokens.size }
    v.define_singleton_method(:verify) do |ids, parents: nil|
      @last = ids
      seen_parents << parents
      ids.map { ([100, 10.0] + [1, 0.0]*19).pack('L<e'*20) }
    end
    v.define_singleton_method(:commit) { |rows| tokens.concat(@last.values_at(*rows)) }
    d = Drafter.new([0.4] + [0.8]*14)
    d.define_singleton_method(:inject) { |*| }
    out = []
    old_eog = M::Vocab.method(:eog?)
    M::Vocab.define_singleton_method(:eog?) { |*, _| false }
    begin
      sampling = M::Sampling.new(temperature: temperature, presence_penalty: 0.2, repetition_penalty: 1.1)
      M::MuseDFlash.decode(v, d, nil, 12, 6, 10_000, 16, sampling, Random.new(1), Random.new(2), M::DFlash2::MIN_SURVIVAL) { |id| out << id }
    ensure
      M::Vocab.define_singleton_method(:eog?, old_eog)
    end
    assert_equal 6, out.size
    seen_parents
  end
end
