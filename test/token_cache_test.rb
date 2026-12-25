require 'minitest/autorun'
require 'minitest/mock'
require 'timeout'
require_relative '../lib/citri/engine/museglimmer15/rx7900xtx'
require 'citri/launcher'

class TokenCacheTest < Minitest::Test
  Engine = Citri::Engine::MuseGlimmer15::RX7900XTX

  def test_launcher_exposes_the_opt_in
    assert_includes Citri::Launcher.help(Engine), '--enable-token-cache'
    assert_equal({token_cache: true}, Citri::Launcher.parse(['--enable-token-cache']).last)
  end

  def test_reuse_false_neither_reads_nor_populates_the_cache
    engine = Engine.allocate
    engine.instance_variable_set(:@model, Struct.new(:metadata).new({}))
    engine.instance_variable_set(:@sampling_options, {})
    engine.instance_variable_set(:@reasoning, 'low')
    engine.instance_variable_set(:@specials, [])
    engine.instance_variable_set(:@token_cache, Engine::TokenCache.new)

    ordinary_calls = 0
    tokenizer = lambda do |_, piece, _, _|
      ordinary_calls += 1 unless piece == 'a'
      piece.bytes
    end
    prepare = lambda do |reuse|
      messages = [{'role'=>'user', 'content'=>'A sufficiently long test input. ' * 4}]
      request = Citri::OpenAI::Request.new(chat: true, data: {'messages'=>messages}, sampling: {}, reuse: reuse)
      engine.prepare(request).ids
    end

    Engine::Vocab.stub(:tokens, tokenizer) do
      original = prepare.call(false)
      assert_equal original, prepare.call(true)
      assert_equal 2, ordinary_calls
      assert_equal original, prepare.call(true)
      assert_equal 2, ordinary_calls
      assert_equal original, prepare.call(false)
      assert_equal 3, ordinary_calls
    end
  end

  def test_eviction_and_returned_id_independence
    cache = Engine::TokenCache.new
    key = ->(n) { n.to_s * 524_288 }
    7.times { |i| cache.fetch(key.call(i)) { [i] }.clear }
    cache.fetch(key.call(0)) { flunk 'expected a cache hit' }.clear

    cache.fetch(key.call(7)) { [7] }
    assert_equal [0], cache.fetch(key.call(0)) { flunk 'expected the recent entry to survive' }
    assert_equal [:miss], cache.fetch(key.call(1)) { [:miss] }
  end

  def test_overlapping_misses_tokenize_outside_the_lock
    cache = Engine::TokenCache.new
    key = 'a' * 64
    started = Queue.new
    resume = Queue.new
    worker = Thread.new do
      cache.fetch(key) do
        started << true
        resume.pop
        [1]
      end
    end
    Timeout.timeout(5) do
      started.pop
      assert_equal [1], cache.fetch(key) { [1] }
    end
    resume << true
    assert_equal [1], worker.value
    assert_equal [1], cache.fetch(key) { flunk 'expected a cache hit' }
  ensure
    resume << true
    worker&.join
  end
end
