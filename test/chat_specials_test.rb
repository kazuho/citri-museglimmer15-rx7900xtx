require 'minitest/autorun'
require 'minitest/mock'
require_relative '../lib/citri/engine/museglimmer15/rx7900xtx'

class ChatSpecialsTest < Minitest::Test
  Engine = Citri::Engine::MuseGlimmer15::RX7900XTX
  Chat = Engine::Chat
  Vocab = Engine::Vocab

  def test_index_filters_absent_and_unknown_delimiters
    specials = [[300, '<|start|>', false], [301, '<|eot|>', false]]
    index = Chat.index_specials(specials)
    assert_equal [specials.last], index.candidates('<|unknown|><|eot|><|eot|>'.b)
    assert_empty index.candidates('plain text'.b)
    assert_equal [specials.last], index.candidates('<|start><|start|<|<|eot|><|start| >'.b)
  end

  def test_index_preserves_marked_boundaries
    specials = [[300, '<|start|>', false], [301, '<|eot|>', false], [302, '<|image|>', true]]
    open = Chat::OPEN
    close = Chat::CLOSE
    marked = '<|start|><|eo'.b + open + 't|>本文<|image|><|start|><|eo'.b + close + 't|><|eot|><|eot|>'.b
    tokenizer = ->(_, text, _, add) { add ? [400, *text.bytes, 401] : text.bytes }

    Vocab.stub(:tokens, tokenizer) do
      baseline = Chat.tokens(nil, specials, marked)
      assert_equal [400, 300, *'<|eot|>本文'.bytes, 302, *'<|start|><|eot|>'.bytes, 301, 301, 401], baseline
      assert_equal baseline, Chat.tokens(nil, Chat.index_specials(specials), marked)
    end
  end

  def test_overlapping_and_duplicate_specials_keep_original_matching_order
    overlap = [[300, 'ab', false], [301, 'abc', true]]
    duplicate = [[302, '<|eot|>', false], [303, '<|eot|>', true]]
    tokenizer = ->(_, text, *, **) { text.bytes }
    Vocab.stub(:tokens, tokenizer) do
      assert_equal [300, 'c'.ord], Chat.tokens(nil, Chat.index_specials(overlap), 'abc')
      assert_equal [302, 303], Chat.tokens(nil, Chat.index_specials(duplicate), '<|eot|>'.b + Chat::OPEN + '<|eot|>'.b + Chat::CLOSE)
    end
  end
end
