require 'minitest/autorun'
require 'tempfile'
require_relative '../lib/citri/engine/museglimmer15/rx7900xtx/gguf'

class GGUFTest < Minitest::Test
  def string(s) = [s.bytesize].pack('Q<') + s

  def parse(data)
    Tempfile.create('gguf') do |file|
      file.binmode
      file.write(data)
      file.flush
      Citri::Engine::MuseGlimmer15::RX7900XTX::GGUF.new(file.path)
    end
  end

  def header(keys, count)
    'GGUF' + [3, 0, keys].pack('L<Q<2') + string('tokenizer.ggml.tokens') + [9, 8, count].pack('L<2Q<')
  end

  def test_skip_strings
    # The second length straddles the 64 KiB boundary. The third string
    # extends past the next buffer, followed by another metadata key.
    data = header(2, 3) + string('a' * (65536 - 12)) + string('') + string('b' * 100000)
    data << string('next') << [4, 42].pack('L<2')
    model = parse(data)
    assert_equal({array_length: 3}, model.metadata['tokenizer.ggml.tokens'])
    assert_equal 42, model.metadata['next']
    assert_equal data.bytesize, model.directory_end
  end

  def test_empty_string_array
    data = header(1, 0)
    assert_equal data.bytesize, parse(data).directory_end
  end

  def test_truncated_string_array
    assert_raises(EOFError) { parse(header(1, 1) + 'short') }
    assert_raises(EOFError) { parse(header(1, 2) + string('abc') + 'short') }
    assert_raises(EOFError) { parse(header(1, 1) + string('abc').chop) }
  end
end
