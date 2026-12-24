require 'minitest/autorun'
require 'tempfile'
require_relative '../lib/citri/engine/museglimmer15/rx7900xtx'

class NativeTest < Minitest::Test
  def test_native_conversion_respects_ruby_string_ownership
    packed = [1.5, -2.0].pack('e*')
    original = 'abcd'
    output = original.dup
    Citri::Engine::MuseGlimmer15::RX7900XTX::Weights.ggml_fp32_to_fp16_row(packed, output, 2)
    assert_equal [0x3e00, 0xc000], output.unpack('S<*')
    assert_equal 'abcd', original
    assert_raises(FrozenError) { Citri::Engine::MuseGlimmer15::RX7900XTX::Weights.ggml_fp32_to_fp16_row(packed, original.freeze, 2) }
    assert_raises(RangeError) { Citri::Engine::MuseGlimmer15::RX7900XTX::Weights.ggml_fp32_to_fp16_row(packed, 'abc', 2) }
  end

  # Strips hold the words of the compact tiles, by row, and the products of
  # each super-block's scale and minimum.
  def test_row_strips_hold_the_compact_tiles_codes
    weights = Citri::Engine::MuseGlimmer15::RX7900XTX::Weights
    cols, rows, groups = 512, 32, 2
    random = Random.new(1)
    d, dmin, scale, minimum = 0x1400, 0x1000, 37, 21 # 2**-10 and 2**-11
    # Sub-blocks 4..7 keep their low four bits in bytes 8..11 and their high
    # two atop those of 0..3.
    packed = [*[scale | scale>>4<<6]*4, *[minimum | minimum>>4<<6]*4, *[scale&15 | (minimum&15)<<4]*4]
    source = Array.new(rows*groups) { [d, dmin, *packed].pack('S<2C12') + random.bytes(128) }.join
    tiles, strips = "\0"*(rows*groups*144), "\0"*(rows*groups*132)
    assert_equal 0, weights.compact_tiles(12, source, tiles, cols, rows)
    assert_equal 0, weights.row_strips(source, strips, cols, rows)
    tiles, strips = [tiles, strips].map { |data| data.unpack('L<*') }
    blocks = cols/32
    (0...rows).to_a.product((0...blocks).to_a, (0...4).to_a) do |row, block, word|
      i = row*blocks+block
      assert_equal tiles[i/32*144+32*word+i%32], strips[row/16*blocks*66+64*block+4*(row%16)+word]
    end
    factors = [scale*2.0**-10, -minimum*2.0**-11]
    half = [factors.pack('e*')].map { |f| out = "\0"*4; weights.ggml_fp32_to_fp16_row(f, out, 2); out.unpack1('L<') }.first
    2.times { |strip| assert_equal [half]*(16*groups), strips[(strip*66+64)*blocks, 16*groups] }
    assert_equal(-1, weights.row_strips(source, "\0"*(rows*groups*132), cols, 8))
    # Any one sub-block's scale or minimum that differs, by either its low or
    # its high bits, is refused.
    (4...16).each do |byte|
      [0x01, 0x10, 0x40].each do |bit|
        other = source.dup
        other.setbyte(144*(rows*groups-1)+byte, other.getbyte(144*(rows*groups-1)+byte) ^ bit)
        assert_equal(-2, weights.row_strips(other, "\0"*(rows*groups*132), cols, rows), "byte #{byte}, bit #{bit}")
      end
    end
  end

  def test_mapping_views_track_bounds_and_lifetime
    Tempfile.create('citri-weights') do |f|
      f.write('01234567')
      f.flush
      mapping = Citri::Engine::MuseGlimmer15::RX7900XTX::Weights.map_weights(f.fileno, f.size)
      view = (mapping + 2) + 3
      GC.compact
      assert_equal '567', view[0, 3]
      assert_raises(RangeError) { view[2, 2] }
      assert_raises(IOError) { view[0, 1] = 'x' }
      Citri::Engine::MuseGlimmer15::RX7900XTX::Weights.unmap_weights(mapping)
      assert_raises(IOError) { view[0, 1] }
    end
  end
end
