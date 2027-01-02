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

  # Loading splits a tensor into pieces: each layout must come out as if it
  # had been converted at once.
  def test_weights_load_in_pieces
    weights = Citri::Engine::MuseGlimmer15::RX7900XTX::Weights
    types = Citri::Engine::MuseGlimmer15::RX7900XTX::GGUF::TYPES
    tensor = Struct.new(:name, :type, :dims, :offset)
    random = Random.new(1)
    cols, rows = 2048, 1056
    block = random.bytes(16*144).tap { |b| 16.times { |k| b[k*144+4, 12] = [*[0x55]*4, *[0xaa]*4, *[0xa5]*4].pack('C*') } }
    [['Q4_K', :strips], ['Q4_K', :compact], ['Q8_0', :compact], ['IQ3_S', :dense], ['BF16', nil], ['BF16', :half], ['F32', :half]].each do |type, layout|
      index = types.index(type)
      size = weights.ggml_row_size(index, cols)*rows
      # BF16: every value but NaNs. F32: all magnitudes around FP16's range.
      source = case type
               when 'BF16' then (0...cols*rows).map { |i| (i & 0x7fff) > 0x7f80 ? 0 : i & 0xffff }.pack('S<*')
               when 'F32' then Array.new(cols*rows) { (random.rand-0.5)*2**random.rand(-28..18) }.pack('e*')
               else layout == :strips ? block*(size/block.bytesize) : random.bytes(size)
               end
      want = "\0"*size
      case layout
      when :strips then want = "\0"*(cols/256*132*rows); weights.row_strips(source, want, cols, rows)
      when :compact then weights.compact_tiles(index, source, want, cols, rows)
      when :dense then weights.iq_dense(index, source, want, cols, rows)
      when :half
        floats = "\0"*(cols*rows*4)
        weights.dequantize(index, source, floats, cols*rows)
        weights.ggml_fp32_to_fp16_row(floats, want = "\0"*(cols*rows*2), cols*rows)
      else want = source
      end
      Tempfile.create('weights', binmode: true) do |f|
        f.write('odd', source)
        f.flush
        got = "\0"*want.bytesize
        t = tensor.new('t', type, [cols, rows], 3)
        weights.load(f, t, got, layout == :half, tile_words: layout == :half ? nil : layout)
        assert want.b == got.b, "#{type} as #{layout.inspect}"
        assert_raises(EOFError) { weights.load(f, tensor.new('t', type, [cols, rows], 4), got, layout == :half, tile_words: layout == :half ? nil : layout) }
        assert_raises(RangeError) { weights.load(f, t, got.byteslice(1..), layout == :half, tile_words: layout == :half ? nil : layout) }
        if layout == :strips
          f.seek(3+size-144+4)
          f.write("\x42")
          f.flush
          assert_raises(weights::RecodeError) { weights.load(f, t, got, false, tile_words: layout) }
        end
      end
    end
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

  # The importance-matrix formats keep the GGUF's bits in :dense.
  def test_dense_strips_hold_the_weights
    weights = Citri::Engine::MuseGlimmer15::RX7900XTX::Weights
    types = Citri::Engine::MuseGlimmer15::RX7900XTX::GGUF::TYPES
    random = Random.new(31)
    cols, rows, groups = 512, 64, 2
    # Bytes of a block; code words of a row's 256 columns, scale words after them.
    { 'IQ2_XXS' => [66, 16, 0], 'IQ2_XS' => [74, 16, 2], 'IQ2_S' => [82, 18, 2], 'IQ3_XXS' => [98, 24, 0], 'IQ3_S' => [110, 26, 1],
      'IQ4_XS' => [136, 32, 2] }.each do |name, (size, codes, scales)|
      type = types.index(name)
      source = random.bytes(rows*groups*size)
      group_words = size*8
      dense = "\0"*(rows/32*groups*group_words*4)
      assert_equal 0, weights.iq_dense(type, source, dense, cols, rows)
      words = dense.unpack('L<*')
      rows.times do |r|
        groups.times do |g|
          block = source.byteslice((r*groups+g)*size, size)
          base, lane = (r/32*groups+g)*group_words, r%32
          c = Array.new(codes) { |i| i < codes/4*4 ? words[base+i/4*128+4*lane+i%4] : words[base+codes/4*128+2*lane+i%4] }
          after = base+codes*32
          bits = ->(from, n) { (0...n).sum { |k| c[(from+k)/32][(from+k)%32] << k } }
          s = Array.new(scales) { |i| words[after+scales*lane+i] }
          half = words[after+scales*32+lane/2].to_i >> 16*(lane%2) & 0xffff
          byte = block.bytes
          case name
          when 'IQ3_S'
            assert_equal((0...64).map { |i| byte[2+i] | byte[66+i/8][i%8] << 8 }, (0...64).map { |i| bits.(9*i, 9) })
            assert_equal block[74, 36], (c[18, 8]+s).pack('L<*')
          when 'IQ2_S'
            assert_equal((0...32).map { |i| byte[2+i] | (byte[66+i/4] >> 2*(i%4) & 3) << 8 }, (0...32).map { |i| bits.(10*i, 10) })
            assert_equal block[34, 32]+block[74, 8], (c[10, 8]+s).pack('L<*')
          when 'IQ2_XS' then assert_equal block[2, 72], (c+s).pack('L<*')
          when 'IQ3_XXS' then assert_equal block[2, 96], c.pack('L<*')
          when 'IQ2_XXS' then assert_equal block[2, 64], (0...8).flat_map { |k| [c[k], c[8+k]] }.pack('L<*')
          when 'IQ4_XS'
            assert_equal block[0, 8], s.pack('L<*')
            assert_equal block[8, 128], (0...8).flat_map { |b| (0...4).map { |j| c[8*j+b] } }.pack('L<*')
          end
          assert_equal block[0, 2].unpack1('S<'), half, name if name != 'IQ4_XS'
        end
      end
      [8, types.index('Q4_K')].each { |other| assert_equal(-1, weights.iq_dense(other, "\0"*(272*32), "\0"*(272*32), 256, 32)) }
    end
    assert_raises(ArgumentError) { weights.iq_dense(21, "\0"*(110*16), "\0"*(110*16), 256, 16) }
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
