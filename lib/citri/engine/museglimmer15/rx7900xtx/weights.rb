require_relative 'base'
require_relative 'gguf'
require_relative 'native'

class Citri::Engine::MuseGlimmer15::RX7900XTX
  module Weights
    # A Q4_K matrix that cannot be recoded to :strips.
    class RecodeError < ArgumentError
      def initialize(path, tensor, reason)
        super("#{tensor.name} of #{path} cannot be recoded: #{reason}. The faster Q4_K kernels need one scale per 256 weights; " \
              '--disable-recode runs a main model without them (drafters must be recodable)')
      end
    end

    def self.row_size(t)
      ggml_row_size(GGUF::TYPES.index(t.type), t.dims.first)
    end

    # Bytes of a row in :strips (Q4_K with one scale and minimum per
    # super-block, sixteen rows side by side; see citri_row_strips).
    def self.strip_row_size(t) = t.dims.first / 256 * 132

    # enum citri_layout (src/weights.h)
    LAYOUTS = %i[plain half compact strips dense].each_with_index.to_h.freeze

    def self.load(io, tensor, dest, expand, tile_words: nil)
      layout = tile_words || (expand ? :half : :plain)
      rows = tensor.dims.drop(1).reduce(1, :*)
      case load_rows(io.fileno, tensor.offset, LAYOUTS.fetch(layout), GGUF::TYPES.index(tensor.type), tensor.dims.first, rows, dest)
      when 0 then nil
      when -2 then raise RecodeError.new(io.path, tensor, 'its scales differ within 256 weights')
      when -3 then raise EOFError, "cannot read #{tensor.name} of #{io.path}"
      when -4 then raise NoMemoryError, "no memory to load #{tensor.name}"
      else raise "#{tensor.name} cannot be stored as #{layout}"
      end
    end

    def self.decoder(tensor)
      type = GGUF::TYPES.index(tensor.type)
      ->(input, output, count) { dequantize(type, input, output, count) }
    end

    class MappedRows
      def initialize(path,tensor)
        @cols,@rows = tensor.dims
        @type = GGUF::TYPES.index(tensor.type)
        @size = File.size(path)
        raise EOFError if tensor.offset + Weights.row_size(tensor)*@rows > @size
        @mapping = File.open(path,'rb') { |io| Weights.map_weights(io.fileno,@size) }
        @data = @mapping + tensor.offset
      end

      def gather(ids,copies=1,&output)
        gather_packed(ids.pack('L*'),copies,&output)
      end

      def gather_packed(ids,copies=1,prefetch:false)
        bytes = ids.bytesize*copies*@cols
        data = block_given? ? yield(bytes) : "\0" * bytes
        status = Weights.gather_rows(@data,@type,@cols,@rows,ids,ids.bytesize/4,copies,data,prefetch ? 1 : 0)
        raise RangeError, 'invalid embedding row or type' unless status.zero?
        data
      end

      def close
        Weights.unmap_weights(@mapping) if @mapping
        @mapping = nil
      end
    end
  end
end
