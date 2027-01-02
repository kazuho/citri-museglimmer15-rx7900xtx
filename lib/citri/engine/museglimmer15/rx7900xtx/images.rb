require_relative 'base'
require 'digest'
require 'etc'
require_relative 'native'
require_relative 'gguf'

class Citri::Engine::MuseGlimmer15::RX7900XTX
  # Images in prompts, encoded with the model's mmproj only when prefill
  # reaches them. Each image token has a negative ID derived from the image's
  # SHA-256, so the same image has the same IDs in every request (and across
  # restarts), different images do not share them, and prompt reuse compares
  # images by content. Where the model reads token embeddings, it gets the
  # image's rows instead, and the penalty history sees <|patch|>.
  #
  # Nothing here keeps embeddings between requests: the session's K/V does.
  # A request's image bytes are given to with while it generates, on its
  # thread, and are dropped with its embeddings when it ends; the table keeps
  # only each image's token positions (about 12 KB for 1,024 tokens), for the
  # rotary positions.
  class Images
    SPAN = 1 << 16 # the most tokens one image may have
    # Bits of the digest in an image's index: IDs stay within 64 bits.
    INDEX_BITS = 46
    # Images whose positions the table keeps; the oldest go first, and
    # come back with the same IDs when a request sends them again.
    POSITIONS_KEPT = 1024
    Image = Struct.new(:index, :positions, :n_pos, :count)
    # A request's images: the bytes and the embeddings by index.
    Request = Struct.new(:bytes, :embeddings)

    # The GPU memory the encoder takes beside its weights (the file): the
    # buffers for the largest image (1,024 tokens) and the Vulkan context,
    # 338 MiB as measured with the pinned llama.cpp, and some room. They
    # depend on the projector's architecture, not on its quantization.
    GPU_EXTRA = 400 * 2**20
    # Muse Glimmer 1.5's projector, whose GPU_EXTRA this is.
    SHAPE = {'projector_type' => 'muse-glimmer-1.5', 'image_size' => 896, 'patch_size' => 14,
             'spatial_merge_size' => 2, 'embedding_length' => 1536}.freeze

    # Raises unless mmproj is a Muse Glimmer 1.5 vision projector.
    def self.check(mmproj)
      meta = GGUF.new(mmproj).metadata
      return if SHAPE.all? { |key, value| meta["clip.vision.#{key}"] == value }
      raise ArgumentError, "#{File.basename(mmproj)} is not a Muse Glimmer 1.5 vision projector"
    end

    # Images encode on the GPU: the encoder opens there when an image is
    # first encoded, after gate.call(gpu_bytes) makes room or raises, and
    # close_gpu closes it. A CPU context, with the projector mapped from its
    # file, only tokenizes.
    attr_reader :gpu_bytes
    attr_accessor :gate

    def initialize(mmproj, vocab, width, threads: Etc.nprocessors)
      self.class.check(mmproj)
      @mmproj, @vocab, @threads, @width = mmproj, vocab, threads, width
      @gpu_bytes = File.size(mmproj) + GPU_EXTRA
      @cpu = Vision.native_open(mmproj, vocab, width, threads, nil)
      @by_index = {}
      @requests = {}.compare_by_identity # by thread
      @lock = Mutex.new
    end

    # The PCI address of the GPU to encode on.
    attr_writer :gpu_address

    # Whether the encoder is open on the GPU.
    def gpu_open? = !!@gpu_handle

    # The seconds since the encoder was last used.
    def idle = @used ? Process.clock_gettime(Process::CLOCK_MONOTONIC) - @used : Float::INFINITY

    # Closes the encoder on the GPU (true if it was open).
    def close_gpu
      return false unless @gpu_handle
      handle, @gpu_handle = @gpu_handle, nil
      Vision.close(handle)
      true
    end

    def close
      close_gpu
      Vision.close(@cpu) if @cpu
      @cpu = nil
    end

    # The image's index (see with) and the token IDs that stand for it.
    # Tokenizing decodes and resizes the image; it does not encode it.
    def ids(bytes)
      index = Digest::SHA256.digest(bytes).unpack1('Q>') >> (64-INDEX_BITS)
      image = @lock.synchronize do
        # Most recently used last, so that the oldest go first.
        known = @by_index.delete(index) || begin
          positions, n_pos = Vision.tokenize(@cpu, bytes)
          count = positions.bytesize / 12
          raise ArgumentError, 'image has too many tokens' if count >= SPAN
          Image.new(index, positions.unpack('L*').each_slice(3).to_a, n_pos, count)
        end
        @by_index[index] = known
        @by_index.delete(@by_index.first.first) while @by_index.size > POSITIONS_KEPT
        known
      end
      [index, Array.new(image.count) { |i| -(1 + index*SPAN + i) }]
    end

    # Runs the block with a request's images ({index => bytes}, from ids)
    # available to encode on this thread, and drops them afterwards.
    def with(pending)
      @lock.synchronize { @requests[Thread.current] = Request.new(pending, {}) }
      yield
    ensure
      @lock.synchronize { @requests.delete(Thread.current) }
    end

    # Before prefilling ids from position from: encodes the images whose
    # tokens are there and that are not encoded yet. Returns how many.
    def encode(ids, from = 0)
      request = self.request
      indices = ids.drop(from).select(&:negative?).map { |id| (-id - 1) / SPAN }.uniq
      todo = indices.map { |index| @by_index.fetch(index) { raise KeyError, 'the image is no longer known' } }
                    .reject { |image| request&.embeddings&.key?(image.index) }
      todo.each do |image|
        bytes = request&.bytes&.[](image.index) or raise KeyError, 'the request did not send this image'
        embeddings, = Vision.encode(encoder, bytes)
        @used = Process.clock_gettime(Process::CLOCK_MONOTONIC)
        raise 'the encoder gave a different token count' unless embeddings.bytesize == image.count*@width*4
        request.embeddings[image.index] = embeddings
      end
      todo.size
    end

    def fetch(id)
      n = -id - 1
      image = @by_index.fetch(n / SPAN) { raise KeyError, 'the image is no longer known' }
      [image, n % SPAN]
    end

    # The embedding row of one image token (encode first).
    def row(id)
      image, i = fetch(id)
      embeddings = request&.embeddings&.[](image.index) or raise 'the image is not encoded'
      embeddings.byteslice(i*@width*4, @width*4)
    end

    private

    def request = @lock.synchronize { @requests[Thread.current] }

    def encoder
      return @gpu_handle if @gpu_handle
      raise 'the GPU to encode images on is not known yet' unless @gpu_address
      @gate&.call(@gpu_bytes)
      @gpu_handle = Vision.native_open(@mmproj, @vocab, @width, @threads, @gpu_address)
    end
  end

  # Rotary positions of the tokens in a sequence. Text advances one position
  # per token with t == h == w. An image starts at the next position, gives
  # its tokens (t, h, w) offsets from there, and advances by its n_pos.
  class RotaryPositions
    WORDS = 5 # per slot: t, h, w, then the next position and the image base after it

    attr_reader :ids

    def initialize(images = nil)
      @images = images
      @table = +''.b
      @ids = []
    end

    def size = @ids.size

    # In place: a verification round drops a few rows from a table that grows
    # with the context, which a copy of the rest would make O(context).
    def truncate(n)
      @table.bytesplice(n*WORDS*4..., '') if @table.bytesize > n*WORDS*4
      @ids.slice!(n..)
    end

    # Follow a token history, keeping the common prefix.
    def sync(tokens)
      n = 0
      n += 1 while n < size && n < tokens.size && @ids[n] == tokens[n]
      truncate(n)
      append(tokens.drop(n))
    end

    # Add tokens and return their words for the graph: per token its own
    # (t, h, w), then that of the first member of the four-key pool it ends.
    def append(ids)
      slot = size
      upcoming, base = slot.zero? ? [0,0] : @table.byteslice((slot-1)*WORDS*4+12,8).unpack('L2')
      return append_text(ids, slot, upcoming, base) unless ids.any?(&:negative?)
      ids.each do |id|
        if id.negative?
          raise ArgumentError, 'image tokens need an image encoder' unless @images
          image, i = @images.fetch(id)
          base = upcoming if i.zero?
          t, h, w = image.positions.fetch(i)
          triple = [base+t, base+h, base+w]
          upcoming = base+image.n_pos if i == image.count-1
        else
          triple = [upcoming]*3
          upcoming += 1
        end
        @table << (triple + [upcoming, base]).pack('L5')
      end
      @ids.concat(ids)
      words(slot, ids.size)
    end

    # Text only: each token's (t, h, w) is the next position, so the rows are
    # built from one range without the general path's per-token pack,
    # byteslice and unpack (about 90 ms for a 65,024-token prefill, now 60).
    def append_text(ids, slot, upcoming, base)
      return ''.b if ids.empty?
      n = ids.size
      t = (upcoming...upcoming+n).to_a
      @table << t.zip(t, t, t.map(&:succ), Array.new(n, base)).flatten!.pack('L*')
      @ids.concat(ids)
      # Per token: (u, u, u), then the first member of the pool it ends: three
      # tokens earlier, from the table when that falls before this chunk.
      first = t.each_with_index.map do |u, j|
        s = slot + j
        next [u, u, u] unless s % 4 == 3
        j >= 3 ? [u-3, u-3, u-3] : triple(s-3)
      end
      t.zip(first).flat_map { |u, f| [u, u, u, *f] }.pack('L*')
    end

    def words(slot, count)
      (slot...slot+count).map do |s|
        own = triple(s)
        own + (s % 4 == 3 ? triple(s-3) : own)
      end.flatten.pack('L*')
    end

    private

    def triple(slot) = @table.byteslice(slot*WORDS*4, 12).unpack('L3')
  end
end
