require_relative 'base'

class Citri::Engine::MuseGlimmer15::RX7900XTX
  # Reuse only complete ordinary pieces, since BPE can merge across a prefix.
  class TokenCache
    BUDGET = 4 * 1024 * 1024
    PIECE_SIZE = 64..524_288

    def initialize
      @entries = {}
      @bytes = 0
      @lock = Mutex.new
    end

    def fetch(text)
      return yield unless PIECE_SIZE.cover?(text.bytesize)

      entry = @lock.synchronize { touch(text) }
      return entry.last.dup if entry

      ids = yield
      cost = text.bytesize + 8 * ids.size + 128
      return ids if cost > BUDGET

      @lock.synchronize do
        # Another caller may have cached this piece while we tokenized it.
        unless touch(text)
          while @bytes + cost > BUDGET
            _, (_, old_cost, _) = @entries.shift
            @bytes -= old_cost
          end
          # Copy the bytes so a slice cannot retain the entire input.
          key = String.new(capacity: text.bytesize, encoding: text.encoding)
          key.concat(text).freeze
          @entries[key] = [key, cost, ids.dup.freeze]
          @bytes += cost
        end
      end
      ids
    end

    private

    def touch(text)
      entry = @entries.delete(text)
      @entries[entry.first] = entry if entry
    end
  end
end
