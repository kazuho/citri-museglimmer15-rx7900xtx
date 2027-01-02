require_relative 'base'
require_relative 'compute'

class Citri::Engine::MuseGlimmer15::RX7900XTX
  module DFlash2
    # What a round costs in ms, by context length, on the RX 7900 XTX: the
    # drafter's run, the scoring of the block's other eight rows, and the
    # verification of eight or sixteen rows, whose sliding layers read more
    # until their window is full. Computed, not timed, so that the same request
    # makes the same rounds.
    DRAFT_MS = 3.55
    REST_MS = 1.0
    WINDOW = 2048
    def self.verify_ms(position,wide)
      base,full,sliding = wide ? [19.97,53.8e-6,295e-6] : [19.77,25.4e-6,160e-6]
      base+full*position+sliding*[position,WINDOW].min
    end

    # The tokens a millisecond has brought so far in a reply, as if it had
    # begun with three tokens in 20 ms.
    class Pace
      def initialize = (@tokens, @ms = 3.0, 20.0)
      def per_ms = @tokens/@ms
      def add(tokens,ms) = (@tokens += tokens; @ms += ms)
    end

    # Tokens accepted past the seventh when seven in a row are (measured).
    REST_TOKENS = 4.1

    # The likeliest tree of tokens after the anchor: from the anchor alone,
    # again and again the token with the highest chance among those that
    # follow a token of the tree. A token's chance is the product along its
    # path, given the draws that the seed fixes (see src/race.c). Seven tokens
    # fill eight rows. Fifteen are taken if the tokens they are expected to add
    # bring more than the extra time does at the pace so far. They may also
    # reach into the block's other rows, if the seventh token's chance is high:
    # the seven are then nearly always one path, to the last of the first rows.
    # Returns [ids, parents, the round's ms]; row 0 is the anchor, and
    # parents[i] the row before row i.
    #
    # The target's own draws are followed through the tree, so the tree has no
    # effect on the output's distribution.
    def self.tree(handle,position,anchor,width,sampling,seed,pace)
      raw = handle.lattice(position,anchor)
      temperature = sampling.temperature
      room = width > 8 ? 15 : 7
      nodes = Race.tree(raw,room,temperature,seed,position+1)
      ids = 7
      ms = DRAFT_MS+verify_ms(position,false)
      if room > 7
        extra = verify_ms(position,true)-verify_ms(position,false)
        branches = nodes.drop(7).sum(&:first)-extra*pace.per_ms
        deeper = nodes[6].first*REST_TOKENS-(extra+REST_MS)*pace.per_ms
        if deeper > 0 && deeper > branches
          nodes = Race.tree(raw+handle.rest_lattice,room,temperature,seed,position+1)
          ids, ms = 15, ms+extra+REST_MS
        elsif branches > 0
          ids, ms = 15, ms+extra
        end
      end
      nodes = nodes.first(ids)
      [nodes.map { |n| n[1] },[nil,*nodes.map { |n| n[2] }],ms]
    end

    # Drafts for one reply. Another drafter can wrap this one (the engine's
    # drafter method) to replace its drafts: it needs these two methods, and
    # calls this one's in the rounds that it leaves to it.
    class Drafter
      def initialize(handle, seed) = (@handle, @seed, @pace = handle, seed, Pace.new)

      # What may follow tokens (the conversation so far, not to be changed) and
      # the anchor after them: up to width-1 tokens (the rest is not used), and
      # for each row its parent row, as DFlash2.tree returns them.
      def draft(tokens, anchor, width, sampling)
        ids, parents, @ms = DFlash2.tree(@handle, tokens.size, anchor, width, sampling, @seed, @pace)
        [ids, parents]
      end

      # How many tokens of the last draft the target took.
      def accepted(count) = @pace.add(count+1, @ms)
    end

    # The token after the anchor, drawn from the target, and those after it
    # along the branches: the rows accepted and the token after them. position:
    # the anchor's. The block gives the logits of all tokens in a row, if the
    # sampling needs them.
    def self.follow(ids,parents,rows,sampling,seed,position)
      path = []
      row = 0
      id = sampling.sample(rows[row],seed,position += 1) { yield row }
      while (row = (1..ids.size).find { |r| parents[r] == row && ids[r-1] == id })
        path << row
        sampling = sampling.after_token(id)
        id = sampling.sample(rows[row],seed,position += 1) { yield row }
      end
      [path,id,sampling]
    end
  end
end
