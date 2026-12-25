require_relative 'base'
require_relative 'compute'

class Citri::Engine::MuseGlimmer15::RX7900XTX
  module DFlash2
    # For greedy decoding, estimate the chance of reaching each proposal and
    # trade the expected committed prefix against the measured whole-round cost.
    class AdaptiveWindow
      # Relative round costs seeded from the 7900 XTX Q4 width replay, including
      # drafting. Width five interpolates its neighbors; all widths learn online.
      RELATIVE_COST = [1.0,1.20,1.25,1.31,1.52,1.72,1.75,1.69].freeze
      attr_reader :shortened, :lengthened

      def initialize
        @hits = Array.new(8,0.0)
        @seen = Array.new(8,0.0)
        @cost = Array.new(8)
        @rounds = @shortened = @lengthened = 0
      end

      def choose(confidences,cutoff)
        baseline = confidences.index { |p| p < cutoff } || confidences.size
        count = baseline
        if @rounds >= 12
          survival = expected = 1.0
          rates = [1.0 / cost(0)]
          confidences.each_with_index do |p,i|
            bin = bucket(p)
            survival *= (@hits[bin]+6*p)/(@seen[bin]+6)
            expected += survival
            rates << expected / cost(i+1)
          end
          count = rates.each_index.max_by { |i| rates[i] }
        end
        @shortened += 1 if count < baseline
        @lengthened += 1 if count > baseline
        @selected = confidences.first(count)
        count
      end

      def observe(accepted,seconds)
        n = @selected.size
        unit = seconds/RELATIVE_COST.fetch(n)
        @unit = @unit ? 0.9*@unit+0.1*unit : unit
        @cost[n] = 0.8*cost(n)+0.2*seconds
        @rounds += 1
        @hits.map! { |v| v*0.97 }
        @seen.map! { |v| v*0.97 }
        # After the first rejection, later rows have a different history.
        @selected.first(accepted+1).each_with_index do |p,i|
          bin = bucket(p)
          @seen[bin] += 1
          @hits[bin] += 1 if i < accepted
        end
      end

      private

      def bucket(p) = [(p*8).to_i,7].min
      def cost(n) = @cost[n] || @unit*RELATIVE_COST.fetch(n)
    end

    # Drawn proposals, for requests with penalties, whose rows count the tokens
    # before them in one chain; others verify a tree.
    #
    # A proposal counts only if verification accepts every one before it too:
    # the product of their confidences estimates that chance. Another row up
    # to eight costs little, so drafting stops only below MIN_SURVIVAL. Past
    # the rows scored first, a long round costs about a token, which pays
    # from LONG_SURVIVAL; its sixteen rows then cost the same however many
    # hold proposals, so it drafts them all.
    MIN_SURVIVAL = 0.1
    LONG_SURVIVAL = 0.5

    def self.propose(handle,pos,anchor,width,sampling,rng,min_survival,adaptive=nil)
      raw = handle.lattice(pos,anchor)
      predecessor = 0
      scored = 0 # the block's rows before raw's first
      survival = 1.0
      proposals = []
      confidences = [] if adaptive
      (width-1).times do |i|
        if (i-scored)*1088 == raw.bytesize
          # Score the rest of the block, or stop. As with the cutoff, the
          # choice precedes the next draw.
          break if survival < LONG_SURVIVAL
          raw, scored = handle.rest_lattice, i
        end
        row = (i-scored)*1088
        ids = raw.byteslice(row,64).unpack('e16').map(&:to_i)
        logits = raw.byteslice(row+64*(1+predecessor),64).unpack('e16')
        # Stop before drawing the next proposal, so all retained draws still
        # follow the q used by the rejection sampler. In greedy mode use the
        # untempered distribution for the confidence test.
        temp = sampling.temperature
        q = Sampling.distribution(ids,logits,temp)
        if adaptive || min_survival.positive?
          confidence = temp.zero? ? Sampling.distribution(ids,logits,1.0).values.max : q.values.max
          survival *= confidence
          break if !adaptive && scored.zero? && survival < min_survival
          confidences << confidence if adaptive
        end
        id = Sampling.draw(q,rng)
        predecessor = ids.index(id)
        proposals << [id,q]
        sampling = sampling.after_token(id)
      end
      adaptive ? proposals.first(adaptive.choose(confidences,min_survival)) : proposals
    end

    # What a round costs in ms, by context length, on the RX 7900 XTX: the
    # drafter's run, the scoring of the block's other eight rows, and the
    # verification of eight or sixteen rows, whose sliding layers read more
    # until their window is full. Computed, not timed, so that the same request
    # makes the same rounds.
    DRAFT_MS = 3.55
    REST_MS = 1.0
    WINDOW = 2048
    def self.verify_ms(position,wide)
      base,full,sliding = wide ? [20.77,53.8e-6,295e-6] : [19.23,25.4e-6,160e-6]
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

    # The drafter is surer than it is right. With odds = p/(1-p), the odds
    # that a candidate is the target's token are scale*odds**power of the
    # drafter's: [scale, power] at the block's first position and at later
    # ones. Fitted to 8,500 rounds of nine prompts at temperatures 0 and 1.
    TRUST = [[0.475,0.695],[0.343,0.642]].freeze

    def self.trusted(chance,depth)
      return 1.0 if chance >= 1.0
      scale,power = TRUST[depth.zero? ? 0 : 1]
      odds = scale*(chance/(1-chance))**power
      odds/(1+odds)
    end

    # The likeliest tree of tokens after the anchor: from the anchor alone,
    # again and again the token with the highest chance among those that
    # follow a token of the tree. A token's chance is the product along its
    # path. Seven tokens fill eight rows. Fifteen are taken if the tokens they
    # are expected to add bring more than the extra time does at the pace so
    # far; if the seven are one path, they may also reach into the block's
    # other rows. Returns [ids, parents, the round's ms]; row 0 is the
    # anchor, and parents[i] the row before row i.
    #
    # The target's own draws are followed through the tree, so the tree has no
    # effect on the output's distribution.
    def self.tree(handle,position,anchor,width,sampling,pace)
      raw = handle.lattice(position,anchor)
      temperature = sampling.temperature.zero? ? 1.0 : sampling.temperature
      room = width > 8 ? 15 : 7
      nodes = grow(raw,room,temperature,known = {})
      ids = 7
      ms = DRAFT_MS+verify_ms(position,false)
      if room > 7
        extra = verify_ms(position,true)-verify_ms(position,false)
        branches = nodes.drop(7).sum(&:first)-extra*pace.per_ms
        seven = nodes.first(7)
        deeper = seven.size == 7 && seven.each_with_index.all? { |n,i| n[2] == i } ? seven.last.first*REST_TOKENS-(extra+REST_MS)*pace.per_ms : 0.0
        if deeper > 0 && deeper > branches
          nodes = grow(raw+handle.rest_lattice,room,temperature,known)
          ids, ms = 15, ms+extra+REST_MS
        elsif branches > 0
          ids, ms = 15, ms+extra
        end
      end
      nodes = nodes.first(ids)
      [nodes.map { |n| n[1] },[nil,*nodes.map { |n| n[2] }],ms]
    end

    # The tree's first tokens, in the order taken: [chance, id, parent row].
    # known: siblings by depth and predecessor, kept between calls.
    def self.grow(raw,count,temperature,known)
      depths = raw.bytesize/1088
      # Open choices, the best sibling left of each row: [chance, siblings,
      # rank, parent row, depth, the parent's chance]. siblings: the candidate
      # indices, best first, their logits and the sum of their weights.
      open = []
      follow = lambda do |before,row,depth,predecessor|
        siblings = known[depth*16+predecessor] ||= begin
          logits = raw.byteslice(depth*1088+64*(1+predecessor),64).unpack('e16')
          peak = logits.max
          [(0...16).sort_by { |k| -logits[k] },logits,peak,logits.sum { |v| Math.exp((v-peak)/temperature) }]
        end
        open << [before*trusted(1/siblings[3],depth),siblings,0,row,depth,before]
      end
      follow.(1.0,0,0,0)
      nodes = []
      while nodes.size < count && (best = open.max_by(&:first))
        chance,siblings,rank,parent,depth,before = best
        order,logits,peak,total = siblings
        k = order[rank]
        nodes << [chance,raw.unpack1('e',offset: depth*1088+4*k).to_i,parent]
        if (other = order[rank+1])
          best[0] = before*trusted(Math.exp((logits[other]-peak)/temperature)/total,depth)
          best[2] = rank+1
        else
          open.delete_if { |o| o.equal?(best) }
        end
        follow.(chance,nodes.size,depth+1,k) if depth+1 < depths
      end
      nodes
    end
    private_class_method :grow

    # From row, whose next token id was drawn from the target, along the
    # branches: the rows accepted and the token after them.
    def self.follow(ids,parents,rows,row,id,sampling,rng)
      path = []
      while (row = (1..ids.size).find { |r| parents[r] == row && ids[r-1] == id })
        path << row
        sampling = sampling.after_token(id)
        id = sampling.sample(rows[row],rng)
      end
      [path,id,sampling]
    end

    # Return accepted draft tokens plus one correction (or bonus) drawn from
    # the target. On rejection only the positive residual p-q carries mass.
    # Advance the phase only along the accepted prefix. The next round consumes
    # the correction or bonus as its anchor, including when it closes thinking.
    def self.accept(proposals,rows,sampling,rng)
      proposals.each_with_index do |(id,q),i|
        p = sampling.target(rows[i])
        if rng.rand*q.fetch(id)<p.fetch(id,0.0)
          sampling = sampling.after_token(id)
          next
        end
        residual = {}
        p.each { |token,v| residual[token] = [0.0,v-q.fetch(token,0.0)].max }
        return [i,Sampling.draw(residual,rng),sampling]
      end
      [proposals.size,sampling.sample(rows.last,rng),sampling]
    end
  end
end
