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
      yield raw if block_given?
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

    # Rows left empty by the drawn proposals hold branches: other paths
    # through the lattice, the likeliest first. Sixteen rows cost more than
    # eight, which pays from about one more expected token.
    WIDE_GAIN = 1.0
    MIN_BRANCH = 1e-3

    # The drawn proposals followed by branches, up to seven tokens or with
    # wide fifteen, and each row's parent, row 0 being the anchor's: [ids,
    # parents]. raw: the lattice rows the proposals were drawn from. The
    # choice of branches does not touch the output's distribution: a branch
    # is only followed where the token already drawn from the target is its.
    def self.branch(raw,proposals,sampling,wide)
      ids = proposals.map(&:first)
      parents = [nil,*0...ids.size]
      return [ids,parents] if ids.size >= 7
      rows = raw.bytesize/1088
      candidates = rows.times.map { |i| raw.byteslice(i*1088,64).unpack('e16').map(&:to_i) }
      temp = sampling.temperature.zero? ? 1.0 : sampling.temperature
      # A node's next tokens, likeliest first, as [candidate index, chance].
      ranked = lambda do |depth,predecessor|
        logits = raw.byteslice(depth*1088+64*(1+predecessor),64).unpack('e16')
        peak = logits.max
        weights = logits.map { |v| Math.exp((v-peak)/temp) }
        total = weights.sum
        weights.each_with_index.sort_by { |w,_| -w }.map { |w,k| [k,w/total] }
      end
      # Open choices: [chance of the path, parent row, depth, siblings, rank].
      open = []
      choose = lambda do |chance,parent,depth,siblings,rank|
        next unless rank < siblings.size
        p = chance*siblings[rank].last
        open << [p,chance,parent,depth,siblings,rank] if p > MIN_BRANCH
      end
      choose.(1.0,0,0,ranked.(0,0),0)
      gain = 0.0
      room = wide ? 15 : 7
      while ids.size < room && (best = open.max_by(&:first))
        open.delete_at(open.index { |o| o.equal?(best) })
        p,chance,parent,depth,siblings,rank = best
        choose.(chance,parent,depth,siblings,rank+1)
        k, = siblings[rank]
        id = candidates[depth][k]
        if parent == depth && proposals[depth]&.first == id
          row = depth+1 # drawn already
        else
          gain += p if ids.size >= 7
          ids << id
          parents << parent
          row = ids.size
        end
        choose.(p,row,depth+1,ranked.(depth+1,k),0) if depth+1 < rows
      end
      return [ids,parents] if ids.size <= 7 || gain >= WIDE_GAIN
      [ids.first(7),parents.first(8)]
    end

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
