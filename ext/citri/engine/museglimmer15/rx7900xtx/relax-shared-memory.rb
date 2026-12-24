# relax-shared-memory.rb IN OUT: leave the visibility of shared memory to the
# workgroup's barriers.
#
# Shaders that use cooperative matrices compile to the Vulkan memory model, in
# which glslc makes every shared-memory access available or visible to the
# whole workgroup by itself; Mesa's compiler then waits after each store.
# GLSL has no way to turn that off. This removes those flags and gives the
# workgroup's control barriers MakeAvailable and MakeVisible instead, so it is
# only for shaders whose invocations pass data through shared memory across
# barrier() alone.
module RelaxSharedMemory
  EXTENDED_MEMORY_MODEL = 3 # OpMemoryModel's Vulkan
  WORKGROUP = 2
  # The word index of the memory operands: OpLoad, OpStore,
  # OpCooperativeMatrixLoadKHR and OpCooperativeMatrixStoreKHR.
  MEMORY_OPERANDS = {61 => 4, 62 => 3, 4457 => 6, 4458 => 5}.freeze
  OP_MEMORY_MODEL, OP_CONSTANT, OP_CONTROL_BARRIER, OP_MEMORY_BARRIER = 14, 43, 224, 225
  ALIGNED, MAKE_AVAILABLE, MAKE_VISIBLE = 2, 8, 16
  ACQUIRE_RELEASE_WORKGROUP = 0x108
  MAKE_BOTH = 0x6000

  def self.instructions(words)
    at = 5
    list = []
    while at < words.size
      length = words[at] >> 16
      raise 'invalid SPIR-V' if length.zero? || at+length > words.size
      list << words[at, length]
      at += length
    end
    list
  end

  def self.call(code)
    words = code.unpack('L<*')
    raise 'not a SPIR-V module' unless words.first == 0x07230203
    header, list = words.first(5), instructions(words)
    opcode = ->(ins) { ins[0] & 0xffff }
    raise 'expected the Vulkan memory model' unless list.any? { |i| opcode.(i) == OP_MEMORY_MODEL && i[2] == EXTENDED_MEMORY_MODEL }
    raise 'memoryBarrier() is not supported' if list.any? { |i| opcode.(i) == OP_MEMORY_BARRIER }
    constants = list.select { |i| opcode.(i) == OP_CONSTANT && i.size == 4 }.to_h { |i| [i[2], i] }
    value = ->(id) { constants[id]&.last }
    barriers = list.select { |i| opcode.(i) == OP_CONTROL_BARRIER }
    raise 'no barrier()' if barriers.empty?
    barriers.each do |i|
      raise 'expected workgroup barriers only' unless value.(i[1]) == WORKGROUP && value.(i[2]) == WORKGROUP
      raise format('unexpected barrier semantics %p', value.(i[3])) unless value.(i[3]) == ACQUIRE_RELEASE_WORKGROUP
    end
    # A constant of its own: the old one may also be a number in the code.
    semantics = barriers.first[3]
    relaxed = header[3]
    header[3] += 1
    barriers.each { |i| i[3] = relaxed }
    list = list.flat_map do |i|
      next [i, [i[0], i[1], relaxed, ACQUIRE_RELEASE_WORKGROUP | MAKE_BOTH]] if i.equal?(constants[semantics])
      [strip(i, MEMORY_OPERANDS[opcode.(i)], value)]
    end
    (header + list.flatten).pack('L<*')
  end

  # The instruction without MakePointerAvailable and MakePointerVisible to the
  # workgroup. Other scopes (coherent buffers) stay.
  def self.strip(instruction, at, value)
    return instruction unless at && instruction.size > at
    mask, rest = instruction[at], instruction.drop(at+1)
    kept = mask & ALIGNED != 0 ? [rest.shift] : []
    [MAKE_AVAILABLE, MAKE_VISIBLE].each do |flag|
      next if mask & flag == 0
      scope = rest.shift
      if value.(scope) == WORKGROUP then mask &= ~flag
      else kept << scope
      end
    end
    result = instruction.first(at) + [mask] + kept + rest
    result[0] = result.size << 16 | (instruction[0] & 0xffff)
    result
  end
end

if $PROGRAM_NAME == __FILE__
  code = File.binread(ARGV.fetch(0))
  begin
    code = RelaxSharedMemory.call(code)
  rescue RuntimeError => e
    # Another glslc's output may differ; the kernel as compiled is only slower.
    warn "#{ARGV[1]}: kept as compiled (#{e.message})"
  end
  File.binwrite(ARGV.fetch(1), code)
end
