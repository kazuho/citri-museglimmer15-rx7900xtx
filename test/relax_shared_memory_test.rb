require 'minitest/autorun'
require_relative '../ext/citri/engine/museglimmer15/rx7900xtx/relax-shared-memory'

class RelaxSharedMemoryTest < Minitest::Test
  def op(code, *operands) = [(operands.size+1) << 16 | code, *operands]

  # %1 uint, %2 the workgroup scope, %3 barrier semantics, %4 the device
  # scope; the ids of pointers and values are arbitrary.
  def assemble(*body, model: 3, semantics: 0x108)
    [0x07230203, 0x10600, 0, 20, 0, *op(14, 0, model), *op(43, 1, 2, 2), *op(43, 1, 3, semantics), *op(43, 1, 4, 1), *body.flatten].pack('L<*')
  end

  def relax(code) = RelaxSharedMemory.instructions(RelaxSharedMemory.call(code).unpack('L<*'))

  def test_moves_visibility_from_shared_accesses_to_barriers
    code = assemble(op(62, 10, 11, 0x28, 2), op(224, 2, 2, 3), op(61, 1, 12, 10, 0x32, 4, 2), op(128, 1, 13, 12, 3))
    list = relax(code)
    assert_includes list, op(62, 10, 11, 0x20)
    assert_includes list, op(61, 1, 12, 10, 0x22, 4)
    # The barriers' semantics are a new constant; other uses of 0x108 stay.
    assert_includes list, op(43, 1, 20, 0x6108)
    assert_includes list, op(224, 2, 2, 20)
    assert_includes list, op(43, 1, 3, 0x108)
    assert_includes list, op(128, 1, 13, 12, 3)
    assert_equal 21, RelaxSharedMemory.call(code).unpack('L<*')[3]
  end

  def test_keeps_other_scopes
    access = op(62, 10, 11, 0x28, 4)
    assert_includes relax(assemble(access, op(224, 2, 2, 3))), access
  end

  def test_rejects_modules_it_does_not_understand
    barrier = op(224, 2, 2, 3)
    [assemble(barrier, model: 1), assemble(barrier, semantics: 0x148), assemble, assemble(op(225, 2, 3), barrier),
     assemble(op(224, 4, 2, 3))].each { |code| assert_raises(RuntimeError) { RelaxSharedMemory.call(code) } }
  end
end
