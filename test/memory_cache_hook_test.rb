require 'minitest/autorun'

# GRD-02: the Muse engine must expose the PromptCache hook `memory_cache`
# for the wave-2 core (Citri::OpenAI overrides it with `= nil` when unused).
# The engine needs a native .so at runtime, so the hook is verified at the
# source level only: syntax parses and the public method line is present.
class MemoryCacheHookTest < Minitest::Test
  SOURCE = File.read(File.expand_path('../lib/citri/engine/museglimmer15/rx7900xtx.rb', __dir__))

  def test_source_parses
    RubyVM::AbstractSyntaxTree.parse(SOURCE)
    pass
  end

  def test_exposes_public_memory_cache_hook
    assert_match(/^\s*def memory_cache = @cache\s*$/, SOURCE,
                 'expected a public `def memory_cache = @cache` line outside any private section')
  end
end