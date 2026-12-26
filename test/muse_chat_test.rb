require 'minitest/autorun'
require 'minitest/mock'
require 'stringio'
require 'rack/mock_request'
require_relative '../lib/citri/engine/museglimmer15/rx7900xtx'

class MuseChatTest < Minitest::Test
  WEATHER = {'type'=>'function', 'function'=>{'name'=>'get_weather', 'description'=>'Weather now',
             'parameters'=>{'type'=>'object', 'properties'=>{'city'=>{'type'=>'string'}, 'days'=>{'type'=>'integer'}}, 'required'=>['city']}}}.freeze

  def unmarked(text) = text.b.delete(Citri::Engine::MuseGlimmer15::RX7900XTX::Chat::OPEN).delete(Citri::Engine::MuseGlimmer15::RX7900XTX::Chat::CLOSE).force_encoding('UTF-8')

  # test/fixtures/muse_chat_tools.txt is the GGUF chat template's rendering
  # (jinja2, add_generation_prompt, tojson as json.dumps) with @DATE@ for
  # the current date.
  def test_prompt_matches_the_template
    call = {'id'=>'c1', 'type'=>'function',
            'function'=>{'name'=>'get_weather', 'arguments'=>'{"city":"Paris","days":2,"opts":{"a":[1,true,null]}}'}}
    messages = [{'role'=>'system', 'content'=>'Be terse.'},
                {'role'=>'user', 'content'=>'Weather in <|Paris|>?'},
                {'role'=>'assistant', 'reasoning_content'=>'Call it.', 'content'=>'Checking.', 'tool_calls'=>[call]},
                {'role'=>'tool', 'tool_call_id'=>'c1', 'content'=>'rain'},
                {'role'=>'assistant', 'content'=>'Rain.'},
                {'role'=>'user', 'content'=>'Thanks'}]
    expected = File.read(File.expand_path('fixtures/muse_chat_tools.txt', __dir__)).sub('@DATE@', Time.now.strftime('%Y-%m-%d'))
    assert_equal expected, unmarked(Citri::Engine::MuseGlimmer15::RX7900XTX::MuseChat.new(messages, [WEATHER], 'auto', reasoning: 'low').prompt)
  end

  def test_reasoning_effort_in_instructions_becomes_strength
    prompt = unmarked(Citri::Engine::MuseGlimmer15::RX7900XTX::MuseChat.new([{'role'=>'system', 'content'=>'Reasoning effort: 3.'}, {'role'=>'user', 'content'=>'Hi'}],
                                           [], 'auto', reasoning: 'high').prompt)
    assert_includes prompt, "\n\nReasoning strength: 3.\n\n"
    refute_includes prompt, 'Reasoning strength: 256.'
    assert_raises(ArgumentError) { Citri::Engine::MuseGlimmer15::RX7900XTX::MuseChat.new([{'role'=>'user', 'content'=>'Hi'}], [], 'auto', reasoning: 'off') }
  end

  # An image part becomes the image's embeddings between <|image_start|> and
  # <|image_end|> (llama.cpp's mtmd); the server expands the <|patch|>.
  def test_image_parts_mark_their_images
    url = 'data:image/png;base64,' + ['PNG'].pack('m0')
    chat = Citri::Engine::MuseGlimmer15::RX7900XTX::MuseChat.new([{'role'=>'user', 'content'=>[{'type'=>'text', 'text'=>'See <|patch|>'},
                                                             {'type'=>'image_url', 'image_url'=>{'url'=>url}}]}], [], 'auto', reasoning: 'low')
    assert unmarked(chat.prompt).end_with?('<|start|>user<|message|>See < |patch|><|image_start|><|patch|><|image_end|><|eot|><|start|>assistant')
    assert_equal ['PNG'], chat.images
  end

  def test_parse_call
    chat = Citri::Engine::MuseGlimmer15::RX7900XTX::MuseChat.new([{'role'=>'user', 'content'=>'Hi'}], [WEATHER], 'auto', reasoning: 'low')
    call = chat.parse_call(%(<atem:function_calls>\n<atem:invoke name="get_weather">\n<atem:parameter name="city">New & York</atem:parameter>\n) +
                           %(<atem:parameter name="days">3</atem:parameter>\n</atem:invoke>\n</atem:function_calls>))
    assert_equal 'get_weather', call.dig(:function, :name)
    assert_equal({'city'=>'New & York', 'days'=>3}, JSON.parse(call.dig(:function, :arguments)))
    assert_nil chat.parse_call(%(<atem:function_calls>\n<atem:invoke name="other">\n</atem:invoke>\n</atem:function_calls>))
    assert_nil chat.parse_call('not a call')
  end

  def invoke(name = 'get_weather', city = 'Paris')
    %(<atem:invoke name="#{name}">\n<atem:parameter name="city">#{city}</atem:parameter>\n</atem:invoke>)
  end

  def block(*invokes) = "<atem:function_calls>\n#{invokes.join("\n")}\n</atem:function_calls>"

  # Calls that parse_call refuses, from unimo-chan's #2.
  def test_parse_calls_tolerates_other_formats
    chat = Citri::Engine::MuseGlimmer15::RX7900XTX::MuseChat.new([{'role'=>'user', 'content'=>'Hi'}], [WEATHER], 'auto', reasoning: 'low')
    cities = ->(text) { calls, around = chat.parse_calls(text); [calls&.map { |c| JSON.parse(c.dig(:function, :arguments))['city'] }, around] }
    {"Let me look.\n#{block(invoke)}\nDone." => [['Paris'], "Let me look.\n\nDone."],
     block(invoke, invoke('get_weather', 'Rome')) => [%w[Paris Rome], ''],
     block(invoke('functions.get_weather')) => [['Paris'], ''],
     block(invoke).gsub('</atem:', '</atem: ') => [['Paris'], ''],
     block(invoke).tr('"', "'") => [['Paris'], ''],
     # A value may show the format itself.
     block(invoke('get_weather', '<atem:invoke name="x">')) => [['<atem:invoke name="x">'], '']}.each do |text, expected|
      assert_nil chat.parse_call(text) unless expected.first == ['<atem:invoke name="x">']
      assert_equal expected, cities.(text), text
    end
    # Incomplete or unknown calls leave the whole message as text.
    whole = block(invoke, invoke('get_weather', 'Rome'))
    (1...whole.index('</atem:invoke>', whole.index('Rome'))).each do |n|
      cut = whole[0, n]
      calls, around = chat.parse_calls(cut)
      # Only a cut right after the first call leaves a complete message.
      assert_equal cut.match?(%r{</atem:invoke>\s*\z}) ? [1, ''] : [nil, nil], [calls&.size, around], cut
    end
    [block(invoke, invoke('other')), block(invoke, '<atem:invoke name="get_weather">junk</atem:invoke>'),
     block(invoke, '<atem:invoke>'), 'not a call'].each { |text| assert_nil chat.parse_calls(text), text }
  end

  def test_parse_calls_recovers_from_drift
    tools = [WEATHER, {'type'=>'function', 'function'=>{'name'=>'functions.get_time',
             'parameters'=>{'type'=>'object', 'properties'=>{'city'=>{'type'=>'string'}}, 'required'=>['city']}}}]
    chat = Citri::Engine::MuseGlimmer15::RX7900XTX::MuseChat.new([{'role'=>'user', 'content'=>'Hi'}], tools, 'auto', reasoning: 'low')
    names = ->(text, recipient = nil) { chat.parse_calls(text, recipient)&.first&.map { |c| [c.dig(:function, :name), JSON.parse(c.dig(:function, :arguments))] } }
    # Spaces inside tags, including around the colon.
    assert_equal [['get_weather', {'city'=>'Paris'}]], names.(block(invoke).gsub('atem:', 'atem :').gsub('<atem', '< atem').gsub('</atem', '</ atem'))
    # An invoke with no name takes the name of its recipient; without one, text.
    assert_equal [['get_weather', {'city'=>'Paris'}]], names.(block(invoke.sub(' name="get_weather"', '')), 'get_weather')
    assert_nil names.(block(invoke.sub(' name="get_weather"', '')))
    # The bare name of a namespaced tool.
    assert_equal [['functions.get_time', {'city'=>'Paris'}]], names.(block(invoke('get_time')))
    # Junk or a broken parameter leaves the whole message as text: skipping
    # it could drop an argument, cut a value short or lose the next call.
    city, days = '<atem:parameter name="city">Paris</atem:parameter>', '<atem:parameter name="days">3</atem:parameter>'
    ["junk\n#{city}", "#{city}\njunk\n#{days}", "<atem:parameter name=\"city\">a</atem:parameter> b</atem:parameter>\n#{days}",
     "#{city}\n<atem:parameter name=\"days\">3"].each do |args|
      assert_nil names.(block("<atem:invoke name=\"get_weather\">\n#{args}\n</atem:invoke>")), args
    end
    # A value may show a parameter's tag.
    shown = 'see <atem:parameter name="days">3'
    assert_equal [['get_weather', {'city'=>shown}]], names.("Hi\n#{block(invoke('get_weather', shown))}")
    # A call cut off by max_tokens stays text.
    assert_nil names.(block(invoke)[0...-30])
  end

  # The server maps a Muse turn's messages to reasoning, content and calls.
  START, BODY, ENDING = 900, 901, 902
  PIECES = {START=>'<|start|>', BODY=>'<|message|>', ENDING=>'<|eom|>'}.freeze

  def reply(tokens, pieces, tools: [], tolerant: false)
    server = Citri::Engine::MuseGlimmer15::RX7900XTX.allocate
    {context_size: 4096, model_id: 'muse', reasoning: 'low', default_seed: 1, sampling_options: {}, specials: [],
     message_start: START, message_body: BODY, message_end: ENDING, draft: nil, parallel: 1, tolerant_tool_calls: tolerant}.each { |k, v| server.instance_variable_set(:"@#{k}", v) }
    model = Struct.new(:metadata).new({'general.sampling.temp'=>1.0})
    server.instance_variable_set(:@model, model)
    cache = Object.new
    generate = lambda do |ids, limit, timings:, **, &emit|
      timings.start_prompt(ids.size, 0)
      timings.finish_prompt
      tokens.each(&emit)
    end
    cache.define_singleton_method(:generate, generate)
    cache.define_singleton_method(:known_tokens) { |_| [[], 0] }
    server.instance_variable_set(:@cache, cache)
    env = Rack::MockRequest.env_for('/v1/chat/completions', method: 'POST', 'CONTENT_TYPE' => 'application/json',
                                    input: JSON.generate(messages: [{role: 'user', content: 'Hi'}], tools: tools))
    _, _, body = Citri::Engine::MuseGlimmer15::RX7900XTX::Vocab.stub(:tokens, [11, 12]) do
      Citri::Engine::MuseGlimmer15::RX7900XTX::Vocab.stub(:piece, ->(_, i) { PIECES[i] || pieces.fetch(i) }) { server.call(env) }
    end
    JSON.parse(body.join).dig('choices', 0)
  end

  def test_messages_become_reasoning_content_and_calls
    pieces = [' to=self', 'think', 'assistant to=commentary', 'Checking.', 'assistant to=get_weather',
              %(<atem:function_calls>\n<atem:invoke name="get_weather">\n<atem:parameter name="city">Paris</atem:parameter>\n</atem:invoke>\n</atem:function_calls>)]
    choice = reply([0, BODY, 1, ENDING, START, 2, BODY, 3, ENDING, START, 4, BODY, 5], pieces, tools: [WEATHER])
    message = choice['message']
    assert_equal ['think', 'Checking.'], message.values_at('reasoning_content', 'content')
    assert_equal({'city'=>'Paris'}, JSON.parse(message.dig('tool_calls', 0, 'function', 'arguments')))
    assert_equal 'tool_calls', choice['finish_reason']
    choice = reply([0, BODY, 1, ENDING, START, 2, BODY, 3], [' to=self', 'think', 'assistant to=user', 'Done.'])
    assert_equal ['think', 'Done.', 'stop'], [*choice['message'].values_at('reasoning_content', 'content'), choice['finish_reason']]
  end

  # The prompt cache learns where the system message ends, but not for raw
  # completions, which have none.
  def test_the_end_of_the_system_message
    [[true, 3], [false, nil]].each do |chat, expected|
      server = Citri::Engine::MuseGlimmer15::RX7900XTX.allocate
      given = :none
      cache = Object.new
      cache.define_singleton_method(:generate) { |_ids, _limit, system_end:, **| given = system_end }
      server.instance_variable_set(:@cache, cache)
      server.instance_variable_set(:@turn_end, 903)
      conversation = Citri::Engine::MuseGlimmer15::RX7900XTX::MuseChat.new([{'role'=>'user', 'content'=>'Hi'}], [], 'auto', reasoning: 'low') if chat
      prepared = Citri::Engine::MuseGlimmer15::RX7900XTX::Prepared.new([1, 2, 903, 4, 903, 5], nil, conversation, {})
      server.complete(prepared, Citri::OpenAI::Request.new(stops: [], reuse: true), 0, Citri::OpenAI::Timings.new) {}
      assert_equal [expected], [given]
    end
  end

  # A tokenizer of bytes, with a token before the text.
  BYTES = ->(_, text, add, _) { add ? [500, *text.bytes] : text.bytes }

  # From any token on, the rest of a prompt tokenizes as in the whole.
  def test_tokens_from_an_offset
    chat = Citri::Engine::MuseGlimmer15::RX7900XTX::Chat
    vocab = Citri::Engine::MuseGlimmer15::RX7900XTX::Vocab
    specials = [[500, '<|begin|>', false], [300, '<|start|>', false], [301, '<|eot|>', false], [302, '<|image|>', true]]
    sizes = specials.to_h { |id, text, _| [id, text.bytesize] }
    open, close = chat::OPEN, chat::CLOSE
    marked = '<|start|>a'.b + open + '本<|eot|><|image|>x'.b + close + '<|eot|>'.b + open + close + open + 'y'.b + close + '<|start|>b'.b
    vocab.stub(:tokens, BYTES) do
      vocab.stub(:piece, ->(_, id) { id.chr }) do
        whole = chat.tokens(nil, specials, marked)
        offsets = chat::Offsets.new(nil, sizes, marked, whole)
        cuts = (0..whole.size).to_h { |n| [n, offsets.call(n)] }
        # Not before the first token, nor in 本.
        assert_equal [0, 4, 5], cuts.select { |_, byte| byte.nil? }.keys
        cuts.compact.each do |n, byte|
          next if byte.zero?
          assert_equal whole, whole.first(n) + chat.tokens(nil, specials, marked, start: byte), n
          # Counting on from there is the same.
          later = chat::Offsets.new(nil, sizes, marked, whole, known: n, size: byte)
          assert_equal cuts, (0..whole.size).to_h { |i| [i, later.call(i)] }
        end
        limited = chat::Offsets.new(nil, sizes, marked, whole, limit: 6)
        assert_equal [cuts[6], nil], [limited.call(6), limited.call(7)]
      end
    end
  end

  def test_tolerant_tool_calls_are_an_option
    body = "Two cities.\n#{block(invoke, invoke('get_weather', 'Rome'))}"
    pieces = ['assistant to=get_weather', body]
    choice = reply([0, BODY, 1], pieces, tools: [WEATHER])
    assert_equal [body, nil, 'stop'], [*choice['message'].values_at('content', 'tool_calls'), choice['finish_reason']]
    choice = reply([0, BODY, 1], pieces, tools: [WEATHER], tolerant: true)
    calls = choice['message']['tool_calls']
    assert_equal ['Two cities.', 'tool_calls'], [choice['message']['content'], choice['finish_reason']]
    assert_equal %w[Paris Rome], calls.map { |c| JSON.parse(c.dig('function', 'arguments'))['city'] }
    # A call with no name takes the recipient's.
    choice = reply([0, BODY, 1], ['assistant to=get_weather', block(invoke.sub(' name="get_weather"', ''))], tools: [WEATHER], tolerant: true)
    assert_equal 'get_weather', choice.dig('message', 'tool_calls', 0, 'function', 'name')
    cut = body[0, body.index('Rome')+2]
    choice = reply([0, BODY, 1], ['assistant to=get_weather', cut], tools: [WEATHER], tolerant: true)
    assert_equal [cut, nil], choice['message'].values_at('content', 'tool_calls')
  end
end
