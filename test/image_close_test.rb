require 'minitest/autorun'
require 'citri/engine/museglimmer15/rx7900xtx/images'
require 'citri/engine/museglimmer15/rx7900xtx/muse_prompt_cache'

class ImageCloseTest < Minitest::Test
  M = Citri::Engine::MuseGlimmer15::RX7900XTX

  class FakeImages
    attr_reader :closed
    attr_accessor :idle
    def initialize; @open, @closed, @idle = true, 0, 1.0; end
    def gpu_open? = @open
    def close_gpu
      @closed += 1
      @open = false
      true
    end
  end

  def test_the_closer_gives_the_encoder_up_when_idle
    cache = M::MusePromptCache.allocate
    images = FakeImages.new
    cache.instance_variable_set(:@images, images)
    cache.instance_variable_set(:@gpu, Citri::GPULock.new)
    cache.instance_variable_set(:@released, false)
    old = M::MusePromptCache.const_get(:IMAGES_IDLE)
    M::MusePromptCache.send(:remove_const, :IMAGES_IDLE)
    M::MusePromptCache.const_set(:IMAGES_IDLE, 0.01)
    cache.send(:close_images_later)
    closer = cache.instance_variable_get(:@image_closer)
    closer.join
    assert_equal 1, images.closed
    refute closer.alive?
  ensure
    if M::MusePromptCache.const_defined?(:IMAGES_IDLE, false)
      M::MusePromptCache.send(:remove_const, :IMAGES_IDLE)
    end
    M::MusePromptCache.const_set(:IMAGES_IDLE, old) if old
  end

  # If the first image fails to encode, the encoder has not recorded a use
  # yet; it must still count as idle so the closer closes it instead of dying.
  def test_the_closer_gives_up_an_encoder_that_never_encoded
    cache = M::MusePromptCache.allocate
    images = M::Images.allocate
    images.instance_variable_set(:@gpu_handle, Object.new)
    closed = 0
    images.define_singleton_method(:close_gpu) do
      closed += 1
      instance_variable_set(:@gpu_handle, nil)
      true
    end
    cache.instance_variable_set(:@images, images)
    cache.instance_variable_set(:@gpu, Citri::GPULock.new)
    cache.instance_variable_set(:@released, false)
    old = M::MusePromptCache.const_get(:IMAGES_IDLE)
    M::MusePromptCache.send(:remove_const, :IMAGES_IDLE)
    M::MusePromptCache.const_set(:IMAGES_IDLE, 0.01)
    cache.send(:close_images_later)
    cache.instance_variable_get(:@image_closer).join
    assert_equal 1, closed
    refute images.gpu_open?
  ensure
    if M::MusePromptCache.const_defined?(:IMAGES_IDLE, false)
      M::MusePromptCache.send(:remove_const, :IMAGES_IDLE)
    end
    M::MusePromptCache.const_set(:IMAGES_IDLE, old) if old
  end

  # A closer that has waited its turn must look again: an image that started
  # encoding while it waited is no longer idle.
  def test_the_closer_leaves_an_encoder_that_is_used_again
    cache = M::MusePromptCache.allocate
    images = FakeImages.new
    images.idle = 2.0
    gpu = Citri::GPULock.new
    cache.instance_variable_set(:@images, images)
    cache.instance_variable_set(:@gpu, gpu)
    cache.instance_variable_set(:@released, false)
    old = M::MusePromptCache.const_get(:IMAGES_IDLE)
    M::MusePromptCache.send(:remove_const, :IMAGES_IDLE)
    M::MusePromptCache.const_set(:IMAGES_IDLE, 0.02)
    held, release = Queue.new, Queue.new
    holder = Thread.new { gpu.synchronize { held << true; release.pop } }
    held.pop
    cache.send(:close_images_later)
    closer = cache.instance_variable_get(:@image_closer)
    sleep 0.08
    images.idle = 0.0
    release << true
    holder.join
    sleep 0.08
    assert_equal 0, images.closed
    images.idle = 2.0
    closer.join
    assert_equal 1, images.closed
  ensure
    if M::MusePromptCache.const_defined?(:IMAGES_IDLE, false)
      M::MusePromptCache.send(:remove_const, :IMAGES_IDLE)
    end
    M::MusePromptCache.const_set(:IMAGES_IDLE, old) if old
  end
end
