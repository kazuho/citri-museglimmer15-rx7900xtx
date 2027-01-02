#include "bindings.h"
#include "weights.h"
#include "ggml-quants.h"

static enum ggml_type weight_type(VALUE value) {
    int type = NUM2INT(value);
    if (type < 0 || type >= GGML_TYPE_COUNT || !ggml_get_type_traits(type)->blck_size)
        rb_raise(rb_eArgError, "invalid GGML type");
    return type;
}

static size_t row_bytes(enum ggml_type type, int64_t cols) {
    if (cols <= 0 || cols % ggml_blck_size(type))
        rb_raise(rb_eArgError, "invalid number of columns for weight type");
    return ggml_row_size(type, cols);
}

static size_t product(size_t a, size_t b) {
    if (b && a > SIZE_MAX / b) rb_raise(rb_eRangeError, "tensor size overflow");
    return a * b;
}

static VALUE row_size(VALUE self, VALUE type, VALUE cols) {
    return SIZET2NUM(row_bytes(weight_type(type), NUM2INT(cols)));
}

static VALUE dequantize(VALUE self, VALUE format, VALUE src, VALUE dest, VALUE count) {
    enum ggml_type type = weight_type(format);
    int n = NUM2INT(count);
    const void *data = citri_buffer_input(src, row_bytes(type, n));
    float *out = citri_buffer_output(dest, (size_t)n * sizeof(float));
    ggml_to_float_t decode = ggml_get_type_traits(type)->to_float;
    if (type == GGML_TYPE_F32) memcpy(out, data, n * sizeof(float));
    else if (type == GGML_TYPE_Q8_K) dequantize_row_q8_K(data, out, n);
    else if (decode) decode(data, out, n);
    else rb_raise(rb_eArgError, "unsupported dequantization");
    return Qnil;
}

static VALUE fp16_row(VALUE self, VALUE src, VALUE dest, VALUE count) {
    unsigned n = NUM2UINT(count);
    ggml_fp32_to_fp16_row(citri_buffer_input(src, sizeof(float) * n),
                          citri_buffer_output(dest, sizeof(ggml_fp16_t) * n), n);
    return Qnil;
}

static VALUE load(VALUE self, VALUE fd, VALUE offset, VALUE layout, VALUE format, VALUE cols, VALUE rows, VALUE dest) {
    enum ggml_type type = weight_type(format);
    int l = NUM2INT(layout), c = NUM2INT(cols);
    int64_t r = NUM2LL(rows);
    if (l < 0 || l >= CITRI_LAYOUTS || r < 0) rb_raise(rb_eArgError, "invalid layout or dimensions");
    row_bytes(type, c);
    uint8_t *out = citri_buffer_output(dest, product(citri_loaded_row_size(l, type, c), r));
    return INT2NUM(citri_load_weights(NUM2INT(fd), NUM2SIZET(offset), l, type, c, r, out));
}

static VALUE compact(VALUE self, VALUE format, VALUE input, VALUE output, VALUE cols, VALUE rows) {
    enum ggml_type type = weight_type(format);
    int c = NUM2INT(cols), r = NUM2INT(rows);
    if (r < 0 || c <= 0 || c % 256 || r % 4)
        rb_raise(rb_eArgError, "invalid tile dimensions");
    size_t bytes = product(row_bytes(type, c), r);
    const void *src = citri_buffer_input(input, bytes);
    return INT2NUM(citri_compact_tiles(type, src, citri_buffer_output(output, bytes), c, r));
}

static VALUE strips(VALUE self, VALUE input, VALUE output, VALUE cols, VALUE rows) {
    int c = NUM2INT(cols), r = NUM2INT(rows);
    if (r < 0 || c <= 0 || c % 256 || r % 4) rb_raise(rb_eArgError, "invalid tile dimensions");
    size_t blocks = product((size_t)c / 256, r);
    const void *src = citri_buffer_input(input, product(blocks, 144));
    return INT2NUM(citri_row_strips(src, citri_buffer_output(output, product(blocks, 132)), c, r));
}

static VALUE iq_dense(VALUE self, VALUE format, VALUE input, VALUE output, VALUE cols, VALUE rows) {
    enum ggml_type type = weight_type(format);
    int c = NUM2INT(cols), r = NUM2INT(rows);
    if (r < 0 || c <= 0 || c % 256 || r % 32) rb_raise(rb_eArgError, "invalid strip dimensions");
    size_t bytes = product(row_bytes(type, c), r);
    const void *src = citri_buffer_input(input, bytes);
    return INT2NUM(citri_iq_dense(type, src, citri_buffer_output(output, bytes), c, r));
}

static VALUE map(VALUE self, VALUE fd, VALUE size) {
    size_t bytes = NUM2SIZET(size);
    void *p = citri_map_weights(NUM2INT(fd), bytes);
    if (!p) rb_sys_fail("mmap");
    return citri_buffer(p, bytes, Qnil, 1);
}

static VALUE unmap(VALUE self, VALUE mapping) {
    citri_buffer_close(mapping);
    return Qnil;
}

static VALUE gather(VALUE self, VALUE mapping, VALUE format, VALUE cols, VALUE rows,
                    VALUE ids, VALUE count, VALUE copies, VALUE dest, VALUE prefetch) {
    enum ggml_type type = weight_type(format);
    int c = NUM2INT(cols), n = NUM2INT(count), repeat = NUM2INT(copies);
    unsigned r = NUM2UINT(rows);
    if (n < 0 || repeat < 1) rb_raise(rb_eArgError, "invalid gather dimensions");
    const void *src = citri_buffer_input(mapping, product(row_bytes(type, c), r));
    size_t bytes = product(product((size_t)c * sizeof(float), repeat), n);
    return INT2NUM(citri_gather_rows(src, type, c, r, citri_buffer_input(ids, n * sizeof(uint32_t)), n,
                                 repeat, citri_buffer_output(dest, bytes), NUM2INT(prefetch)));
}

static VALUE ple_rows(VALUE self, VALUE ids, VALUE count, VALUE history, VALUE depth,
                      VALUE multipliers, VALUE offsets, VALUE sizes, VALUE per_gram,
                      VALUE eos, VALUE rows) {
    unsigned n = NUM2UINT(count), d = NUM2UINT(depth), per = NUM2UINT(per_gram);
    if (d == 0) rb_raise(rb_eArgError, "empty n-gram history");
    size_t bytes = product((size_t)d * per, sizeof(uint32_t));
    citri_ple_rows(citri_buffer_input(ids, n * sizeof(uint32_t)), n,
                citri_buffer_output(history, d * sizeof(uint32_t)), d,
                citri_buffer_input(multipliers, ((size_t)d + 1) * sizeof(uint64_t)),
                citri_buffer_input(offsets, bytes), citri_buffer_input(sizes, bytes), per, NUM2UINT(eos),
                citri_buffer_output(rows, product(bytes, n)));
    return Qnil;
}

void citri_init_weights(VALUE citri) {
    VALUE mod = rb_define_module_under(citri, "Weights");
    rb_define_singleton_method(mod, "ggml_row_size", row_size, 2);
    rb_define_singleton_method(mod, "dequantize", dequantize, 4);
    rb_define_singleton_method(mod, "ggml_fp32_to_fp16_row", fp16_row, 3);
    rb_define_singleton_method(mod, "load_rows", load, 7);
    rb_define_singleton_method(mod, "compact_tiles", compact, 5);
    rb_define_singleton_method(mod, "row_strips", strips, 4);
    rb_define_singleton_method(mod, "iq_dense", iq_dense, 5);
    rb_define_singleton_method(mod, "map_weights", map, 2);
    rb_define_singleton_method(mod, "unmap_weights", unmap, 1);
    rb_define_singleton_method(mod, "gather_rows", gather, 9);
    rb_define_singleton_method(mod, "ple_rows", ple_rows, 10);
}
