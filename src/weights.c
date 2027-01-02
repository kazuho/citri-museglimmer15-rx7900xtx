#include <errno.h>
#include <stdint.h>
#include <stdlib.h>
#include <omp.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#include "weights.h"
#include "ggml-cpu.h"

static int half_row(int type, const uint8_t *src, ggml_fp16_t *dst, int cols) {
    ggml_to_float_t decode = type == GGML_TYPE_BF16 ? (ggml_to_float_t)ggml_cpu_bf16_to_fp32 : ggml_get_type_traits(type)->to_float;
    if (!decode && type != GGML_TYPE_F32) return -1;
    float block[1024];
    for (int at = 0; at < cols; at += 1024) {
        int n = cols - at < 1024 ? cols - at : 1024;
        const uint8_t *in = src + ggml_row_size(type, at);
        if (decode) decode(in, block, n);
        else memcpy(block, in, n * sizeof(float));
        ggml_cpu_fp32_to_fp16(block, dst + at, n);
    }
    return 0;
}

static int read_fully(int fd, uint8_t *to, size_t bytes, size_t offset) {
    while (bytes) {
        ssize_t n = pread(fd, to, bytes, offset);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return CITRI_LOAD_SHORT;
        to += n, offset += n, bytes -= n;
    }
    return 0;
}

size_t citri_loaded_row_size(enum citri_layout layout, int type, int cols) {
    if (layout == CITRI_HALF) return cols * sizeof(ggml_fp16_t);
    if (layout == CITRI_STRIPS) return (size_t)cols / 256 * 132;
    return ggml_row_size(type, cols);
}

// Each thread reads and converts pieces that fit in its core's cache.
int citri_load_weights(int fd, size_t offset, enum citri_layout layout, int type, int cols, int64_t rows, uint8_t *dst) {
    static const int alignment[] = {[CITRI_PLAIN] = 1, [CITRI_HALF] = 1, [CITRI_COMPACT] = 4, [CITRI_STRIPS] = 16, [CITRI_DENSE] = 32};
    size_t stride = ggml_row_size(type, cols), out = citri_loaded_row_size(layout, type, cols);
    int align = alignment[layout], status = 0;
    int64_t piece = 256 * 1024 / stride / align * align;
    if (piece < align) piece = align;
    int threads = omp_get_max_threads();
    if (threads > 8) threads = 8;
    #pragma omp parallel num_threads(threads) if(rows > piece) reduction(min:status)
    {
        uint8_t *buffer = layout == CITRI_PLAIN ? NULL : malloc(piece * stride);
        #pragma omp for schedule(dynamic, 1)
        for (int64_t start = 0; start < rows; start += piece) {
            int count = rows - start < piece ? rows - start : piece;
            uint8_t *to = dst + start * out, *data = layout == CITRI_PLAIN ? to : buffer;
            int rc = data ? read_fully(fd, data, count * stride, offset + start * stride) : CITRI_LOAD_MEMORY;
            if (!rc) switch (layout) {
            case CITRI_HALF:
                for (int r = 0; r < count && !rc; r++) rc = half_row(type, data + r * stride, (ggml_fp16_t *)(to + r * out), cols);
                break;
            case CITRI_COMPACT: rc = citri_compact_tiles(type, data, (uint32_t *)to, cols, count); break;
            case CITRI_STRIPS: rc = citri_row_strips(data, (uint32_t *)to, cols, count); break;
            case CITRI_DENSE: rc = citri_iq_dense(type, data, (uint32_t *)to, cols, count); break;
            default: break;
            }
            if (rc < status) status = rc;
        }
        free(buffer);
    }
    return status;
}

// File-backed embedding rows share the OS page cache with the model loader.
void *citri_map_weights(int fd, size_t bytes) {
    void *base = mmap(NULL, bytes, PROT_READ, MAP_PRIVATE, fd, 0);
    return base == MAP_FAILED ? NULL : base;
}
void citri_unmap_weights(void *base, size_t bytes) { munmap(base, bytes); }

int citri_gather_rows(const uint8_t *table, int type, int cols, uint32_t rows,
                   const uint32_t *ids, int count, int copies, float *out, int prefetch) {
    ggml_to_float_t decode = ggml_get_type_traits(type)->to_float;
    if (!decode && type != GGML_TYPE_F32) return -1;
    size_t stride = ggml_row_size(type, cols);
    for (int i = 0; i < count; ++i) if (ids[i] >= rows) return -1;
    if (prefetch && count > 1) {
        // Let independent file reads overlap before consuming a speculative block.
        size_t page_size = (size_t)getpagesize();
        for (int i = 0; i < count; ++i) {
            uintptr_t row = (uintptr_t)(table + ids[i] * stride);
            uintptr_t page = row - row % page_size;
            madvise((void *)page, row - page + stride, MADV_WILLNEED);
        }
    }
    int threads = omp_get_max_threads();
    if (threads > 8) threads = 8;
    #pragma omp parallel for schedule(static) num_threads(threads) if(count >= 256 && (size_t)count*cols >= 262144)
    for (int i = 0; i < count; ++i) {
        float *row = out + (size_t)i * copies * cols;
        const uint8_t *src = table + ids[i] * stride;
        if (decode) decode(src, row, cols);
        else memcpy(row, src, cols * sizeof(float));
        for (int j = 1; j < copies; ++j)
            memcpy(row + (size_t)j * cols, row, cols * sizeof(float));
    }
    return 0;
}

// Construct the per-ngram indices directly in the format consumed by gather.
// Unsigned arithmetic implements the model's modulo-2^64 hash.
void citri_ple_rows(const uint32_t *ids, size_t count, uint32_t *history, size_t depth,
                 const uint64_t *multipliers, const uint32_t *offsets, const uint32_t *sizes,
                 size_t per_gram, uint32_t eos, uint32_t *rows) {
    for (size_t t = 0; t < count; t++) {
        uint64_t mixed = ids[t] * multipliers[0];
        for (size_t d = 0; d < depth; d++) {
            mixed ^= history[d] * multipliers[d+1];
            for (size_t j = 0; j < per_gram; j++) {
                size_t head = d * per_gram + j;
                *rows++ = offsets[head] + mixed % sizes[head];
            }
        }
        for (size_t d = depth; d > 1; d--) history[d-1] = ids[t] == eos ? eos : history[d-2];
        history[0] = ids[t];
    }
}
