#pragma once
#include "ggml.h"

// How a tensor's rows are stored on the GPU: as in the file, as FP16, or
// rearranged by one of the functions at the end.
enum citri_layout { CITRI_PLAIN, CITRI_HALF, CITRI_COMPACT, CITRI_STRIPS, CITRI_DENSE, CITRI_LAYOUTS };
// Beside the statuses of those functions (-1: invalid, -2: cannot be recoded).
enum { CITRI_LOAD_SHORT = -3, CITRI_LOAD_MEMORY = -4 };
size_t citri_loaded_row_size(enum citri_layout layout, int type, int cols);
int citri_load_weights(int fd, size_t offset, enum citri_layout layout, int type, int cols, int64_t rows, uint8_t *dst);
void *citri_map_weights(int fd, size_t bytes);
void citri_unmap_weights(void *base, size_t bytes);
int citri_gather_rows(const uint8_t *table, int type, int cols, uint32_t rows,
                   const uint32_t *ids, int count, int copies, float *out, int prefetch);
void citri_ple_rows(const uint32_t *ids, size_t count, uint32_t *history, size_t depth,
                 const uint64_t *multipliers, const uint32_t *offsets, const uint32_t *sizes,
                 size_t per_gram, uint32_t eos, uint32_t *rows);
int citri_compact_tiles(int type,const uint8_t *src,uint32_t *dst,int cols,int rows);
int citri_row_strips(const uint8_t *src,uint32_t *dst,int cols,int rows);
int citri_iq_dense(int type,const uint8_t *src,uint32_t *dst,int cols,int rows);
