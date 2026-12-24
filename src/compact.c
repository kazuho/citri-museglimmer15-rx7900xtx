// A tile covers 1,024 weights. Each 32-bit plane has one word per lane.
// The metadata shared by multiple lanes follows the planes. Every tile
// occupies exactly as many bytes as its GGUF source blocks.
#include <stdint.h>
#include <string.h>
#include "weights.h"
#define GGML_COMMON_DECL_C
#include "ggml-common.h"

static uint32_t word(const void *p) {
    uint32_t v;
    memcpy(&v,p,4);
    return v;
}

static void k_tile(int type, const uint8_t *src, uint32_t *dst, int size) {
    for (int r=0;r<4;r++) {
        const uint8_t *b=src+r*size;
        int five=type==GGML_TYPE_Q5_K, six=type==GGML_TYPE_Q6_K;
        if (six) {
            memcpy(dst+192+4*r,b+192,16);
            memcpy((uint8_t *)(dst+208)+2*r,b+208,2);
        } else {
            memcpy(dst+(five ? 160 : 128)+4*r,b,16);
        }
        for (int g=0;g<8;g++) {
            uint32_t *lane=dst+r*8+g;
            uint32_t high[2]={0};
            for (int j=0;j<8;j++) {
                const uint8_t *ql=six ? b+64*(g/4)+32*(g%2) : b+(five ? 48 : 16)+32*(g/2);
                int shift=4*(six ? (g/2)%2 : g%2);
                uint32_t low=(word(ql+4*j)>>shift)&0x0f0f0f0fu;
                if (j%2==0) lane[32*(j/2)]=low;
                else lane[32*(j/2)]|=low<<4;
                if (six) high[j/4]|=((word(b+128+32*(g/4)+4*j)>>(2*(g%4)))&0x03030303u)<<(2*(j%4));
                if (five) high[0]|=((word(b+16+4*j)>>g)&0x01010101u)<<j;
            }
            if (five || six) lane[128]=high[0];
            if (six) lane[160]=high[1];
        }
    }
}

static void grid_tile(int type,const uint8_t *src,uint32_t *dst,int size) {
    int three=type==GGML_TYPE_IQ3_S || type==GGML_TYPE_IQ3_XXS;
    int planes=three ? 96 : 64;
    uint8_t *meta=(uint8_t *)(dst+planes);
    for (int r=0;r<4;r++) {
        const uint8_t *b=src+r*size;
        memcpy(meta+2*r,b,2);
        if (type==GGML_TYPE_IQ2_S || type==GGML_TYPE_IQ3_S) {
            memcpy(meta+8+8*r,b+66,8);
            if (three) memcpy(meta+40+4*r,b+106,4);
            else memcpy(meta+40+8*r,b+74,8);
        }
        if (type==GGML_TYPE_IQ2_XS) memcpy(meta+8+8*r,b+66,8);
        for (int g=0;g<8;g++) {
            uint32_t *lane=dst+8*r+g;
            if (type==GGML_TYPE_IQ2_XS) {
                uint32_t lo=0,signs=0;
                for (int j=0;j<4;j++) {
                    uint16_t code;
                    memcpy(&code,b+2+8*g+2*j,2);
                    lo|=(uint32_t)(code&255)<<(8*j);
                    signs|=(uint32_t)((code>>9)|((code&256)>>1))<<(8*j);
                }
                lane[0]=lo;
                lane[32]=signs;
            } else if (type==GGML_TYPE_IQ2_XXS || type==GGML_TYPE_IQ3_XXS) {
                lane[0]=word(b+2+8*g);
                if (three) lane[64]=word(b+6+8*g);
                uint32_t aux=word(b+(three ? 66+4*g : 6+8*g)),signs=0;
                for (int j=0;j<4;j++)
                    signs|=(((aux>>(7*j))&127)|(((aux>>(28+j))&1)<<7))<<(8*j);
                lane[32]=signs;
            } else {
                lane[0]=word(b+2+(three ? 8 : 4)*g);
                lane[32]=word(b+(three ? 74 : 34)+4*g);
                if (three) lane[64]=word(b+6+8*g);
            }
        }
    }
}

int citri_compact_tiles(int type,const uint8_t *src,uint32_t *dst,int cols,int rows) {
    switch (type) {
    case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K:
    case GGML_TYPE_Q8_0: case GGML_TYPE_IQ4_XS: case GGML_TYPE_IQ2_XS:
    case GGML_TYPE_IQ2_S: case GGML_TYPE_IQ3_S: case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ3_XXS: break;
    default: return -1;
    }
    if (cols%256 || rows%4) return -1;
    size_t block_bytes=ggml_type_size(type);
    size_t tile_bytes=(1024/ggml_blck_size(type))*block_bytes;
    #pragma omp parallel for num_threads(4) if(rows >= 16) schedule(static)
    for (int tile=0;tile<rows*(cols/256)/4;tile++) {
        const uint8_t *in=src+tile*tile_bytes;
        uint32_t packed[272];
        if (type==GGML_TYPE_Q8_0) {
            const block_q8_0 *b=(const block_q8_0 *)in;
            for (int lane=0;lane<32;lane++) {
                memcpy((uint8_t *)(packed+256)+2*lane,&b[lane].d,2);
                for (int j=0;j<8;j++) packed[32*j+lane]=word(b[lane].qs+4*j);
            }
        } else if (type==GGML_TYPE_IQ4_XS) {
            const block_iq4_xs *b=(const block_iq4_xs *)in;
            for (int r=0;r<4;r++) {
                memcpy(packed+128+2*r,&b[r],8);
                for (int g=0;g<8;g++)
                    for (int j=0;j<4;j++) packed[32*j+8*r+g]=word(b[r].qs+16*g+4*j);
            }
        } else if (type==GGML_TYPE_Q4_K || type==GGML_TYPE_Q5_K || type==GGML_TYPE_Q6_K) {
            k_tile(type,in,packed,block_bytes);
        } else {
            grid_tile(type,in,packed,block_bytes);
        }
        memcpy((uint8_t *)dst+tile*tile_bytes,packed,tile_bytes);
    }
    return 0;
}

// Whether a Q4_K super-block's eight 6-bit scales are the same, and its eight
// minimums (q: the twelve bytes that pack them).
static int q4k_shared(const uint8_t *q) {
    int scale=q[0]&63, minimum=q[4]&63, mixed=0;
    for (int j=1;j<4;j++) mixed|=(q[j]&63)!=scale || (q[j+4]&63)!=minimum;
    for (int j=0;j<4;j++) {
        mixed|=((q[j+8]&15)|(q[j]>>6)<<4)!=scale;
        mixed|=((q[j+8]>>4)|(q[j+4]>>6)<<4)!=minimum;
    }
    return !mixed;
}

// Q4_K whose super-blocks each use one scale and one minimum, as strips of
// sixteen rows side by side: for each 32 columns, row 0's four code words,
// then row 1's, ... (word m holds columns 8m..8m+3 in its low nibbles and
// 8m+4..8m+7 in its high ones), and after the strip's codes, for each 256
// columns, a word per row: the FP16 products d*scale and dmin*-minimum that
// the kernels use, rounded as the shaders' half_round. 33 bytes per 64
// weights instead of the GGUF's 36. Returns -2 if a super-block's scales or
// minimums differ.
int citri_row_strips(const uint8_t *src,uint32_t *dst,int cols,int rows) {
    if (cols%256 || rows%16) return -1;
    int groups=cols/256;
    size_t row_bytes=(size_t)groups*144, strip_words=(size_t)groups*528;
    int mixed=0;
    #pragma omp parallel for num_threads(4) schedule(static) reduction(|:mixed)
    for (int strip=0;strip<rows/16;strip++) {
        const uint8_t *in=src+strip*16*row_bytes;
        uint32_t *codes=dst+strip*strip_words, *factors=codes+(size_t)groups*512;
        for (int g=0;g<groups;g++) {
            uint32_t packed[512], products[16];
            for (int r=0;r<16;r++) {
                const uint8_t *b=in+r*row_bytes+g*(size_t)144;
                mixed|=!q4k_shared(b+4);
                // Eight bytes hold word m of blocks c (low nibbles) and c+1.
                for (int c=0;c<8;c+=2) for (int m=0;m<4;m++) {
                    uint64_t pair, low;
                    memcpy(&pair,b+16+16*c+8*m,8);
                    low=pair&0x0f0f0f0f0f0f0f0full;
                    packed[64*c+4*r+m]=(uint32_t)(low|low>>28);
                    low=pair>>4&0x0f0f0f0f0f0f0f0full;
                    packed[64*(c+1)+4*r+m]=(uint32_t)(low|low>>28);
                }
                ggml_fp16_t d[2], half[2];
                float full[2];
                memcpy(d,b,4);
                ggml_fp16_to_fp32_row(d,full,2);
                full[0]*=(float)(b[4]&63);
                full[1]*=-(float)(b[8]&63);
                ggml_fp32_to_fp16_row(full,half,2);
                memcpy(products+r,half,4);
            }
            memcpy(codes+g*(size_t)512,packed,sizeof packed);
            memcpy(factors+g*(size_t)16,products,sizeof products);
        }
    }
    return mixed ? -2 : 0;
}
