#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <immintrin.h>

#include "hud-surface.h"

typedef void (*HudBlendRow)(uint8_t *dst, const uint8_t *src, size_t pixels);

static inline uint8_t hud_blend_channel(uint8_t s, uint8_t d, uint8_t inv_a)
{
    const uint32_t t = (uint32_t)d * inv_a + 128;
    const uint32_t v = s + ((t + (t >> 8)) >> 8);
    return v > 255 ? 255 : (uint8_t)v;
}

static inline void hud_blend_row_scalar(uint8_t *dst, const uint8_t *src, size_t pixels)
{
    for (size_t i = 0; i < pixels; i++, dst += 4, src += 4) {
        const uint8_t a = src[3];
        if (a == 0 && src[0] == 0 && src[1] == 0 && src[2] == 0) {
            continue;
        }
        const uint8_t inv = (uint8_t)(255 - a);
        dst[0] = hud_blend_channel(src[0], dst[0], inv);
        dst[1] = hud_blend_channel(src[1], dst[1], inv);
        dst[2] = hud_blend_channel(src[2], dst[2], inv);
        dst[3] = hud_blend_channel(src[3], dst[3], inv);
    }
}

__attribute__((target("sse4.1")))
static inline void hud_blend_row_sse41(uint8_t *dst, const uint8_t *src, size_t pixels)
{
    const __m128i zero = _mm_setzero_si128();
    const __m128i ones = _mm_set1_epi8((char)0xFF);
    const __m128i half = _mm_set1_epi16(128);
    const __m128i alpha = _mm_setr_epi8(3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15);
    size_t i = 0;
    for (; i + 4 <= pixels; i += 4) {
        const __m128i s = _mm_loadu_si128((const __m128i *)(const void *)(src + i * 4));
        if (_mm_testz_si128(s, s)) {
            continue;
        }
        const __m128i d = _mm_loadu_si128((const __m128i *)(void *)(dst + i * 4));
        const __m128i inv = _mm_sub_epi8(ones, _mm_shuffle_epi8(s, alpha));
        __m128i lo = _mm_add_epi16(_mm_mullo_epi16(_mm_unpacklo_epi8(d, zero), _mm_unpacklo_epi8(inv, zero)), half);
        __m128i hi = _mm_add_epi16(_mm_mullo_epi16(_mm_unpackhi_epi8(d, zero), _mm_unpackhi_epi8(inv, zero)), half);
        lo = _mm_srli_epi16(_mm_add_epi16(lo, _mm_srli_epi16(lo, 8)), 8);
        hi = _mm_srli_epi16(_mm_add_epi16(hi, _mm_srli_epi16(hi, 8)), 8);
        _mm_storeu_si128((__m128i *)(void *)(dst + i * 4), _mm_adds_epu8(s, _mm_packus_epi16(lo, hi)));
    }
    hud_blend_row_scalar(dst + i * 4, src + i * 4, pixels - i);
}

__attribute__((target("avx2")))
static inline void hud_blend_row_avx2(uint8_t *dst, const uint8_t *src, size_t pixels)
{
    const __m256i zero = _mm256_setzero_si256();
    const __m256i ones = _mm256_set1_epi8((char)0xFF);
    const __m256i half = _mm256_set1_epi16(128);
    const __m256i alpha = _mm256_setr_epi8(3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15,
                                           3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15);
    size_t i = 0;
    for (; i + 8 <= pixels; i += 8) {
        const __m256i s = _mm256_loadu_si256((const __m256i *)(const void *)(src + i * 4));
        if (_mm256_testz_si256(s, s)) {
            continue;
        }
        const __m256i d = _mm256_loadu_si256((const __m256i *)(void *)(dst + i * 4));
        const __m256i inv = _mm256_sub_epi8(ones, _mm256_shuffle_epi8(s, alpha));
        __m256i lo = _mm256_add_epi16(_mm256_mullo_epi16(_mm256_unpacklo_epi8(d, zero), _mm256_unpacklo_epi8(inv, zero)), half);
        __m256i hi = _mm256_add_epi16(_mm256_mullo_epi16(_mm256_unpackhi_epi8(d, zero), _mm256_unpackhi_epi8(inv, zero)), half);
        lo = _mm256_srli_epi16(_mm256_add_epi16(lo, _mm256_srli_epi16(lo, 8)), 8);
        hi = _mm256_srli_epi16(_mm256_add_epi16(hi, _mm256_srli_epi16(hi, 8)), 8);
        _mm256_storeu_si256((__m256i *)(void *)(dst + i * 4), _mm256_adds_epu8(s, _mm256_packus_epi16(lo, hi)));
    }
    hud_blend_row_sse41(dst + i * 4, src + i * 4, pixels - i);
}

static inline HudBlendRow hud_blend_row_best(const char **name)
{
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2")) {
        *name = "avx2";
        return hud_blend_row_avx2;
    }
    if (__builtin_cpu_supports("sse4.1")) {
        *name = "sse4.1";
        return hud_blend_row_sse41;
    }
    *name = "scalar";
    return hud_blend_row_scalar;
}

typedef struct {
    const uint8_t *pixels;
    const uint8_t *coverage;
    uint64_t gen;
    uint64_t published;
    uint8_t *base;
    size_t len;
} HudLayerFrame;

typedef struct {
    uint32_t width;
    uint32_t height;
    uint32_t stride;
    uint32_t tiles_x;
    uint32_t tiles_y;
    uint8_t *covered;
    uint8_t *saved;
    bool dirty;
    int nlayers;
    uint64_t gen[HUD_SURFACE_LAYERS];
    uint64_t published[HUD_SURFACE_LAYERS];
    HudBlendRow blend;
} HudCompose;

static inline void hud_compose_free(HudCompose *c)
{
    free(c->covered);
    free(c->saved);
    memset(c, 0, sizeof(*c));
}

static inline bool hud_compose_geometry(HudCompose *c, uint32_t width, uint32_t height, uint32_t stride)
{
    if (c->covered && c->width == width && c->height == height && c->stride == stride) {
        return true;
    }
    HudBlendRow blend = c->blend;
    hud_compose_free(c);
    c->blend = blend;
    if (width == 0 || height == 0 || stride < width * 4) {
        return false;
    }
    c->tiles_x = hud_surface_tiles(width);
    c->tiles_y = hud_surface_tiles(height);
    c->covered = calloc((size_t)c->tiles_x * c->tiles_y, 1);
    c->saved = malloc((size_t)stride * height);
    if (!c->covered || !c->saved) {
        hud_compose_free(c);
        c->blend = blend;
        return false;
    }
    c->width = width;
    c->height = height;
    c->stride = stride;
    return true;
}

static inline void hud_compose_forget(HudCompose *c)
{
    if (c->covered) {
        memset(c->covered, 0, (size_t)c->tiles_x * c->tiles_y);
    }
    c->dirty = false;
    c->nlayers = 0;
}

static inline void hud_compose_tile_rows(const HudCompose *c, uint32_t tx, uint32_t ty, size_t *off, size_t *bytes, uint32_t *rows)
{
    const uint32_t x0 = tx * HUD_SURFACE_TILE;
    const uint32_t y0 = ty * HUD_SURFACE_TILE;
    const uint32_t w = c->width - x0 < HUD_SURFACE_TILE ? c->width - x0 : HUD_SURFACE_TILE;
    *rows = c->height - y0 < HUD_SURFACE_TILE ? c->height - y0 : HUD_SURFACE_TILE;
    *off = (size_t)y0 * c->stride + (size_t)x0 * 4;
    *bytes = (size_t)w * 4;
}

static inline void hud_compose_copy_tiles(const HudCompose *c, uint8_t *dst, const uint8_t *src)
{
    for (uint32_t ty = 0; ty < c->tiles_y; ty++) {
        for (uint32_t tx = 0; tx < c->tiles_x; tx++) {
            if (!c->covered[ty * c->tiles_x + tx]) {
                continue;
            }
            size_t off, bytes;
            uint32_t rows;
            hud_compose_tile_rows(c, tx, ty, &off, &bytes, &rows);
            for (uint32_t y = 0; y < rows; y++) {
                memcpy(dst + off + (size_t)y * c->stride, src + off + (size_t)y * c->stride, bytes);
            }
        }
    }
}

static inline void hud_compose_restore(HudCompose *c, uint8_t *frame)
{
    if (c->dirty) {
        hud_compose_copy_tiles(c, frame, c->saved);
    }
}

static inline bool hud_compose_same(const HudCompose *c, const HudLayerFrame *layers, int n)
{
    if (c->nlayers != n) {
        return false;
    }
    for (int i = 0; i < n; i++) {
        if (c->gen[i] != layers[i].gen || c->published[i] != layers[i].published) {
            return false;
        }
    }
    return true;
}

static inline void hud_compose_blend_layer(const HudCompose *c, uint8_t *frame, const HudLayerFrame *l)
{
    const size_t src_stride = (size_t)c->width * 4;
    for (uint32_t ty = 0; ty < c->tiles_y; ty++) {
        uint32_t tx = 0;
        while (tx < c->tiles_x) {
            if (!hud_surface_tile_covered(l->coverage, c->tiles_x, tx, ty)) {
                tx++;
                continue;
            }
            const uint32_t run = tx;
            while (tx < c->tiles_x && hud_surface_tile_covered(l->coverage, c->tiles_x, tx, ty)) {
                tx++;
            }
            const uint32_t x0 = run * HUD_SURFACE_TILE;
            const uint32_t x1 = tx * HUD_SURFACE_TILE < c->width ? tx * HUD_SURFACE_TILE : c->width;
            const uint32_t y0 = ty * HUD_SURFACE_TILE;
            const uint32_t y1 = y0 + HUD_SURFACE_TILE < c->height ? y0 + HUD_SURFACE_TILE : c->height;
            for (uint32_t y = y0; y < y1; y++) {
                c->blend(frame + (size_t)y * c->stride + (size_t)x0 * 4,
                         l->pixels + (size_t)y * src_stride + (size_t)x0 * 4, x1 - x0);
            }
        }
    }
}

/* frame must be clean: restored, or fresh from cs2. */
static inline void hud_compose_apply(HudCompose *c, uint8_t *frame, const HudLayerFrame *layers, int n)
{
    const size_t tiles = (size_t)c->tiles_x * c->tiles_y;
    memset(c->covered, 0, tiles);
    bool any = false;
    for (int i = 0; i < n; i++) {
        for (uint32_t ty = 0; ty < c->tiles_y; ty++) {
            for (uint32_t tx = 0; tx < c->tiles_x; tx++) {
                if (hud_surface_tile_covered(layers[i].coverage, c->tiles_x, tx, ty)) {
                    c->covered[ty * c->tiles_x + tx] = 1;
                    any = true;
                }
            }
        }
    }
    c->dirty = any;
    if (any) {
        hud_compose_copy_tiles(c, c->saved, frame);
        for (int i = 0; i < n; i++) {
            hud_compose_blend_layer(c, frame, &layers[i]);
        }
    }
    c->nlayers = n;
    for (int i = 0; i < n; i++) {
        c->gen[i] = layers[i].gen;
        c->published[i] = layers[i].published;
    }
}
