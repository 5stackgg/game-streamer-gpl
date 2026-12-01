/* SPDX-License-Identifier: MIT */
/*
 * 5Stack HUD layer surfaces: the shared-memory layout a HUD producer writes and
 * the capture reads.
 *
 * Copyright (c) 2026 5Stack
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 * The protocol is hud/docs/contracts.md §2.
 */
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define HUD_SURFACE_MAGIC "5SHUDSF1"
#define HUD_SURFACE_VERSION 1u
#define HUD_SURFACE_HEADER_BYTES 4096u
#define HUD_SURFACE_TILE 32u
#define HUD_SURFACE_SLOTS 4u
#define HUD_SURFACE_LANES 4u
#define HUD_SURFACE_LANE_CAPTURE 0u
#define HUD_SURFACE_LANE_PRESENT 1u
#define HUD_SURFACE_LANE_PARENT 2u
#define HUD_SURFACE_LANE_FREE 0xFFFFFFFFu
#define HUD_SURFACE_ACQUIRE_TRIES 3
#define HUD_SURFACE_STALE_NS 2000000000ull
#define HUD_SURFACE_MAX_DIM 16384u
#define HUD_SURFACE_MAX_BYTES (512ull * 1024 * 1024)
#define HUD_SURFACE_LAYER_WEB 0u
#define HUD_SURFACE_LAYER_HUD 2u
#define HUD_SURFACE_LAYERS 3u

struct hud_surface_header {
    char magic[8];
    uint32_t version;
    uint32_t layer;
    uint32_t width;
    uint32_t height;
    uint32_t stride;
    uint32_t tile;
    uint32_t slots;
    uint32_t coverage_bytes;
    uint64_t heartbeat_ns;
    uint64_t published;
    uint32_t lanes[HUD_SURFACE_LANES];
    uint64_t pixel_offset[HUD_SURFACE_SLOTS];
    uint64_t coverage_offset[HUD_SURFACE_SLOTS];
};

_Static_assert(offsetof(struct hud_surface_header, version) == 8, "version at 8");
_Static_assert(offsetof(struct hud_surface_header, layer) == 12, "layer at 12");
_Static_assert(offsetof(struct hud_surface_header, width) == 16, "width at 16");
_Static_assert(offsetof(struct hud_surface_header, height) == 20, "height at 20");
_Static_assert(offsetof(struct hud_surface_header, stride) == 24, "stride at 24");
_Static_assert(offsetof(struct hud_surface_header, tile) == 28, "tile at 28");
_Static_assert(offsetof(struct hud_surface_header, slots) == 32, "slots at 32");
_Static_assert(offsetof(struct hud_surface_header, coverage_bytes) == 36, "coverage bytes at 36");
_Static_assert(offsetof(struct hud_surface_header, heartbeat_ns) == 40, "heartbeat at 40");
_Static_assert(offsetof(struct hud_surface_header, published) == 48, "published at 48");
_Static_assert(offsetof(struct hud_surface_header, lanes) == 56, "lanes at 56");
_Static_assert(offsetof(struct hud_surface_header, pixel_offset) == 72, "pixel offsets at 72");
_Static_assert(offsetof(struct hud_surface_header, coverage_offset) == 104, "coverage offsets at 104");
_Static_assert(sizeof(struct hud_surface_header) == 136, "header is 136 bytes");

struct hud_surface_view {
    uint8_t *base;
    size_t len;
    uint32_t layer;
    uint32_t width;
    uint32_t height;
    uint32_t stride;
    uint32_t tiles_x;
    uint32_t tiles_y;
    uint32_t coverage_bytes;
    uint64_t pixel_offset[HUD_SURFACE_SLOTS];
    uint64_t coverage_offset[HUD_SURFACE_SLOTS];
};

static inline uint32_t hud_surface_tiles(uint32_t px)
{
    return (px + HUD_SURFACE_TILE - 1) / HUD_SURFACE_TILE;
}

static inline uint32_t hud_surface_coverage_bytes(uint32_t width, uint32_t height)
{
    const uint64_t tiles = (uint64_t)hud_surface_tiles(width) * hud_surface_tiles(height);
    return (uint32_t)(((tiles + 63) / 64) * 8);
}

static inline uint64_t hud_surface_bytes(uint32_t width, uint32_t height)
{
    const uint64_t pixels = (uint64_t)width * 4 * height;
    const uint64_t coverage = hud_surface_coverage_bytes(width, height);
    return HUD_SURFACE_HEADER_BYTES + HUD_SURFACE_SLOTS * (pixels + coverage);
}

static inline bool hud_surface_span_ok(uint64_t off, uint64_t len, size_t map_len)
{
    if (off < HUD_SURFACE_HEADER_BYTES || off > map_len) {
        return false;
    }
    return len <= map_len - off;
}

/* Copies the checked geometry into *v so later producer writes can't move what the reader touches. */
static inline const char *hud_surface_check(struct hud_surface_view *v, uint8_t *base, size_t map_len,
                                            uint32_t layer, uint32_t width, uint32_t height)
{
    struct hud_surface_header h;
    if (!base || map_len < HUD_SURFACE_HEADER_BYTES) {
        return "smaller than the header";
    }
    if (map_len > HUD_SURFACE_MAX_BYTES) {
        return "larger than the cap";
    }
    memcpy(&h, base, sizeof(h));
    if (memcmp(h.magic, HUD_SURFACE_MAGIC, 8) != 0) {
        return "bad magic";
    }
    if (h.version != HUD_SURFACE_VERSION) {
        return "unknown version";
    }
    if (layer >= HUD_SURFACE_LAYERS || h.layer != layer) {
        return "bad layer index";
    }
    if (h.width == 0 || h.height == 0 || h.width > HUD_SURFACE_MAX_DIM || h.height > HUD_SURFACE_MAX_DIM) {
        return "bad size";
    }
    if (h.width != width || h.height != height) {
        return "size differs from the layer message";
    }
    if (h.stride != h.width * 4) {
        return "bad stride";
    }
    if (h.tile != HUD_SURFACE_TILE) {
        return "bad tile";
    }
    if (h.slots != HUD_SURFACE_SLOTS) {
        return "bad slot count";
    }
    if (h.coverage_bytes != hud_surface_coverage_bytes(h.width, h.height)) {
        return "bad coverage size";
    }
    const uint64_t pixels = (uint64_t)h.stride * h.height;
    for (uint32_t s = 0; s < HUD_SURFACE_SLOTS; s++) {
        if (!hud_surface_span_ok(h.pixel_offset[s], pixels, map_len)) {
            return "pixel offset out of bounds";
        }
        if (!hud_surface_span_ok(h.coverage_offset[s], h.coverage_bytes, map_len)) {
            return "coverage offset out of bounds";
        }
    }
    v->base = base;
    v->len = map_len;
    v->layer = layer;
    v->width = h.width;
    v->height = h.height;
    v->stride = h.stride;
    v->tiles_x = hud_surface_tiles(h.width);
    v->tiles_y = hud_surface_tiles(h.height);
    v->coverage_bytes = h.coverage_bytes;
    memcpy(v->pixel_offset, h.pixel_offset, sizeof(v->pixel_offset));
    memcpy(v->coverage_offset, h.coverage_offset, sizeof(v->coverage_offset));
    return NULL;
}

static inline struct hud_surface_header *hud_surface_header(const struct hud_surface_view *v)
{
    return (struct hud_surface_header *)(void *)v->base;
}

static inline bool hud_surface_fresh(const struct hud_surface_view *v, uint64_t now_ns)
{
    const uint64_t beat = __atomic_load_n(&hud_surface_header(v)->heartbeat_ns, __ATOMIC_ACQUIRE);
    if (beat == 0) {
        return false;
    }
    if (beat > now_ns) {
        return beat - now_ns <= HUD_SURFACE_STALE_NS;
    }
    return now_ns - beat <= HUD_SURFACE_STALE_NS;
}

#ifndef HUD_SURFACE_TEST_HOOK
#define HUD_SURFACE_TEST_HOOK(view, attempt) ((void)0)
#endif

static inline int hud_surface_acquire(const struct hud_surface_view *v, uint32_t lane, uint64_t *published)
{
    struct hud_surface_header *h = hud_surface_header(v);
    uint64_t p = __atomic_load_n(&h->published, __ATOMIC_ACQUIRE);
    for (int attempt = 0; attempt < HUD_SURFACE_ACQUIRE_TRIES && p != 0; attempt++) {
        const uint32_t slot = (uint32_t)(p & (HUD_SURFACE_SLOTS - 1));
        __atomic_store_n(&h->lanes[lane], slot, __ATOMIC_SEQ_CST);
        HUD_SURFACE_TEST_HOOK(v, attempt);
        const uint64_t again = __atomic_load_n(&h->published, __ATOMIC_SEQ_CST);
        if (again == p) {
            *published = p;
            return (int)slot;
        }
        p = again;
    }
    __atomic_store_n(&h->lanes[lane], HUD_SURFACE_LANE_FREE, __ATOMIC_SEQ_CST);
    return -1;
}

static inline void hud_surface_release(const struct hud_surface_view *v, uint32_t lane)
{
    __atomic_store_n(&hud_surface_header(v)->lanes[lane], HUD_SURFACE_LANE_FREE, __ATOMIC_RELEASE);
}

static inline const uint8_t *hud_surface_pixels(const struct hud_surface_view *v, int slot)
{
    return v->base + v->pixel_offset[slot];
}

static inline const uint8_t *hud_surface_coverage(const struct hud_surface_view *v, int slot)
{
    return v->base + v->coverage_offset[slot];
}

static inline bool hud_surface_tile_covered(const uint8_t *coverage, uint32_t tiles_x, uint32_t tx, uint32_t ty)
{
    const uint32_t bit = ty * tiles_x + tx;
    return (coverage[bit >> 3] >> (bit & 7u)) & 1u;
}
