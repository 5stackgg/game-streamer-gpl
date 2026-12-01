#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int moves_left;
static uint64_t move_to;
#define HUD_SURFACE_TEST_HOOK(view, attempt) \
    do { \
        if (moves_left > 0) { \
            moves_left--; \
            __atomic_store_n(&hud_surface_header(view)->published, move_to++, __ATOMIC_SEQ_CST); \
        } \
    } while (0)
#include "hud-surface.h"

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); exit(1); } } while (0)

#define W 200
#define H 70
#define NOW 9000000000000ull

static uint8_t *surface_new(size_t *len)
{
    *len = (size_t)hud_surface_bytes(W, H);
    uint8_t *base = aligned_alloc(4096, (*len + 4095) / 4096 * 4096);
    memset(base, 0, *len);
    struct hud_surface_header *h = (struct hud_surface_header *)(void *)base;
    memcpy(h->magic, HUD_SURFACE_MAGIC, 8);
    h->version = 1;
    h->layer = 2;
    h->width = W;
    h->height = H;
    h->stride = W * 4;
    h->tile = 32;
    h->slots = 4;
    h->coverage_bytes = hud_surface_coverage_bytes(W, H);
    h->heartbeat_ns = NOW;
    for (int i = 0; i < 4; i++) {
        h->lanes[i] = HUD_SURFACE_LANE_FREE;
        h->pixel_offset[i] = HUD_SURFACE_HEADER_BYTES + (uint64_t)i * W * 4 * H;
        h->coverage_offset[i] = HUD_SURFACE_HEADER_BYTES + 4ull * W * 4 * H + (uint64_t)i * h->coverage_bytes;
    }
    return base;
}

static struct hud_surface_header *hdr(uint8_t *base)
{
    return (struct hud_surface_header *)(void *)base;
}

static const char *check_with(void (*spoil)(struct hud_surface_header *), uint32_t layer, uint32_t w, uint32_t h, size_t shrink)
{
    size_t len;
    uint8_t *base = surface_new(&len);
    if (spoil) {
        spoil(hdr(base));
    }
    struct hud_surface_view v;
    const char *why = hud_surface_check(&v, base, len - shrink, layer, w, h);
    free(base);
    return why;
}

static void bad_magic(struct hud_surface_header *h) { h->magic[7] = '2'; }
static void bad_version(struct hud_surface_header *h) { h->version = 2; }
static void bad_layer(struct hud_surface_header *h) { h->layer = 0; }
static void bad_stride(struct hud_surface_header *h) { h->stride = W * 4 + 64; }
static void bad_tile(struct hud_surface_header *h) { h->tile = 16; }
static void bad_slots(struct hud_surface_header *h) { h->slots = 2; }
static void bad_coverage(struct hud_surface_header *h) { h->coverage_bytes = 1; }
static void pixels_past_end(struct hud_surface_header *h) { h->pixel_offset[3] += 64; }
static void pixels_in_header(struct hud_surface_header *h) { h->pixel_offset[1] = 64; }
static void pixels_wrap(struct hud_surface_header *h) { h->pixel_offset[2] = UINT64_MAX - 100; }
static void coverage_past_end(struct hud_surface_header *h) { h->coverage_offset[3] = UINT64_MAX / 2; }
static void huge_size(struct hud_surface_header *h) { h->width = 70000; }

static void the_header_is_validated_before_any_read(void)
{
    CHECK(check_with(NULL, 2, W, H, 0) == NULL);
    CHECK(check_with(bad_magic, 2, W, H, 0) != NULL);
    CHECK(check_with(bad_version, 2, W, H, 0) != NULL);
    CHECK(check_with(bad_layer, 2, W, H, 0) != NULL);
    CHECK(check_with(NULL, 7, W, H, 0) != NULL);
    CHECK(check_with(NULL, 2, W + 1, H, 0) != NULL);
    CHECK(check_with(bad_stride, 2, W, H, 0) != NULL);
    CHECK(check_with(bad_tile, 2, W, H, 0) != NULL);
    CHECK(check_with(bad_slots, 2, W, H, 0) != NULL);
    CHECK(check_with(bad_coverage, 2, W, H, 0) != NULL);
    CHECK(check_with(pixels_past_end, 2, W, H, 0) != NULL);
    CHECK(check_with(pixels_in_header, 2, W, H, 0) != NULL);
    CHECK(check_with(pixels_wrap, 2, W, H, 0) != NULL);
    CHECK(check_with(coverage_past_end, 2, W, H, 0) != NULL);
    CHECK(check_with(huge_size, 2, 70000, H, 0) != NULL);
    CHECK(check_with(NULL, 2, W, H, 1) != NULL);
    CHECK(hud_surface_check(&(struct hud_surface_view){0}, NULL, 0, 2, W, H) != NULL);
    uint8_t tiny[100] = {0};
    CHECK(hud_surface_check(&(struct hud_surface_view){0}, tiny, sizeof(tiny), 2, W, H) != NULL);
}

static void the_view_keeps_the_geometry_it_checked(void)
{
    size_t len;
    uint8_t *base = surface_new(&len);
    struct hud_surface_view v;
    CHECK(hud_surface_check(&v, base, len, 2, W, H) == NULL);
    const uint64_t first = v.pixel_offset[0];
    hdr(base)->pixel_offset[0] = UINT64_MAX;
    hdr(base)->width = 1;
    CHECK(v.pixel_offset[0] == first && v.width == W && v.tiles_x == 7 && v.tiles_y == 3);
    CHECK(hud_surface_pixels(&v, 0) == base + first);
    free(base);
}

static void a_stale_or_missing_heartbeat_stops_the_layer(void)
{
    size_t len;
    uint8_t *base = surface_new(&len);
    struct hud_surface_view v;
    CHECK(hud_surface_check(&v, base, len, 2, W, H) == NULL);
    CHECK(hud_surface_fresh(&v, NOW));
    CHECK(hud_surface_fresh(&v, NOW + HUD_SURFACE_STALE_NS));
    CHECK(!hud_surface_fresh(&v, NOW + HUD_SURFACE_STALE_NS + 1));
    CHECK(hud_surface_fresh(&v, NOW - 1000));
    CHECK(!hud_surface_fresh(&v, NOW - HUD_SURFACE_STALE_NS - 1));
    hdr(base)->heartbeat_ns = 0;
    CHECK(!hud_surface_fresh(&v, NOW));
    free(base);
}

static void the_reader_holds_the_newest_slot_and_frees_its_lane(void)
{
    size_t len;
    uint8_t *base = surface_new(&len);
    struct hud_surface_view v;
    CHECK(hud_surface_check(&v, base, len, 2, W, H) == NULL);
    uint64_t got = 0;
    CHECK(hud_surface_acquire(&v, HUD_SURFACE_LANE_CAPTURE, &got) == -1);
    CHECK(hdr(base)->lanes[0] == HUD_SURFACE_LANE_FREE);

    hdr(base)->published = (7ull << 2) | 3;
    CHECK(hud_surface_acquire(&v, HUD_SURFACE_LANE_CAPTURE, &got) == 3);
    CHECK(got == ((7ull << 2) | 3));
    CHECK(hdr(base)->lanes[0] == 3);
    CHECK(hdr(base)->lanes[1] == HUD_SURFACE_LANE_FREE);
    hud_surface_release(&v, HUD_SURFACE_LANE_CAPTURE);
    CHECK(hdr(base)->lanes[0] == HUD_SURFACE_LANE_FREE);

    CHECK(hud_surface_acquire(&v, HUD_SURFACE_LANE_PRESENT, &got) == 3);
    CHECK(hdr(base)->lanes[1] == 3 && hdr(base)->lanes[0] == HUD_SURFACE_LANE_FREE);
    hud_surface_release(&v, HUD_SURFACE_LANE_PRESENT);
    free(base);
}

static void a_publish_during_the_hold_is_retried_and_never_torn(void)
{
    size_t len;
    uint8_t *base = surface_new(&len);
    struct hud_surface_view v;
    CHECK(hud_surface_check(&v, base, len, 2, W, H) == NULL);
    uint64_t got = 0;

    hdr(base)->published = (10ull << 2) | 0;
    moves_left = 1;
    move_to = (11ull << 2) | 1;
    CHECK(hud_surface_acquire(&v, HUD_SURFACE_LANE_CAPTURE, &got) == 1);
    CHECK(got == ((11ull << 2) | 1));
    CHECK(hdr(base)->lanes[0] == 1);
    hud_surface_release(&v, HUD_SURFACE_LANE_CAPTURE);

    hdr(base)->published = (20ull << 2) | 0;
    moves_left = 2;
    move_to = (21ull << 2) | 1;
    CHECK(hud_surface_acquire(&v, HUD_SURFACE_LANE_CAPTURE, &got) == 2);
    CHECK(got == ((21ull << 2) | 2));
    hud_surface_release(&v, HUD_SURFACE_LANE_CAPTURE);

    hdr(base)->published = (30ull << 2) | 0;
    moves_left = 3;
    move_to = (31ull << 2) | 1;
    CHECK(hud_surface_acquire(&v, HUD_SURFACE_LANE_CAPTURE, &got) == -1);
    CHECK(hdr(base)->lanes[0] == HUD_SURFACE_LANE_FREE);
    CHECK(moves_left == 0);
    free(base);
}

typedef struct {
    uint8_t *base;
    struct hud_surface_view v;
    volatile int stop;
    uint64_t frames;
    int obey_lanes;
} Race;

static void *producer(void *arg)
{
    Race *r = arg;
    struct hud_surface_header *h = hdr(r->base);
    uint64_t seq = 1;
    while (!r->stop) {
        const uint64_t newest = __atomic_load_n(&h->published, __ATOMIC_SEQ_CST);
        uint32_t slot = 0;
        for (; slot < HUD_SURFACE_SLOTS; slot++) {
            const bool newest_slot = newest != 0 && (newest & 3) == slot;
            bool in_lane = false;
            for (uint32_t l = 0; r->obey_lanes && l < HUD_SURFACE_LANES; l++) {
                in_lane = in_lane || __atomic_load_n(&h->lanes[l], __ATOMIC_SEQ_CST) == slot;
            }
            if (!newest_slot && !in_lane) {
                break;
            }
        }
        if (slot == HUD_SURFACE_SLOTS) {
            continue;
        }
        uint32_t *px = (uint32_t *)(void *)(r->base + r->v.pixel_offset[slot]);
        for (size_t i = 0; i < (size_t)W * H; i++) {
            __atomic_store_n(&px[i], (uint32_t)seq, __ATOMIC_RELAXED);
        }
        __atomic_store_n(&h->published, (seq << 2) | slot, __ATOMIC_SEQ_CST);
        seq++;
        __atomic_add_fetch(&r->frames, 1, __ATOMIC_RELAXED);
    }
    return NULL;
}

static uint64_t torn_reads(int obey_lanes)
{
    Race r = { .obey_lanes = obey_lanes };
    size_t len;
    r.base = surface_new(&len);
    CHECK(hud_surface_check(&r.v, r.base, len, 2, W, H) == NULL);
    pthread_t t;
    pthread_create(&t, NULL, producer, &r);
    uint64_t torn = 0, held = 0;
    const time_t give_up = time(NULL) + 20;
    while (time(NULL) < give_up) {
        const uint64_t written = __atomic_load_n(&r.frames, __ATOMIC_RELAXED);
        if (obey_lanes ? (held >= 20000 && written >= 20000) : torn > 0) {
            break;
        }
        uint64_t got = 0;
        const int slot = hud_surface_acquire(&r.v, HUD_SURFACE_LANE_CAPTURE, &got);
        if (slot < 0) {
            continue;
        }
        held++;
        const uint32_t *px = (const uint32_t *)(const void *)hud_surface_pixels(&r.v, slot);
        const uint32_t want = (uint32_t)(got >> 2);
        for (size_t i = 0; i < (size_t)W * H; i++) {
            if (__atomic_load_n(&px[i], __ATOMIC_RELAXED) != want) {
                torn++;
                break;
            }
        }
        hud_surface_release(&r.v, HUD_SURFACE_LANE_CAPTURE);
    }
    r.stop = 1;
    pthread_join(t, NULL);
    printf("  %s producer: %llu frames written, %llu held, %llu torn\n", obey_lanes ? "lane-aware" : "lane-blind",
           (unsigned long long)r.frames, (unsigned long long)held, (unsigned long long)torn);
    if (obey_lanes) {
        CHECK(held >= 20000 && r.frames >= 20000);
    }
    free(r.base);
    return torn;
}

int main(void)
{
    the_header_is_validated_before_any_read();
    the_view_keeps_the_geometry_it_checked();
    a_stale_or_missing_heartbeat_stops_the_layer();
    the_reader_holds_the_newest_slot_and_frees_its_lane();
    a_publish_during_the_hold_is_retried_and_never_torn();
    CHECK(torn_reads(1) == 0);
    CHECK(torn_reads(0) > 0);
    puts("PASS: bad headers and offsets are refused, a stale heartbeat stops the layer, a held slot is never overwritten");
    return 0;
}
