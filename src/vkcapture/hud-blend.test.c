#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "hud-blend.h"

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); exit(1); } } while (0)

static uint32_t rng = 0x5eed1234u;
static uint32_t next_rand(void)
{
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    return rng;
}

static uint8_t reference(uint8_t s, uint8_t d, uint8_t a)
{
    const uint32_t x = (uint32_t)d * (255u - a);
    const uint32_t v = s + (2 * x + 255) / 510;
    return v > 255 ? 255 : (uint8_t)v;
}

typedef struct {
    const char *name;
    HudBlendRow fn;
    bool available;
} Kernel;

static void random_premultiplied(uint8_t *px, size_t n, int zero_every)
{
    for (size_t i = 0; i < n; i++) {
        uint8_t *p = px + i * 4;
        if (zero_every && next_rand() % zero_every == 0) {
            memset(p, 0, 4);
            continue;
        }
        const uint8_t a = (uint8_t)next_rand();
        p[3] = a;
        for (int c = 0; c < 3; c++) {
            p[c] = a ? (uint8_t)(next_rand() % (a + 1u)) : 0;
        }
    }
}

static void kernels_match_the_formula_on_every_value(Kernel *k, int nk)
{
    enum { PX = 256 * 37 };
    uint8_t *src = malloc(PX * 4), *dst = malloc(PX * 4), *want = malloc(PX * 4), *got = malloc(PX * 4);
    for (int a = 0; a < 256; a++) {
        for (int s = 0; s <= a; s += (a > 40 ? 7 : 1)) {
            for (size_t i = 0; i < PX; i++) {
                const uint8_t d = (uint8_t)(i % 256);
                uint8_t *p = src + i * 4;
                p[0] = (uint8_t)s;
                p[1] = (uint8_t)(a - s);
                p[2] = (uint8_t)(s / 2);
                p[3] = (uint8_t)a;
                memset(dst + i * 4, d, 4);
                dst[i * 4 + 1] = (uint8_t)(255 - d);
                for (int c = 0; c < 4; c++) {
                    want[i * 4 + c] = reference(p[c], dst[i * 4 + c], (uint8_t)a);
                }
            }
            for (int j = 0; j < nk; j++) {
                if (!k[j].available) {
                    continue;
                }
                memcpy(got, dst, PX * 4);
                k[j].fn(got, src, PX);
                if (memcmp(got, want, PX * 4) != 0) {
                    fprintf(stderr, "FAIL %s differs from the formula at alpha=%d s=%d\n", k[j].name, a, s);
                    exit(1);
                }
            }
        }
    }
    free(src);
    free(dst);
    free(want);
    free(got);
}

static void kernels_agree_on_random_rows_and_tails(Kernel *k, int nk)
{
    enum { MAXPX = 1000 };
    uint8_t src[MAXPX * 4], base[MAXPX * 4], ref[MAXPX * 4], got[MAXPX * 4];
    for (int round = 0; round < 4000; round++) {
        const size_t n = 1 + next_rand() % MAXPX;
        const size_t skew = next_rand() % 4;
        random_premultiplied(src, MAXPX, round % 3 == 0 ? 3 : 0);
        for (size_t i = 0; i < sizeof(base); i++) {
            base[i] = (uint8_t)next_rand();
        }
        if (round % 50 == 0) {
            for (size_t i = 0; i < n; i++) {
                src[i * 4] = 255;
                src[i * 4 + 3] = (uint8_t)(i & 1 ? 255 : 10);
            }
        }
        memcpy(ref, base, sizeof(base));
        hud_blend_row_scalar(ref + skew * 4, src + skew * 4, n - (n > skew ? skew : n));
        for (int j = 0; j < nk; j++) {
            if (!k[j].available) {
                continue;
            }
            memcpy(got, base, sizeof(base));
            k[j].fn(got + skew * 4, src + skew * 4, n - (n > skew ? skew : n));
            if (memcmp(got, ref, sizeof(ref)) != 0) {
                fprintf(stderr, "FAIL %s differs from scalar on a %zu-pixel row\n", k[j].name, n);
                exit(1);
            }
        }
    }
}

typedef struct {
    uint32_t w, h, stride;
    uint8_t *px;
} Frame;

static Frame frame_new(uint32_t w, uint32_t h, uint32_t pad)
{
    Frame f = { w, h, w * 4 + pad, NULL };
    f.px = malloc((size_t)f.stride * h);
    for (size_t i = 0; i < (size_t)f.stride * h; i++) {
        f.px[i] = (uint8_t)next_rand();
    }
    return f;
}

typedef struct {
    uint8_t *pixels;
    uint8_t *coverage;
} Layer;

static Layer layer_new(uint32_t w, uint32_t h, double fill)
{
    Layer l;
    l.pixels = calloc((size_t)w * 4, h);
    l.coverage = calloc(hud_surface_coverage_bytes(w, h), 1);
    const uint32_t tx_n = hud_surface_tiles(w), ty_n = hud_surface_tiles(h);
    for (uint32_t ty = 0; ty < ty_n; ty++) {
        for (uint32_t tx = 0; tx < tx_n; tx++) {
            if ((next_rand() % 1000) >= fill * 1000) {
                continue;
            }
            const uint32_t bit = ty * tx_n + tx;
            l.coverage[bit >> 3] |= (uint8_t)(1u << (bit & 7));
            for (uint32_t y = ty * 32; y < (ty + 1) * 32 && y < h; y++) {
                random_premultiplied(l.pixels + ((size_t)y * w + tx * 32) * 4, (tx + 1) * 32 <= w ? 32 : w - tx * 32, 4);
            }
        }
    }
    return l;
}

static void expected_blend(Frame *f, const Layer *l)
{
    for (uint32_t y = 0; y < f->h; y++) {
        for (uint32_t x = 0; x < f->w; x++) {
            const uint32_t bit = (y / 32) * hud_surface_tiles(f->w) + x / 32;
            if (!((l->coverage[bit >> 3] >> (bit & 7)) & 1)) {
                continue;
            }
            const uint8_t *s = l->pixels + ((size_t)y * f->w + x) * 4;
            uint8_t *d = f->px + (size_t)y * f->stride + (size_t)x * 4;
            for (int c = 0; c < 4; c++) {
                d[c] = reference(s[c], d[c], s[3]);
            }
        }
    }
}

static HudLayerFrame as_frame(const Layer *l, uint64_t gen, uint64_t published)
{
    HudLayerFrame f = { l->pixels, l->coverage, gen, published, NULL, 0 };
    return f;
}

static void covered_tiles_blend_and_the_rest_stays(HudBlendRow blend)
{
    const uint32_t sizes[][3] = { { 1920, 1080, 0 }, { 2560, 1440, 0 }, { 333, 77, 12 }, { 31, 33, 4 } };
    for (size_t i = 0; i < sizeof(sizes) / sizeof(sizes[0]); i++) {
        Frame f = frame_new(sizes[i][0], sizes[i][1], sizes[i][2]);
        Frame want = { f.w, f.h, f.stride, malloc((size_t)f.stride * f.h) };
        memcpy(want.px, f.px, (size_t)f.stride * f.h);
        Layer web = layer_new(f.w, f.h, 0.4), hud = layer_new(f.w, f.h, 0.25);
        expected_blend(&want, &web);
        expected_blend(&want, &hud);
        HudCompose c = { .blend = blend };
        CHECK(hud_compose_geometry(&c, f.w, f.h, f.stride));
        HudLayerFrame layers[2] = { as_frame(&web, 1, 4), as_frame(&hud, 2, 8) };
        hud_compose_apply(&c, f.px, layers, 2);
        CHECK(memcmp(f.px, want.px, (size_t)f.stride * f.h) == 0);
        hud_compose_free(&c);
        free(f.px);
        free(want.px);
        free(web.pixels);
        free(web.coverage);
        free(hud.pixels);
        free(hud.coverage);
    }
}

static void a_repeat_never_blends_twice_and_hiding_restores(HudBlendRow blend)
{
    Frame clean = frame_new(640, 360, 0);
    const size_t bytes = (size_t)clean.stride * clean.h;
    Layer v1 = layer_new(clean.w, clean.h, 0.3), v2 = layer_new(clean.w, clean.h, 0.3);
    Frame once = { clean.w, clean.h, clean.stride, malloc(bytes) };
    memcpy(once.px, clean.px, bytes);
    expected_blend(&once, &v1);
    Frame with_v2 = { clean.w, clean.h, clean.stride, malloc(bytes) };
    memcpy(with_v2.px, clean.px, bytes);
    expected_blend(&with_v2, &v2);

    HudCompose c = { .blend = blend };
    CHECK(hud_compose_geometry(&c, clean.w, clean.h, clean.stride));
    uint8_t *last = malloc(bytes);
    memcpy(last, clean.px, bytes);
    HudLayerFrame l1 = as_frame(&v1, 1, 5);
    hud_compose_apply(&c, last, &l1, 1);
    CHECK(memcmp(last, once.px, bytes) == 0);

    CHECK(hud_compose_same(&c, &l1, 1));
    for (int r = 0; r < 5; r++) {
        uint8_t *repeat = malloc(bytes);
        memcpy(repeat, last, bytes);
        hud_compose_restore(&c, repeat);
        CHECK(memcmp(repeat, clean.px, bytes) == 0);
        hud_compose_apply(&c, repeat, &l1, 1);
        CHECK(memcmp(repeat, once.px, bytes) == 0);
        memcpy(last, repeat, bytes);
        free(repeat);
    }

    HudLayerFrame l2 = as_frame(&v2, 1, 9);
    CHECK(!hud_compose_same(&c, &l2, 1));
    hud_compose_restore(&c, last);
    hud_compose_apply(&c, last, &l2, 1);
    CHECK(memcmp(last, with_v2.px, bytes) == 0);

    CHECK(!hud_compose_same(&c, NULL, 0));
    hud_compose_restore(&c, last);
    hud_compose_apply(&c, last, NULL, 0);
    CHECK(memcmp(last, clean.px, bytes) == 0);
    CHECK(!c.dirty);
    CHECK(hud_compose_same(&c, NULL, 0));

    HudLayerFrame restarted = as_frame(&v2, 2, 9);
    hud_compose_apply(&c, last, &l2, 1);
    CHECK(!hud_compose_same(&c, &restarted, 1));

    hud_compose_free(&c);
    free(last);
    free(clean.px);
    free(once.px);
    free(with_v2.px);
    free(v1.pixels);
    free(v1.coverage);
    free(v2.pixels);
    free(v2.coverage);
}

static void a_new_frame_size_forgets_the_saved_tiles(HudBlendRow blend)
{
    HudCompose c = { .blend = blend };
    Frame small = frame_new(320, 192, 0);
    Layer hud = layer_new(small.w, small.h, 1.0);
    HudLayerFrame l = as_frame(&hud, 1, 4);
    CHECK(hud_compose_geometry(&c, small.w, small.h, small.stride));
    hud_compose_apply(&c, small.px, &l, 1);
    CHECK(c.dirty);

    Frame big = frame_new(640, 384, 0);
    uint8_t *before = malloc((size_t)big.stride * big.h);
    memcpy(before, big.px, (size_t)big.stride * big.h);
    CHECK(hud_compose_geometry(&c, big.w, big.h, big.stride));
    CHECK(!c.dirty);
    hud_compose_restore(&c, big.px);
    CHECK(memcmp(before, big.px, (size_t)big.stride * big.h) == 0);
    CHECK(hud_compose_same(&c, NULL, 0));

    CHECK(hud_compose_geometry(&c, big.w, big.h, big.stride));
    hud_compose_forget(&c);
    CHECK(!c.dirty);
    hud_compose_free(&c);
    free(before);
    free(small.px);
    free(big.px);
    free(hud.pixels);
    free(hud.coverage);
}

int main(void)
{
    __builtin_cpu_init();
    Kernel k[] = {
        { "scalar", hud_blend_row_scalar, true },
        { "sse4.1", hud_blend_row_sse41, __builtin_cpu_supports("sse4.1") },
        { "avx2", hud_blend_row_avx2, __builtin_cpu_supports("avx2") },
    };
    const int nk = (int)(sizeof(k) / sizeof(k[0]));
    const char *need = getenv("HUD_BLEND_REQUIRE");
    for (int j = 0; j < nk; j++) {
        printf("%s: %s\n", k[j].name, k[j].available ? "tested" : "not on this CPU");
        if (need && strstr(need, k[j].name) && !k[j].available) {
            fprintf(stderr, "FAIL %s is required but this CPU lacks it\n", k[j].name);
            return 1;
        }
    }
    kernels_match_the_formula_on_every_value(k, nk);
    kernels_agree_on_random_rows_and_tails(k, nk);
    for (int j = 0; j < nk; j++) {
        if (!k[j].available) {
            continue;
        }
        covered_tiles_blend_and_the_rest_stays(k[j].fn);
        a_repeat_never_blends_twice_and_hiding_restores(k[j].fn);
        a_new_frame_size_forgets_the_saved_tiles(k[j].fn);
    }
    const char *best = "";
    hud_blend_row_best(&best);
    printf("PASS: every kernel gives the same bytes, only covered tiles change, a repeat never blends twice (dispatch picks %s)\n", best);
    return 0;
}
