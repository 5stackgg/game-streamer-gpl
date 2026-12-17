/* The GPU blend against the CPU one, byte for byte. Needs an NVIDIA GPU, so CI runs only the part without. */
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#define GST_USE_UNSTABLE_API
#include "hud-cuda.h"

static uint32_t seed = 7;
static uint32_t rnd(void)
{
    seed = seed * 1664525u + 1013904223u;
    return seed >> 8;
}

static void cover(uint8_t *coverage, uint32_t tiles, uint32_t percent)
{
    memset(coverage, 0, (tiles + 63) / 64 * 8);
    for (uint32_t i = 0; i < tiles; i++) {
        if (rnd() % 100 < percent) {
            coverage[i >> 3] |= (uint8_t)(1u << (i & 7));
        }
    }
}

static void rects_cover_each_tile_once(void)
{
    static HudCudaRect rects[HUD_CUDA_RECTS];
    uint8_t coverage[64 * 64 / 8];
    for (int round = 0; round < 400; round++) {
        const uint32_t tx = 1 + rnd() % 64, ty = 1 + rnd() % 64;
        uint8_t seen[64 * 64] = { 0 };
        cover(coverage, tx * ty, rnd() % 101);
        const int n = hud_cuda_rects(coverage, tx, ty, rects);
        assert(n <= HUD_CUDA_RECTS);
        for (int i = 0; i < n; i++) {
            assert(rects[i].x0 < rects[i].x1 && rects[i].x1 <= tx && rects[i].y0 < rects[i].y1 && rects[i].y1 <= ty);
            for (uint32_t y = rects[i].y0; y < rects[i].y1; y++) {
                for (uint32_t x = rects[i].x0; x < rects[i].x1; x++) {
                    assert(!seen[y * tx + x]);
                    seen[y * tx + x] = 1;
                }
            }
        }
        const bool whole = n == 1 && rects[0].x0 == 0 && rects[0].y0 == 0 && rects[0].x1 == tx && rects[0].y1 == ty;
        for (uint32_t i = 0; i < tx * ty; i++) {
            const bool covered = (coverage[i >> 3] >> (i & 7)) & 1;
            assert(covered ? seen[i] : whole || !seen[i]);
        }
    }
}

static void draw(uint8_t *px, const uint8_t *coverage, uint32_t w, uint32_t h)
{
    const uint32_t tx = hud_surface_tiles(w);
    for (uint32_t y = 0; y < h; y++) {
        for (uint32_t x = 0; x < w; x++) {
            uint8_t *p = px + ((size_t)y * w + x) * 4;
            if (!hud_surface_tile_covered(coverage, tx, x / 32, y / 32) || rnd() % 5 == 0) {
                memset(p, hud_surface_tile_covered(coverage, tx, x / 32, y / 32) ? 0 : 0x5A, 4);
                continue;
            }
            const uint32_t a = rnd() % 256;
            p[0] = (uint8_t)(rnd() % (a + 1));
            p[1] = (uint8_t)(rnd() % (a + 1));
            p[2] = rnd() % 50 == 0 ? 255 : (uint8_t)(rnd() % (a + 1));
            p[3] = (uint8_t)a;
        }
    }
}

static bool black_on_the_cpu(const uint8_t *p, size_t size)
{
    uint64_t lit = 0, n = 0;
    for (size_t i = 0; i + 3 < size; i += 512) {
        lit += p[i] > 16 || p[i + 1] > 16 || p[i + 2] > 16;
        n++;
    }
    return n > 0 && lit * 1000 < n;
}

static void blends_like_the_cpu(GstCudaContext *ctx, uint32_t w, uint32_t h)
{
    const char *why = "";
    HudCuda gpu;
    HudCompose cpu;
    memset(&cpu, 0, sizeof(cpu));
    cpu.blend = hud_blend_row_scalar;
    assert(hud_cuda_init(&gpu, ctx, &why));
    const size_t stride = (size_t)w * 4, size = stride * h;
    const uint32_t tiles = hud_surface_tiles(w) * hud_surface_tiles(h);
    uint8_t *game = malloc(size), *want = malloc(size), *got = malloc(size), *layer[2], *coverage[2];
    for (int i = 0; i < 2; i++) {
        layer[i] = malloc(size);
        coverage[i] = calloc((tiles + 63) / 64, 8);
    }
    CUdeviceptr out;
    size_t pitch;
    assert(gst_cuda_context_push(ctx));
    assert(CuMemAllocPitch(&out, &pitch, stride, h, 16) == CUDA_SUCCESS);
    assert(hud_compose_geometry(&cpu, w, h, (uint32_t)stride) && hud_cuda_geometry(&gpu, w, h));
    for (int round = 0; round < 12; round++) {
        const bool repeat = round % 3 == 2, dark = round == 4 || round == 7;
        const int n = round == 0 ? 0 : 1 + round % 2;
        HudLayerFrame frames[2];
        if (!repeat) {
            for (size_t i = 0; i < size; i++) {
                game[i] = dark ? (uint8_t)(rnd() % 12) : (uint8_t)rnd();
            }
            if (round == 7) {
                for (size_t i = 0; i < size; i += 512 * 300) {
                    game[i] = 200;
                }
            }
        }
        for (int i = 0; i < n; i++) {
            cover(coverage[i], tiles, round % 4 == 1 ? 100 : 45);
            draw(layer[i], coverage[i], w, h);
            frames[i] = (HudLayerFrame){ layer[i], coverage[i], (uint64_t)i + 1, (uint64_t)round + 1, layer[i], size };
        }
        memcpy(want, game, size);
        hud_compose_apply(&cpu, want, frames, n);
        CUDA_MEMCPY2D src = hud_cuda_copy(stride, h);
        src.srcMemoryType = CU_MEMORYTYPE_HOST;
        src.srcHost = game;
        src.srcPitch = stride;
        bool black = false;
        assert(hud_cuda_compose(&gpu, out, pitch, repeat ? NULL : &src, false, frames, n, (uint32_t)stride, repeat ? NULL : &black));
        hud_cuda_keep(&gpu);
        assert(hud_cuda_same(&gpu, frames, n));
        CUDA_MEMCPY2D back = hud_cuda_copy(stride, h);
        back.srcDevice = out;
        back.srcPitch = pitch;
        back.dstMemoryType = CU_MEMORYTYPE_HOST;
        back.dstHost = got;
        back.dstPitch = stride;
        assert(CuMemcpy2D(&back) == CUDA_SUCCESS);
        if (memcmp(want, got, size) != 0) {
            size_t i = 0;
            while (want[i] == got[i]) {
                i++;
            }
            fprintf(stderr, "FAIL: %ux%u round %d differs at byte %zu: cpu %u gpu %u\n", w, h, round, i, want[i], got[i]);
            exit(1);
        }
        if (!repeat && black != black_on_the_cpu(game, size)) {
            fprintf(stderr, "FAIL: %ux%u round %d: black is %d on the GPU\n", w, h, round, black);
            exit(1);
        }
    }
    CuMemFree(out);
    gst_cuda_context_pop(NULL);
    hud_cuda_free(&gpu);
    hud_compose_free(&cpu);
    for (int i = 0; i < 2; i++) {
        free(layer[i]);
        free(coverage[i]);
    }
    free(game);
    free(want);
    free(got);
    printf("  %ux%u: 12 frames, the GPU's bytes are the CPU's\n", w, h);
}

int main(int argc, char **argv)
{
    rects_cover_each_tile_once();
    gst_init(&argc, &argv);
    if (argc > 1 && strcmp(argv[1], "--gpu") == 0) {
        assert(gst_cuda_load_library());
        GstCudaContext *ctx = gst_cuda_context_new(0);
        assert(ctx);
        blends_like_the_cpu(ctx, 1920, 1080);
        blends_like_the_cpu(ctx, 2560, 1440);
        blends_like_the_cpu(ctx, 1366, 768);
        blends_like_the_cpu(ctx, 97, 65);
        gst_object_unref(ctx);
    }
    printf("hud-cuda: ok\n");
    return 0;
}
