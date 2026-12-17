#pragma once
#include <dlfcn.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include <gst/gst.h>
#include <gst/cuda/gstcuda.h>

#include "hud-blend.h"

/* Blends the HUD's layers into a frame on the GPU, with the same bytes as hud-blend.h. */

#define HUD_CUDA_PINS 8
#define HUD_CUDA_RECTS 256
#define HUD_CUDA_BLACK_STEP 512u
#define HUD_CUDA_BLACK_BLOCK 256u
// The legacy default stream: our writes wait for the converter's and encoder's queued work on the pool's buffers.
#define HUD_CUDA_STREAM ((CUstream)0)

static const char HUD_CUDA_SOURCE[] =
"extern \"C\" __global__ void hud_blend(unsigned char *dst, unsigned long long dst_pitch,\n"
"    const unsigned char *src, unsigned long long src_pitch, const unsigned char *coverage,\n"
"    int tiles_x, int width, int height)\n"
"{\n"
"    const int bit = blockIdx.y * tiles_x + blockIdx.x;\n"
"    const int x = blockIdx.x * 32 + threadIdx.x, y = blockIdx.y * 32 + threadIdx.y;\n"
"    if (!((coverage[bit >> 3] >> (bit & 7)) & 1) || x >= width || y >= height) return;\n"
"    const uchar4 s = *(const uchar4 *)(src + y * src_pitch + x * 4);\n"
"    if (!(s.x | s.y | s.z | s.w)) return;\n"
"    uchar4 *p = (uchar4 *)(dst + y * dst_pitch + x * 4);\n"
"    const uchar4 d = *p;\n"
"    const unsigned int inv = 255 - s.w;\n"
"    const unsigned int a = d.x * inv + 128, b = d.y * inv + 128, c = d.z * inv + 128, e = d.w * inv + 128;\n"
"    *p = make_uchar4(min(255u, s.x + ((a + (a >> 8)) >> 8)), min(255u, s.y + ((b + (b >> 8)) >> 8)),\n"
"                     min(255u, s.z + ((c + (c >> 8)) >> 8)), min(255u, s.w + ((e + (e >> 8)) >> 8)));\n"
"}\n"
"extern \"C\" __global__ void count_lit(const unsigned char *src, unsigned long long src_pitch,\n"
"    unsigned int stride, unsigned int row_bytes, unsigned int samples, unsigned int *lit)\n"
"{\n"
"    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
"    if (i >= samples) return;\n"
"    const unsigned long long at = i * 512ull;\n"
"    const unsigned int row = at % stride;\n"
"    if (row + 4 > row_bytes) return;\n"
"    const unsigned char *p = src + (at / stride) * src_pitch + row;\n"
"    if (p[0] > 16 || p[1] > 16 || p[2] > 16) atomicAdd(lit, 1);\n"
"}\n";

typedef struct {
    CUdeviceptr pixels;
    size_t pitch;
    CUdeviceptr coverage;
    uint64_t gen;
    uint64_t published;
} HudCudaLayer;

typedef struct {
    int n;
    uint64_t gen[HUD_SURFACE_LAYERS];
    uint64_t published[HUD_SURFACE_LAYERS];
} HudCudaShown;

typedef struct {
    GstCudaContext *ctx;
    CUmodule module;
    CUfunction blend;
    CUfunction count_lit;
    CUdeviceptr lit;
    uint32_t *lit_host;
    uint32_t width;
    uint32_t height;
    uint32_t tiles_x;
    uint32_t tiles_y;
    CUdeviceptr clean[2];
    size_t clean_pitch[2];
    int clean_now;
    bool clean_valid;
    bool fresh;
    HudCudaLayer layers[HUD_SURFACE_LAYERS];
    HudCudaShown shown;
    HudCudaShown next;
    uint8_t *pins[HUD_CUDA_PINS];
    CUresult (*host_register)(void *p, size_t bytes, unsigned int flags);
    CUresult (*host_unregister)(void *p);
} HudCuda;

typedef struct {
    uint32_t x0, x1, y0, y1;
} HudCudaRect;

static inline CUDA_MEMCPY2D hud_cuda_copy(size_t width_bytes, size_t height)
{
    CUDA_MEMCPY2D c;
    memset(&c, 0, sizeof(c));
    c.srcMemoryType = CU_MEMORYTYPE_DEVICE;
    c.dstMemoryType = CU_MEMORYTYPE_DEVICE;
    c.WidthInBytes = width_bytes;
    c.Height = height;
    return c;
}

static inline void hud_cuda_drop_buffers(HudCuda *h)
{
    for (int i = 0; i < 2; i++) {
        if (h->clean[i]) {
            CuMemFree(h->clean[i]);
        }
        h->clean[i] = 0;
    }
    for (uint32_t i = 0; i < HUD_SURFACE_LAYERS; i++) {
        if (h->layers[i].pixels) {
            CuMemFree(h->layers[i].pixels);
        }
        if (h->layers[i].coverage) {
            CuMemFree(h->layers[i].coverage);
        }
    }
    memset(h->layers, 0, sizeof(h->layers));
    h->width = h->height = 0;
    h->clean_valid = false;
}

static inline void hud_cuda_forget(HudCuda *h)
{
    h->clean_valid = false;
    memset(&h->shown, 0, sizeof(h->shown));
}

static inline void hud_cuda_free(HudCuda *h)
{
    if (!h->ctx) {
        return;
    }
    if (gst_cuda_context_push(h->ctx)) {
        for (int i = 0; i < HUD_CUDA_PINS; i++) {
            if (h->pins[i]) {
                h->host_unregister(h->pins[i]);
            }
        }
        hud_cuda_drop_buffers(h);
        if (h->lit) {
            CuMemFree(h->lit);
        }
        if (h->lit_host) {
            CuMemFreeHost(h->lit_host);
        }
        if (h->module) {
            CuModuleUnload(h->module);
        }
        gst_cuda_context_pop(NULL);
    }
    gst_object_unref(h->ctx);
    memset(h, 0, sizeof(*h));
}

static inline bool hud_cuda_init(HudCuda *h, GstCudaContext *ctx, const char **why)
{
    memset(h, 0, sizeof(*h));
    char *ptx = gst_cuda_nvrtc_compile(HUD_CUDA_SOURCE);
    if (!ptx) {
        *why = "its GPU code did not compile";
        return false;
    }
    if (!gst_cuda_context_push(ctx)) {
        g_free(ptx);
        *why = "no CUDA context";
        return false;
    }
    h->ctx = gst_object_ref(ctx);
    const bool ok = CuModuleLoadData(&h->module, ptx) == CUDA_SUCCESS
                    && CuModuleGetFunction(&h->blend, h->module, "hud_blend") == CUDA_SUCCESS
                    && CuModuleGetFunction(&h->count_lit, h->module, "count_lit") == CUDA_SUCCESS
                    && CuMemAlloc(&h->lit, sizeof(uint32_t)) == CUDA_SUCCESS
                    && CuMemAllocHost((void **)&h->lit_host, 2 * sizeof(uint32_t)) == CUDA_SUCCESS;
    gst_cuda_context_pop(NULL);
    g_free(ptx);
    if (!ok) {
        *why = "its GPU code did not load";
        hud_cuda_free(h);
        return false;
    }
    void *lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (lib) {
        *(void **)&h->host_register = dlsym(lib, "cuMemHostRegister_v2");
        *(void **)&h->host_unregister = dlsym(lib, "cuMemHostUnregister");
    }
    return true;
}

static inline bool hud_cuda_geometry(HudCuda *h, uint32_t width, uint32_t height)
{
    if (h->clean[0] && h->width == width && h->height == height) {
        return true;
    }
    hud_cuda_drop_buffers(h);
    hud_cuda_forget(h);
    for (int i = 0; i < 2; i++) {
        if (CuMemAllocPitch(&h->clean[i], &h->clean_pitch[i], (size_t)width * 4, height, 16) != CUDA_SUCCESS) {
            h->clean[i] = 0;
            hud_cuda_drop_buffers(h);
            return false;
        }
    }
    h->width = width;
    h->height = height;
    h->tiles_x = hud_surface_tiles(width);
    h->tiles_y = hud_surface_tiles(height);
    return true;
}

/* A layer's memory goes to the GPU without the CPU only while it is pinned. */
static inline void hud_cuda_pin(HudCuda *h, uint8_t *base, size_t len)
{
    int at = -1;
    if (!h->host_register || !h->host_unregister) {
        return;
    }
    for (int i = 0; i < HUD_CUDA_PINS; i++) {
        if (h->pins[i] == base) {
            return;
        }
        if (!h->pins[i] && at < 0) {
            at = i;
        }
    }
    if (at >= 0 && h->host_register(base, len, 0) == CUDA_SUCCESS) {
        h->pins[at] = base;
    }
}

static inline void hud_cuda_unpin(HudCuda *h, const uint8_t *base)
{
    for (int i = 0; i < HUD_CUDA_PINS; i++) {
        if (h->pins[i] == base && base && gst_cuda_context_push(h->ctx)) {
            h->host_unregister(h->pins[i]);
            h->pins[i] = NULL;
            gst_cuda_context_pop(NULL);
        }
    }
}

/* The covered tiles as few rectangles: runs in a row of tiles, joined with the same run above. */
static inline int hud_cuda_rects(const uint8_t *coverage, uint32_t tiles_x, uint32_t tiles_y, HudCudaRect *out)
{
    int n = 0;
    for (uint32_t ty = 0; ty < tiles_y; ty++) {
        uint32_t tx = 0;
        while (tx < tiles_x) {
            if (!hud_surface_tile_covered(coverage, tiles_x, tx, ty)) {
                tx++;
                continue;
            }
            const uint32_t x0 = tx;
            while (tx < tiles_x && hud_surface_tile_covered(coverage, tiles_x, tx, ty)) {
                tx++;
            }
            int i = n - 1;
            while (i >= 0 && !(out[i].y1 == ty && out[i].x0 == x0 && out[i].x1 == tx)) {
                i--;
            }
            if (i >= 0) {
                out[i].y1 = ty + 1;
            } else if (n == HUD_CUDA_RECTS) {
                out[0] = (HudCudaRect){ 0, tiles_x, 0, tiles_y };
                return 1;
            } else {
                out[n++] = (HudCudaRect){ x0, tx, ty, ty + 1 };
            }
        }
    }
    return n;
}

static inline bool hud_cuda_upload(HudCuda *h, HudCudaLayer *l, const HudLayerFrame *f)
{
    const size_t stride = (size_t)h->width * 4;
    const uint32_t coverage_bytes = hud_surface_coverage_bytes(h->width, h->height);
    if (l->pixels && l->gen == f->gen && l->published == f->published) {
        return true;
    }
    l->gen = l->published = 0;
    if (!l->pixels && CuMemAllocPitch(&l->pixels, &l->pitch, stride, h->height, 16) != CUDA_SUCCESS) {
        l->pixels = 0;
        return false;
    }
    if (!l->coverage && CuMemAlloc(&l->coverage, coverage_bytes) != CUDA_SUCCESS) {
        l->coverage = 0;
        return false;
    }
    hud_cuda_pin(h, f->base, f->len);
    CUDA_MEMCPY2D c = hud_cuda_copy(coverage_bytes, 1);
    c.srcMemoryType = CU_MEMORYTYPE_HOST;
    c.srcHost = f->coverage;
    c.srcPitch = coverage_bytes;
    c.dstDevice = l->coverage;
    c.dstPitch = coverage_bytes;
    if (CuMemcpy2DAsync(&c, HUD_CUDA_STREAM) != CUDA_SUCCESS) {
        return false;
    }
    HudCudaRect rects[HUD_CUDA_RECTS];
    const int n = hud_cuda_rects(f->coverage, h->tiles_x, h->tiles_y, rects);
    for (int i = 0; i < n; i++) {
        const size_t x0 = (size_t)rects[i].x0 * HUD_SURFACE_TILE, y0 = (size_t)rects[i].y0 * HUD_SURFACE_TILE;
        const size_t x1 = MIN((size_t)rects[i].x1 * HUD_SURFACE_TILE, h->width);
        const size_t y1 = MIN((size_t)rects[i].y1 * HUD_SURFACE_TILE, h->height);
        c = hud_cuda_copy((x1 - x0) * 4, y1 - y0);
        c.srcMemoryType = CU_MEMORYTYPE_HOST;
        c.srcHost = f->pixels + y0 * stride + x0 * 4;
        c.srcPitch = stride;
        c.dstDevice = l->pixels + y0 * l->pitch + x0 * 4;
        c.dstPitch = l->pitch;
        if (CuMemcpy2DAsync(&c, HUD_CUDA_STREAM) != CUDA_SUCCESS) {
            return false;
        }
    }
    l->gen = f->gen;
    l->published = f->published;
    return true;
}

static inline bool hud_cuda_blend_layer(HudCuda *h, CUdeviceptr dst, size_t dst_pitch, const HudCudaLayer *l)
{
    unsigned long long dp = dst_pitch, sp = l->pitch;
    CUdeviceptr src = l->pixels, coverage = l->coverage;
    int tiles_x = (int)h->tiles_x, width = (int)h->width, height = (int)h->height;
    void *args[] = { &dst, &dp, &src, &sp, &coverage, &tiles_x, &width, &height };
    return CuLaunchKernel(h->blend, h->tiles_x, h->tiles_y, 1, HUD_SURFACE_TILE, HUD_SURFACE_TILE, 1, 0, HUD_CUDA_STREAM, args, NULL) == CUDA_SUCCESS;
}

static inline uint32_t hud_cuda_black_samples(uint32_t stride, uint32_t height)
{
    const uint64_t size = (uint64_t)stride * height;
    return size < 4 ? 0 : (uint32_t)((size - 4) / HUD_CUDA_BLACK_STEP + 1);
}

static inline bool hud_cuda_count_lit(HudCuda *h, CUdeviceptr src, size_t src_pitch, uint32_t stride)
{
    unsigned long long sp = src_pitch;
    unsigned int samples = hud_cuda_black_samples(stride, h->height), row_bytes = h->width * 4;
    CUdeviceptr lit = h->lit;
    void *args[] = { &src, &sp, &stride, &row_bytes, &samples, &lit };
    h->lit_host[1] = 0;
    CUDA_MEMCPY2D zero = hud_cuda_copy(sizeof(uint32_t), 1), back = zero;
    zero.srcMemoryType = CU_MEMORYTYPE_HOST;
    zero.srcHost = &h->lit_host[1];
    zero.dstDevice = h->lit;
    back.srcDevice = h->lit;
    back.dstMemoryType = CU_MEMORYTYPE_HOST;
    back.dstHost = &h->lit_host[0];
    return CuMemcpy2DAsync(&zero, HUD_CUDA_STREAM) == CUDA_SUCCESS
           && CuLaunchKernel(h->count_lit, (samples + HUD_CUDA_BLACK_BLOCK - 1) / HUD_CUDA_BLACK_BLOCK, 1, 1, HUD_CUDA_BLACK_BLOCK, 1, 1, 0, HUD_CUDA_STREAM, args, NULL) == CUDA_SUCCESS
           && CuMemcpy2DAsync(&back, HUD_CUDA_STREAM) == CUDA_SUCCESS;
}

static inline bool hud_cuda_same(const HudCuda *h, const HudLayerFrame *layers, int n)
{
    if (h->shown.n != n) {
        return false;
    }
    for (int i = 0; i < n; i++) {
        if (h->shown.gen[i] != layers[i].gen || h->shown.published[i] != layers[i].published) {
            return false;
        }
    }
    return true;
}

/* Writes a picture of cs2's with the layers into dst and waits for the GPU: what cs2 shares in
 * `fresh` (a copy without a destination, `rows` rows), or the last kept one without it. */
static inline bool hud_cuda_compose(HudCuda *h, CUdeviceptr dst, size_t dst_pitch, const CUDA_MEMCPY2D *fresh, bool flip,
                                    const HudLayerFrame *layers, int n, uint32_t stride, bool *black)
{
    bool ok = true;
    const int to = 1 - h->clean_now;
    CUDA_MEMCPY2D c = hud_cuda_copy((size_t)h->width * 4, h->height);
    if (fresh) {
        c = *fresh;
        c.dstMemoryType = CU_MEMORYTYPE_DEVICE;
        c.dstDevice = h->clean[to];
        c.dstPitch = h->clean_pitch[to];
        if (flip) {
            const CUDA_MEMCPY2D whole = c;
            c.Height = 1;
            for (uint32_t y = 0; y < h->height && ok; y++) {
                const size_t row = (size_t)(h->height - 1 - y) * whole.srcPitch;
                c.srcDevice = whole.srcDevice + row;
                c.srcHost = whole.srcHost ? (const uint8_t *)whole.srcHost + row : NULL;
                c.dstDevice = whole.dstDevice + (size_t)y * whole.dstPitch;
                ok = CuMemcpy2DAsync(&c, HUD_CUDA_STREAM) == CUDA_SUCCESS;
            }
        } else {
            ok = CuMemcpy2DAsync(&c, HUD_CUDA_STREAM) == CUDA_SUCCESS;
        }
    }
    const int from = fresh ? to : h->clean_now;
    c = hud_cuda_copy((size_t)h->width * 4, h->height);
    c.srcDevice = h->clean[from];
    c.srcPitch = h->clean_pitch[from];
    c.dstDevice = dst;
    c.dstPitch = dst_pitch;
    ok = ok && CuMemcpy2DAsync(&c, HUD_CUDA_STREAM) == CUDA_SUCCESS;
    if (black) {
        ok = ok && hud_cuda_count_lit(h, h->clean[from], h->clean_pitch[from], stride);
    }
    for (int i = 0; i < n && ok; i++) {
        ok = hud_cuda_upload(h, &h->layers[i], &layers[i]) && hud_cuda_blend_layer(h, dst, dst_pitch, &h->layers[i]);
    }
    ok = CuStreamSynchronize(HUD_CUDA_STREAM) == CUDA_SUCCESS && ok;
    if (black) {
        const uint32_t samples = hud_cuda_black_samples(stride, h->height);
        *black = ok && samples > 0 && (uint64_t)h->lit_host[0] * 1000 < samples;
    }
    h->fresh = fresh != NULL;
    h->next.n = n;
    for (int i = 0; i < n; i++) {
        h->next.gen[i] = layers[i].gen;
        h->next.published[i] = layers[i].published;
    }
    return ok;
}

/* The composed picture is the one on air: repeats start from it. */
static inline void hud_cuda_keep(HudCuda *h)
{
    if (h->fresh) {
        h->clean_now = 1 - h->clean_now;
        h->clean_valid = true;
    }
    h->shown = h->next;
}
