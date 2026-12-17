// vkcapture-consumer — consume the obs-vkcapture Vulkan layer and encode to mp4.
//
// Captures cs2's frames inside its Vulkan present instead of reading them back
// through the X server (which serialized with cs2's render and stalled it). The
// obs-vkcapture LAYER (loaded into cs2 via OBS_VKCAPTURE=1) hooks
// vkQueuePresentKHR, copies the swapchain image into a shared host-visible dmabuf,
// and offers it over a unix socket. This program binds that socket, mmaps the
// shared image, and feeds frames into our GStreamer NVENC pipeline — nothing
// touches the X server, so it can't stall cs2's render.
// On AMD that pipeline encodes with VA-API instead, always from the host map.
//
// PROTOCOL (vendored in capture.h, from nowrep/obs-vkcapture, GPLv2):
//   - We are the SERVER: bind abstract socket "\0/com/obsproject/vkcapture",
//     listen()/accept4(). The layer is the client and retries connect() every 1s,
//     so starting this consumer per-segment (after cs2 is up) is fine.
//   - On connect the layer sends capture_client_data{exe}; we reply with
//     capture_control_data{capturing=1, linear, map_host} to make it start.
//   - It then sends capture_texture_data{w,h,fourcc,strides,offsets,flip} + the
//     dmabuf fd via SCM_RIGHTS, ONCE per swapchain (not per frame). We mmap it and
//     sample asynchronously on a fps timer.
//
// USAGE:
//   vkcapture-consumer '<gstreamer pipeline with appsrc name=vksrc>'
//     Feeds cs2 frames into the appsrc named "vksrc"; finalizes the mp4 on SIGINT
//     (clean whole-pipeline EOS — same contract as stop_clip_capture).
//   VKCAP_TEST=1 vkcapture-consumer
//     Debug: no encode — logs each frame's geometry (fourcc/modifier/nfd), dumps
//     one raw frame to $VKCAP_TEST_DUMP (default /tmp/vkcap-frame.raw), and exits
//     after VKCAP_TEST_SECS (default 15s). Run with cs2 up under OBS_VKCAPTURE=1.

#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdarg.h>
#include <stddef.h>
#include <string.h>
#include <errno.h>
#include <unistd.h>
#include <signal.h>
#include <fcntl.h>
#include <stdbool.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/mman.h>
#include <sys/eventfd.h>
#include <sys/syscall.h>
#include <poll.h>
#include <stdint.h>
#include <immintrin.h>   // MOVNTDQA streaming loads for write-combined GPU memory
#include <glib.h>
#include <glib-unix.h>
#include <gst/gst.h>
#include <gst/app/gstappsrc.h>
#include <gst/video/video.h>             // GstVideoFrame — map the CUDA buffers' planes
#define GST_USE_UNSTABLE_API               // gst-cuda is "unstable"; we use a small, long-lived subset
#include <gst/cuda/gstcuda.h>              // zero-copy: CUDA context, buffer pool, CuMemcpy2DAsync
#include <dlfcn.h>

#include "capture.h"
#include "flow-diag.h"
#include "srt-diag.h"
#include "eos-drain.h"
#include "hud-surface.h"
#include "hud-blend.h"
#include "hud-layers.h"
#include "hud-cuda.h"
#include "idle-fill.h"

static const char SOCK_NAME[] = "/com/obsproject/vkcapture";

// CUDA external-memory import (the cuda.h ABI, unchanged since CUDA 10). gst-cuda
// doesn't export these and the image carries no CUDA SDK, so they're resolved from
// libcuda at runtime (cuda_init).
typedef struct CUextMemory_st *CUexternalMemory;
typedef struct {
    int type;                                   // CUexternalMemoryHandleType
    union {
        int fd;
        struct { void *handle; const void *name; } win32;
        const void *nvSciBufObject;
    } handle;
    unsigned long long size;
    unsigned int flags;
    unsigned int reserved[16];
} CudaExtMemHandleDesc;                         // CUDA_EXTERNAL_MEMORY_HANDLE_DESC
typedef struct {
    unsigned long long offset;
    unsigned long long size;
    unsigned int flags;
    unsigned int reserved[16];
} CudaExtMemBufferDesc;                         // CUDA_EXTERNAL_MEMORY_BUFFER_DESC
#define CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD 1
#define CUDA_EXTERNAL_MEMORY_DEDICATED           0x1
#define CU_CTX_SCHED_BLOCKING_SYNC               0x4
static struct {
    CUresult (*import)(CUexternalMemory *mem, const CudaExtMemHandleDesc *desc);
    CUresult (*map_buffer)(CUdeviceptr *ptr, CUexternalMemory mem, const CudaExtMemBufferDesc *desc);
    CUresult (*destroy)(CUexternalMemory mem);
} cu_ext;

// ---- runtime state --------------------------------------------------------
struct state {
    GMainLoop *loop;
    int        listen_fd;
    int        client_fd;        // the connected layer, or -1
    guint      listen_src;
    guint      client_src;
    guint      tick_src;         // fps sampling timer

    bool       test_mode;
    int        test_frames_left;
    const char *test_dump_path;

    // current shared frame geometry (from the latest capture_texture_data)
    bool       have_frame;
    int        width, height;
    uint32_t   fourcc;
    uint64_t   modifier;
    int        strides[4];
    int        offsets[4];
    int        nfd;
    int        fds[4];           // dmabuf fds we own (close on replace/exit)
    bool       flip;

    // mmap of fds[0] (the host-visible shared image)
    void      *map_ptr;
    size_t     map_len;

    // Zero-copy (VKCAP_ZEROCOPY=1, needs the CUDA encode chain): the layer exports
    // the shared image as an OPAQUE_FD that CUDA imports, and each frame is one
    // GPU-to-GPU copy into a pooled CUDA buffer pushed as memory:CUDAMemory — it
    // never crosses PCIe or touches the CPU. When the import isn't possible (old
    // layer, a driver that can't export it, the import fails) we ask for the
    // host-mapped image instead and upload each frame from it: same caps, just the
    // old copy cost. Off (default): the host-mapped wc_copy path below.
    // On AMD the host map is the only path: live exports VKCAP_ZEROCOPY=0, clips set
    // it to 0 on AMD whatever CLIP_ZEROCOPY says, and a non-zero value from elsewhere
    // finds no CUDA there, so cuda_init fails and the consumer keeps the host map.
    bool        zerocopy;          // output CUDA memory (appsrc caps memory:CUDAMemory)
    bool        cuda_import;       // ask for / use the OPAQUE_FD import (else host map + upload)
    GstCudaContext *cuda_ctx;
    CUcontext       cuda_own_ctx;
    const char     *cuda_off_path;   // VKCAP_ZEROCOPY_OFF_FILE: made when the GPU path can't go on
    int             cuda_failed;     // frames in a row the GPU didn't give
    HudCuda         hud_cuda;
    uint8_t        *cuda_stage;      // pinned copy of a host-mapped image, read with streaming loads
    size_t          cuda_stage_len;
    GstBufferPool  *cuda_pool;
    GstVideoInfo    cuda_info;
    CUexternalMemory cuda_ext;
    CUdeviceptr     cuda_src;      // the imported shared image; 0 when not imported

    // gstreamer
    GstElement *pipeline;
    GstAppSrc  *appsrc;
    VkcapFlowDiag *flow_diag;    // VKCAP_PIPELINE_DIAG=1: metadata counters only
    guint       flow_diag_src;
    VkcapSrtDiag *srt_diag;
    bool        caps_set;
    bool        playing;         // pipeline moved to PLAYING (on first frame)
    int         fps;
    guint64     frame_no;
    GstBuffer  *last_buf;        // last good frame, repeated while the layer is
                                 // gone (cs2 swapchain rebuild on seek) so the
                                 // stream holds instead of dying
    bool        hold_black;      // VKCAP_BLACK_HOLD: repeat last frame over a demo-
                                 // seek reload's black frame instead of flashing black
    int         black_held;      // consecutive black frames held (capped)

    // present-lock: an eventfd we hand the (patched) layer via SCM_RIGHTS; it
    // pokes it on every vkQueuePresentKHR, so we push exactly one frame per
    // present with deterministic CFR PTS. Until the first poke we stay on the fps
    // timer (works with any/unpatched layer), then disarm it.
    int         present_efd;
    guint       present_src;
    bool        present_locked;   // engaged: presents drive the push, timer off
    guint64     present_signals;  // VKCAP_DEBUG: total presents (grid slots) seen
    guint64     dbg_wakeups;      // VKCAP_DEBUG: present wakeups since the last tick
    gint64      dbg_read_us_sum;  // VKCAP_DEBUG: wakeup -> frame pushed, summed / max per tick
    gint64      dbg_read_us_max;
    // Fixed-timestep capture (VKCAP_FRAME_PTS=1, clips only): cs2 runs with
    // host_framerate = fps, so every present is exactly 1/fps of game time. Stamp
    // present N at base + N/fps instead of its wall-clock arrival, so a render spike
    // or catch-up burst never turns into a videorate dup/drop. VKCAP_PACE_FPS asks
    // the (patched) layer to hold presents to that exact rate so game time tracks
    // wall-clock (and the live pulsesrc audio) as closely as possible. Frame-count
    // PTS only engages (fixed_ts) once the layer echoes that pacing back — without
    // it presents run at cs2's own rate and counting them would change the speed.
    bool        frame_pts;
    int         pace_fps;
    bool        pace_skip;        // VKCAP_PACE_SKIP: grid pacing — late frames skip slots, game time untouched
    bool        fixed_ts;         // engaged: layer confirmed pacing, frame-count PTS
    GstClockTime pts_base;        // running time of present 0 (moves on a re-anchor)
    GstClockTime pts_first;       // PTS of the first stamped frame
    GstClockTime pts_last;        // PTS of the latest stamped frame
    GstClockTime pts_first_rt;    // running time of the first stamped frame
    GstClockTime pts_last_rt;     // running time of the latest stamped frame
    guint64     pts_frames;       // presents stamped so far (game steps)
    guint64     pts_reanchors;    // times the stamps were pulled back to the clock
    GstClockTimeDiff grid_lag_min; // grid pacing: smallest clock - PTS this window
    guint       grid_lag_frames;  // frames into the current window
    guint64     grid_reanchors;   // times the stamps were put back on the clock
    GstClockTimeDiff grid_slew;   // lead still to take out (negative), a little per frame
    const char *timing_path;      // VKCAP_TIMING_FILE: video vs wall span, written at exit
    // Frame handoff (VKCAP_FRAME_ACK=1): the layer pokes only once the
    // frame's GPU copy has landed in the shared image, and doesn't overwrite it with
    // the next copy until we report the read done on ack_fd (a SEQPACKET socketpair;
    // the peer end goes to the layer). Without it the poke raced the copy, so a read
    // got the previous frame or a torn one.
    bool        frame_ack;
    int         ack_fd;           // our end: we send the running count of presents read
    int         ack_peer;         // the layer's end, passed via SCM_RIGHTS
    bool        handoff;          // engaged: the layer echoed frame_ack
    guint64     ack_count;        // presents read since the fds were (re)sent
    guint64     dbg_last;         // VKCAP_DEBUG: present_signals at last debug tick
    bool        debug;

    // optional HUD-overlay toggle (composite mode): poll VKCAP_HUD_CTL and
    // set the compositor's HUD pad alpha, so the operator can hide/show the
    // overlay without unmapping the grabbed window (which would break the
    // ximagesrc xid grab). NULL pad => feature inactive.
    GstPad     *hud_pad;
    char       *hud_ctl_path;
    int         hud_visible;      // last applied (1 visible / 0 hidden)

    // VKCAP_READY_FILE: touched the instant the shared texture is mapped, i.e. the
    // consumer is ARMED and one gate-open away from recording. The caller starts the
    // demo playing only once this exists — the layer retries connect() on a 1s
    // cadence, so a fresh consumer can be several hundred ms from recording anything,
    // and anything played before then is simply not in the mp4.
    char       *ready_path;
    bool        ready_signalled;
    bool        pushed_first;

    // VKCAP_START_FILE: when set, an armed consumer holds the pipeline in READY —
    // discarding cs2's frames — until this file appears. The clip renderer opens the
    // gate once the demo is confirmed MOVING, so the mp4 doesn't open on the held
    // paused frame. Unset => arm and record immediately (old behaviour).
    char       *start_path;
    bool        started;
    gint64      armed_us;         // g_get_monotonic_time() when we armed
    int         start_timeout_ms; // open the gate anyway after this (0 = never)

    EosDrain    eos;              // SIGINT drain, see eos-drain.h

    const char *hud_socket;
    bool        hud_on;
    bool        hud_format_warned;
    HudLayers   hud;
    HudCompose  hud_comp;
    GstBufferPool *frame_pool;
    gsize       frame_pool_size;
    guint64     ack_pending;
    bool        idle_fill;
    IdleFill    idle;
    guint       idle_src;
    guint64     idle_fills;
    int         layer_pidfd;
    pid_t       layer_pid;
    bool        layer_exited;
    gint64      silent_logged_us;
    const char *snap_path;
    bool        snap_armed;
    gint        snap_busy;
};

static struct state st = { .listen_fd = -1, .client_fd = -1, .present_efd = -1, .layer_pidfd = -1 };

// ---- fourcc -> GStreamer format ------------------------------------------
// DRM fourccs are little-endian byte order in memory; map to the matching gst
// raw format. CS2's swapchain is almost certainly XRGB/ARGB8888 (BGRx/BGRA).
// Alpha is mapped to the opaque (x) sibling on purpose: cs2 drives the swapchain
// alpha to 0 during a flashbang, so honoring it makes `compositor background=black`
// paint the whole frame black on every flash (OBS's "Allow Transparency = OFF").
static const char *fourcc_to_gst(uint32_t f)
{
    switch (f) {
    case DRM_FORMAT_XRGB8888:
    case DRM_FORMAT_ARGB8888: return "BGRx";
    case DRM_FORMAT_XBGR8888:
    case DRM_FORMAT_ABGR8888: return "RGBx";
    default:                  return NULL;
    }
}

static void fourcc_str(uint32_t f, char out[5])
{
    out[0] = (char)(f & 0xff);
    out[1] = (char)((f >> 8) & 0xff);
    out[2] = (char)((f >> 16) & 0xff);
    out[3] = (char)((f >> 24) & 0xff);
    out[4] = '\0';
}

static void log_msg(const char *fmt, ...)
{
    va_list ap; va_start(ap, fmt);
    fprintf(stderr, "[vkcap] ");
    vfprintf(stderr, fmt, ap);
    fprintf(stderr, "\n");
    va_end(ap);
    fflush(stderr);
}

// ---- frame buffer teardown -----------------------------------------------
static void release_cuda_import(void)
{
    if (!st.cuda_ext) return;
    gst_cuda_context_push(st.cuda_ctx);
    if (st.cuda_src) CuMemFree(st.cuda_src);
    cu_ext.destroy(st.cuda_ext);
    gst_cuda_context_pop(NULL);
    st.cuda_ext = NULL;
    st.cuda_src = 0;
}

static void release_frame(void)
{
    release_cuda_import();
    if (st.map_ptr) { munmap(st.map_ptr, st.map_len); st.map_ptr = NULL; st.map_len = 0; }
    for (int i = 0; i < st.nfd; i++) {
        if (st.fds[i] >= 0) { close(st.fds[i]); st.fds[i] = -1; }
    }
    st.nfd = 0;
    st.have_frame = false;
}

// Reject bogus geometry off the wire before it feeds size math / memcpy, so a
// garbage frame can't overflow an allocation or read out of bounds.
#define VKCAP_MAX_DIM   16384
#define VKCAP_MAX_BYTES (256u * 1024 * 1024)
static bool geometry_ok(const struct capture_texture_data *td, int nfd)
{
    if (nfd < 1) return false;
    if (td->width  <= 0 || td->width  > VKCAP_MAX_DIM) return false;
    if (td->height <= 0 || td->height > VKCAP_MAX_DIM) return false;
    if (td->strides[0] < td->width * 4 || td->offsets[0] < 0) return false;
    int64_t bytes = (int64_t)td->strides[0] * td->height + td->offsets[0];
    return bytes > 0 && bytes <= VKCAP_MAX_BYTES;
}

// ---- control: tell the layer to start producing --------------------------
// Default: request a LINEAR, host-visible, no-modifier dmabuf so we can mmap +
// memcpy it with the CPU. Zero-copy import (st.cuda_import): request map_host=0 and
// an OPAQUE_FD export, so the shared image stays DEVICE-LOCAL and CUDA imports it.
// Still LINEAR + no modifiers, so it maps as a plain pitched buffer. (device_uuid
// left zero — single GPU; the layer allocates on its own device.)
// On AMD this always sends the default request (map_host=1, want_opaque_fd=0), and
// device_uuid stays zero until the VA DMA_DRM import lands; that needs a GStreamer
// with MR 12260, which the image's 1.24.2 lacks.
static void send_control(int fd, bool capturing)
{
    struct capture_control_data c = {0};
    c.capturing    = capturing ? 1 : 0;
    c.no_modifiers = 1;
    c.linear       = 1;
    c.map_host       = (st.zerocopy && st.cuda_import) ? 0 : 1;
    c.want_opaque_fd = (st.zerocopy && st.cuda_import) ? 1 : 0;

    // Ask the layer to poke us per present, handing it our eventfd via SCM_RIGHTS.
    // A patched layer reads want_present_signal + the fd; an unpatched layer treats
    // both as padding and ignores them — we stay on the fps timer (graceful).
    if (capturing && st.present_efd >= 0)
        c.want_present_signal = 1;
    // Unpatched/older layers treat this as padding too: no pacing, cs2's own fps_max.
    if (capturing && st.pace_fps > 0 && st.pace_fps <= 255) {
        c.pace_fps = (uint8_t)st.pace_fps;
        c.pace_skip = st.pace_skip ? 1 : 0;
    }
    // Frame handoff: every read is synchronous (the CPU copy, or the CUDA copy we wait
    // on), so acking after push_one_frame really means "done with the image". A layer
    // without handoff takes just the first fd (the kernel drops the second).
    if (c.want_present_signal && st.frame_ack && st.ack_peer >= 0)
        c.want_frame_ack = 1;

    struct iovec io = { .iov_base = &c, .iov_len = sizeof(c) };
    struct msghdr msg = {0};
    msg.msg_iov = &io;
    msg.msg_iovlen = 1;
    char cmsg_buf[CMSG_SPACE(sizeof(int) * 2)];
    if (c.want_present_signal) {
        const int nfds = c.want_frame_ack ? 2 : 1;
        const int fds[2] = { st.present_efd, st.ack_peer };
        msg.msg_control = cmsg_buf;
        msg.msg_controllen = sizeof(cmsg_buf);
        struct cmsghdr *cm = CMSG_FIRSTHDR(&msg);
        cm->cmsg_level = SOL_SOCKET;
        cm->cmsg_type  = SCM_RIGHTS;
        cm->cmsg_len   = CMSG_LEN(sizeof(int) * nfds);
        memcpy(CMSG_DATA(cm), fds, sizeof(int) * nfds);
        msg.msg_controllen = cm->cmsg_len;
        // The layer restarts its poke count with these fds: restart ours too, and
        // drop pokes still queued from before so they can't count as reads.
        uint64_t stale;
        while (read(st.present_efd, &stale, sizeof(stale)) == sizeof(stale)) {}
        // Same for acks we sent that no layer read (it gave up waiting, or cs2 exited):
        // we still hold the peer end, so they'd sit in the socket and the next layer
        // would read an old, large total as "everything acked" and never wait again.
        if (st.ack_peer >= 0)
            while (recv(st.ack_peer, &stale, sizeof(stale), MSG_DONTWAIT) > 0) {}
        st.ack_count = 0;
    }

    ssize_t n = sendmsg(fd, &msg, MSG_NOSIGNAL);
    if (n != (ssize_t)sizeof(c))
        log_msg("WARN: send_control short write (%zd/%zu): %s", n, sizeof(c), strerror(errno));
}

// ---- push one sampled frame into the pipeline ----------------------------
static void set_caps_if_needed(void)
{
    if (st.caps_set) return;
    const char *gfmt = fourcc_to_gst(st.fourcc);
    if (!gfmt) {
        char fs[5]; fourcc_str(st.fourcc, fs);
        log_msg("ERROR: unsupported fourcc '%s' (0x%08x) — add it to fourcc_to_gst", fs, st.fourcc);
        gfmt = "BGRx"; // best guess so we at least produce something
    }
    GstCaps *caps = gst_caps_new_simple("video/x-raw",
        "format",    G_TYPE_STRING, gfmt,
        "width",     G_TYPE_INT, st.width,
        "height",    G_TYPE_INT, st.height,
        "framerate", GST_TYPE_FRACTION, st.fps, 1,
        NULL);
    if (st.zerocopy) {
        // CUDA memory out, from a pool on our context (shared with the pipeline). A
        // new swapchain geometry gets a new pool.
        gst_caps_set_features_simple(caps, gst_caps_features_new(GST_CAPS_FEATURE_MEMORY_CUDA_MEMORY, NULL));
        if (st.cuda_pool) {
            gst_buffer_pool_set_active(st.cuda_pool, FALSE);
            gst_object_unref(st.cuda_pool);
            st.cuda_pool = NULL;
        }
        GstBufferPool *pool = gst_cuda_buffer_pool_new(st.cuda_ctx);
        GstStructure *cfg = gst_buffer_pool_get_config(pool);
        gst_video_info_from_caps(&st.cuda_info, caps);
        gst_buffer_pool_config_set_params(cfg, caps, (guint)st.cuda_info.size, 4, 0);
        if (gst_buffer_pool_set_config(pool, cfg) && gst_buffer_pool_set_active(pool, TRUE)) {
            st.cuda_pool = pool;
        } else {
            log_msg("ERROR: zero-copy: CUDA buffer pool setup failed — no frames will be pushed");
            gst_object_unref(pool);
        }
    }
    gst_app_src_set_caps(st.appsrc, caps);
    gst_caps_unref(caps);
    st.caps_set = true;
    log_msg("appsrc caps: %s %dx%d @%dfps (stride0=%d flip=%d%s)",
            gfmt, st.width, st.height, st.fps, st.strides[0], st.flip,
            !st.zerocopy ? "" : st.cuda_src ? " memory:CUDAMemory, zero-copy import"
                                            : " memory:CUDAMemory, uploaded from the host map");
}

// Streaming-load (MOVNTDQA) copy for the layer's write-combined GPU buffer:
// cached loads off WC memory crawl (~1GB/s) and pegged a core; MOVNTDQA reads it
// near DRAM speed. Needs 16-byte-aligned src; sse4.1 gated at the caller.
__attribute__((target("sse4.1")))
static void wc_memcpy_sse41(uint8_t *dst, const uint8_t *src, size_t n)
{
    size_t i = 0;
    for (; i + 64 <= n; i += 64) {
        __m128i a = _mm_stream_load_si128((const __m128i *)(src + i));
        __m128i b = _mm_stream_load_si128((const __m128i *)(src + i + 16));
        __m128i c = _mm_stream_load_si128((const __m128i *)(src + i + 32));
        __m128i d = _mm_stream_load_si128((const __m128i *)(src + i + 48));
        _mm_storeu_si128((__m128i *)(dst + i),      a);
        _mm_storeu_si128((__m128i *)(dst + i + 16), b);
        _mm_storeu_si128((__m128i *)(dst + i + 32), c);
        _mm_storeu_si128((__m128i *)(dst + i + 48), d);
    }
    for (; i + 16 <= n; i += 16) {
        __m128i v = _mm_stream_load_si128((const __m128i *)(src + i));
        _mm_storeu_si128((__m128i *)(dst + i), v);
    }
    _mm_sfence();
    if (i < n) memcpy(dst + i, src + i, n - i);  // unaligned tail (rare)
}

// Copy from the WC GPU mapping: streaming-load path when SSE4.1 + aligned, else
// plain memcpy.
static void wc_copy(void *dst, const void *src, size_t n)
{
    static int sse41 = -1;
    if (sse41 < 0) sse41 = __builtin_cpu_supports("sse4.1");
    if (sse41 && (((uintptr_t)src & 15u) == 0))
        wc_memcpy_sse41((uint8_t *)dst, (const uint8_t *)src, n);
    else
        memcpy(dst, src, n);
}

// Detect a (near-)black frame — the reload frame cs2 briefly presents on a demo
// seek. Reads the just-copied SYSTEM buffer (fast; never the write-combined GPU
// map). Strided sample (~every 128px); "lit" = any BGR channel clearly non-zero.
// Tight threshold so dark gameplay (which still has lit pixels) is NOT black.
static bool frame_is_black(const uint8_t *p, int stride, int height)
{
    const size_t sz = (size_t)stride * (size_t)height;
    uint64_t lit = 0, n = 0;
    for (size_t i = 0; i + 3 < sz; i += 512) {   // 512 % 4 == 0 → stays pixel-aligned
        if (p[i] > 16 || p[i + 1] > 16 || p[i + 2] > 16) lit++;
        n++;
    }
    return n > 0 && (lit * 1000) < n;            // < 0.1% of sampled pixels lit
}

// Armed: the shared texture is mapped and frames are arriving, so the caller can
// safely start the demo — the only thing left is opening the start gate.
static void signal_armed(void)
{
    if (st.ready_signalled) return;
    st.ready_signalled = true;
    st.armed_us = g_get_monotonic_time();
    if (st.ready_path) {
        // Content tells the renderer whether cs2 may go on a fixed timestep. Written
        // to a temp name and renamed so the waiter never sees an empty file.
        char *tmp = g_strdup_printf("%s.tmp", st.ready_path);
        FILE *f = fopen(tmp, "w");
        if (f) {
            fprintf(f, "paced=%d\n", st.fixed_ts ? 1 : 0);
            fclose(f);
            if (rename(tmp, st.ready_path) != 0)
                log_msg("WARN: could not write ready file %s: %s", st.ready_path, strerror(errno));
        } else {
            log_msg("WARN: could not write ready file %s: %s", st.ready_path, strerror(errno));
        }
        g_free(tmp);
    }
    log_msg("armed%s", st.start_path ? " — holding for start gate" : "");
}

// True once the pipeline is allowed to record. Without VKCAP_START_FILE that is
// immediately; with it, when the renderer touches the file (or the timeout fires,
// so a renderer that never opens the gate degrades to a late clip, not an empty one).
static bool start_gate_open(void)
{
    if (st.started) return true;
    if (!st.start_path) { st.started = true; return true; }
    if (st.armed_us == 0) st.armed_us = g_get_monotonic_time();
    const gint64 waited_ms = (g_get_monotonic_time() - st.armed_us) / 1000;
    if (access(st.start_path, F_OK) == 0) {
        st.started = true;
        log_msg("start gate opened after %" G_GINT64_FORMAT "ms armed — recording", waited_ms);
    } else if (st.start_timeout_ms > 0 && waited_ms >= st.start_timeout_ms) {
        st.started = true;
        log_msg("WARN: start gate never opened within %dms — recording anyway", st.start_timeout_ms);
    }
    return st.started;
}

// How far frame-count stamps may trail the clock before they're re-anchored.
#define FRAME_PTS_MAX_LAG (250 * GST_MSECOND)
// Grid pacing counts every slot (a late frame carries the ones it skipped), so its
// frame count IS wall time and FRAME_PTS_MAX_LAG must not apply. A present held
// past its slot (the pacing sleep overran: cs2 starved or throttled) still pokes 1
// slot and the slots it overran come with the next present, so re-anchoring on the
// late one counted that time twice and left video that far AHEAD of the audio for
// the rest of the stream (a 3s stall: audio 2.75s early). What does need fixing is
// a grid restart: a capture reset (swapchain rebuild on a demo seek, a map change)
// advances one slot for the whole gap, which stayed in as audio running up to
// 250ms late, and mpegtsmux holding that much audio is what tipped the leaky audio
// queue into dropping it on the next video hitch. So: judge the offset by the floor
// of the lag over a window (one late read can't move it); past this much lag put
// the stamps back on the clock, past this much lead slew them back (PTS must never
// go backwards).
#define FRAME_PTS_GRID_MAX_LAG_FRAMES 2
#define FRAME_PTS_GRID_WINDOW_FRAMES  30
// Lead taken back per frame, as a fraction of a frame: ~10% slower video until in sync.
#define FRAME_PTS_GRID_SLEW_DIVISOR   10

// Pipeline running time now (clock - base_time): the timeline pulsesrc stamps on.
static GstClockTime running_time_now(void)
{
    GstClockTime rt = 0;
    GstClock *clk = gst_element_get_clock(st.pipeline);
    if (clk) {
        GstClockTime now = gst_clock_get_time(clk);
        GstClockTime base = gst_element_get_base_time(st.pipeline);
        if (now > base) rt = now - base;
        gst_object_unref(clk);
    }
    return rt;
}

// ---- zero-copy (CUDA) -------------------------------------------------------
// CUDA spins a core while it waits for the GPU unless its context says to sleep.
static GstCudaContext *cuda_context_new(void)
{
    CUdevice dev = 0;
    CUcontext ctx = NULL;
    if (CuInit(0) == CUDA_SUCCESS && CuDeviceGet(&dev, 0) == CUDA_SUCCESS
        && CuCtxCreate(&ctx, CU_CTX_SCHED_BLOCKING_SYNC, dev) == CUDA_SUCCESS) {
        CuCtxPopCurrent(NULL);
        GstCudaContext *wrapped = gst_cuda_context_new_wrapped(ctx, dev);
        if (wrapped) {
            st.cuda_own_ctx = ctx;
            return wrapped;
        }
        CuCtxDestroy(ctx);
    }
    return gst_cuda_context_new(0);
}

// Load CUDA through gst-cuda, resolve the external-memory calls and make the
// context we share with the pipeline. False => no CUDA at all (host-map only).
static bool cuda_init(void)
{
    if (!gst_cuda_load_library()) {
        log_msg("WARN: zero-copy: CUDA library unavailable");
        return false;
    }
    st.cuda_ctx = cuda_context_new();
    if (!st.cuda_ctx) {
        log_msg("WARN: zero-copy: couldn't create a CUDA context on device 0");
        return false;
    }
    void *lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (lib) {
        *(void **)&cu_ext.import     = dlsym(lib, "cuImportExternalMemory");
        *(void **)&cu_ext.map_buffer = dlsym(lib, "cuExternalMemoryGetMappedBuffer");
        *(void **)&cu_ext.destroy    = dlsym(lib, "cuDestroyExternalMemory");
    }
    st.cuda_import = cu_ext.import && cu_ext.map_buffer && cu_ext.destroy;
    if (!st.cuda_import)
        log_msg("WARN: zero-copy: libcuda has no external-memory import — uploading from the host map");
    return true;
}

static const char *cu_err(CUresult r)
{
    const char *name = NULL;
    if (CuGetErrorName(r, &name) != CUDA_SUCCESS || !name) return "?";
    return name;
}

// Import the layer's OPAQUE_FD export and map it as one linear buffer.
static bool cuda_import_texture(const struct capture_texture_data *td)
{
    if (!td->opaque_fd || td->mem_size == 0) {
        log_msg("WARN: zero-copy: the layer didn't export an OPAQUE_FD (image predates it, or the driver refused)");
        return false;
    }
    if ((uint64_t)st.offsets[0] + (uint64_t)st.strides[0] * (uint64_t)st.height > td->mem_size) {
        log_msg("WARN: zero-copy: image doesn't fit its %llu-byte export", (unsigned long long)td->mem_size);
        return false;
    }
    int dfd = dup(st.fds[0]);   // a successful import takes ownership of the fd
    if (dfd < 0) return false;
    CudaExtMemHandleDesc hd;
    memset(&hd, 0, sizeof(hd));
    hd.type = CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD;
    hd.handle.fd = dfd;
    hd.size = td->mem_size;
    hd.flags = CUDA_EXTERNAL_MEMORY_DEDICATED;   // the layer always allocates it dedicated
    if (!gst_cuda_context_push(st.cuda_ctx)) { close(dfd); return false; }
    CUresult r = cu_ext.import(&st.cuda_ext, &hd);
    if (r != CUDA_SUCCESS) {
        close(dfd);
        st.cuda_ext = NULL;
        gst_cuda_context_pop(NULL);
        log_msg("WARN: zero-copy: cuImportExternalMemory failed (%s)", cu_err(r));
        return false;
    }
    CudaExtMemBufferDesc bd;
    memset(&bd, 0, sizeof(bd));
    bd.size = td->mem_size;
    r = cu_ext.map_buffer(&st.cuda_src, st.cuda_ext, &bd);
    gst_cuda_context_pop(NULL);
    if (r != CUDA_SUCCESS) {
        st.cuda_src = 0;
        release_cuda_import();
        log_msg("WARN: zero-copy: cuExternalMemoryGetMappedBuffer failed (%s)", cu_err(r));
        return false;
    }
    return true;
}

// Copy the shared image into a CUDA buffer and wait for it, so the image is free
// for the layer's next copy once we return (the frame handoff acks after this).
static bool cuda_copy_frame(GstBuffer *buf)
{
    GstVideoFrame vf;
    if (!gst_video_frame_map(&vf, &st.cuda_info, buf, GST_MAP_WRITE | GST_MAP_CUDA)) {
        log_msg("WARN: zero-copy: couldn't map a CUDA buffer");
        return false;
    }
    const CUdeviceptr dst = (CUdeviceptr)GST_VIDEO_FRAME_PLANE_DATA(&vf, 0);
    const size_t dst_pitch = (size_t)GST_VIDEO_FRAME_PLANE_STRIDE(&vf, 0);
    const size_t src_pitch = (size_t)st.strides[0];
    CUDA_MEMCPY2D c;
    memset(&c, 0, sizeof(c));
    c.srcMemoryType = st.cuda_src ? CU_MEMORYTYPE_DEVICE : CU_MEMORYTYPE_HOST;
    c.srcPitch = src_pitch;
    c.dstMemoryType = CU_MEMORYTYPE_DEVICE;
    c.dstPitch = dst_pitch;
    c.WidthInBytes = (size_t)st.width * 4;
    CUresult r = CUDA_SUCCESS;
    bool ok = gst_cuda_context_push(st.cuda_ctx);
    if (ok) {
        // A bottom-up image is copied a row at a time, last source row first.
        const int rows = st.flip ? st.height : 1;
        c.Height = st.flip ? 1 : (size_t)st.height;
        for (int y = 0; y < rows && r == CUDA_SUCCESS; y++) {
            const size_t src_row = st.flip ? (size_t)(st.height - 1 - y) : 0;
            if (st.cuda_src)
                c.srcDevice = st.cuda_src + (CUdeviceptr)st.offsets[0] + src_row * src_pitch;
            else
                c.srcHost = (const uint8_t *)st.map_ptr + st.offsets[0] + src_row * src_pitch;
            c.dstDevice = dst + (CUdeviceptr)y * dst_pitch;
            r = CuMemcpy2DAsync(&c, NULL);
        }
        if (r == CUDA_SUCCESS) r = CuStreamSynchronize(NULL);
        gst_cuda_context_pop(NULL);
    }
    gst_video_frame_unmap(&vf);
    if (!ok || r != CUDA_SUCCESS) {
        log_msg("WARN: zero-copy: CUDA frame copy failed (%s)", ok ? cu_err(r) : "context push");
        return false;
    }
    return true;
}

static bool hud_mode(void)
{
    return st.hud_on || st.idle_fill;
}

static GstBuffer *frame_buffer(gsize size)
{
    if (!hud_mode()) {
        return gst_buffer_new_allocate(NULL, size, NULL);
    }
    if (st.frame_pool && st.frame_pool_size != size) {
        gst_buffer_pool_set_active(st.frame_pool, FALSE);
        gst_object_unref(st.frame_pool);
        st.frame_pool = NULL;
    }
    if (!st.frame_pool) {
        GstBufferPool *pool = gst_buffer_pool_new();
        GstStructure *cfg = gst_buffer_pool_get_config(pool);
        gst_buffer_pool_config_set_params(cfg, NULL, (guint)size, 4, 0);
        if (!gst_buffer_pool_set_config(pool, cfg) || !gst_buffer_pool_set_active(pool, TRUE)) {
            gst_object_unref(pool);
            return gst_buffer_new_allocate(NULL, size, NULL);
        }
        st.frame_pool = pool;
        st.frame_pool_size = size;
    }
    GstBuffer *buf = NULL;
    if (gst_buffer_pool_acquire_buffer(st.frame_pool, &buf, NULL) != GST_FLOW_OK) {
        return gst_buffer_new_allocate(NULL, size, NULL);
    }
    return buf;
}

static void flush_frame_ack(void)
{
    if (st.ack_fd < 0 || st.ack_pending == 0) {
        return;
    }
    st.ack_count += st.ack_pending;
    st.ack_pending = 0;
    ssize_t w = send(st.ack_fd, &st.ack_count, sizeof(st.ack_count), MSG_DONTWAIT | MSG_NOSIGNAL);
    (void)w;
}

static bool hud_frame_blendable(void)
{
    const char *gfmt = fourcc_to_gst(st.fourcc);
    if (gfmt && strcmp(gfmt, "BGRx") == 0) {
        return true;
    }
    if (!st.hud_format_warned) {
        st.hud_format_warned = true;
        log_msg("WARN: hud layers: the frame is %s, not BGRx — not blending", gfmt ? gfmt : "unknown");
    }
    return false;
}

static void hud_blend_fresh(uint8_t *data)
{
    HudCompose *c = &st.hud_comp;
    if (!hud_compose_geometry(c, (uint32_t)st.width, (uint32_t)st.height, (uint32_t)st.strides[0])) {
        return;
    }
    if (!hud_frame_blendable()) {
        hud_compose_forget(c);
        return;
    }
    HudLayerFrame layers[HUD_SURFACE_LAYERS];
    const int n = hud_layers_hold(&st.hud, c->width, c->height, hud_layers_now_ns(), layers);
    hud_compose_apply(c, data, layers, n);
    hud_layers_release(&st.hud);
}

static void cuda_give_up(const char *why)
{
    log_msg("WARN: zero-copy: %s — the next capture goes through the CPU", why);
    if (st.cuda_off_path) {
        FILE *f = fopen(st.cuda_off_path, "w");
        if (f) {
            fclose(f);
        }
    }
}

// A crash with the frames on the GPU leaves the same mark: the next capture blends on the CPU.
static void on_crash(int sig)
{
    if (st.cuda_off_path) {
        int fd = open(st.cuda_off_path, O_WRONLY | O_CREAT | O_CLOEXEC, 0644);
        if (fd >= 0) {
            close(fd);
        }
    }
    raise(sig);
}

static void mark_crashes(void)
{
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = on_crash;
    sa.sa_flags = SA_RESETHAND;
    sigemptyset(&sa.sa_mask);
    const int sigs[] = { SIGSEGV, SIGBUS, SIGABRT, SIGFPE, SIGILL };
    for (size_t i = 0; i < sizeof(sigs) / sizeof(sigs[0]); i++) {
        sigaction(sigs[i], &sa, NULL);
    }
}

// False once a second of frames has not come from the GPU: the capture ends and the next one blends on the CPU.
static bool cuda_frame_failed(void)
{
    if (++st.cuda_failed < st.fps) {
        return true;
    }
    cuda_give_up("no frame from the GPU for a second");
    g_main_loop_quit(st.loop);
    return false;
}

static void hud_layer_unmapping(const uint8_t *base)
{
    if (st.hud_cuda.ctx) {
        hud_cuda_unpin(&st.hud_cuda, base);
    }
}

// cs2's frame (fresh) or the kept one, with the HUD, in a CUDA buffer. False: nothing to push.
static bool cuda_hud_compose(GstBuffer *buf, bool fresh, const HudLayerFrame *layers, int n, bool *black)
{
    GstVideoFrame vf;
    if (!gst_video_frame_map(&vf, &st.cuda_info, buf, GST_MAP_WRITE | GST_MAP_CUDA)) {
        log_msg("WARN: zero-copy: couldn't map a CUDA buffer");
        return false;
    }
    CUDA_MEMCPY2D src;
    memset(&src, 0, sizeof(src));
    const bool pushed = gst_cuda_context_push(st.cuda_ctx);
    bool ok = pushed;
    if (ok && fresh) {
        src.srcMemoryType = st.cuda_src ? CU_MEMORYTYPE_DEVICE : CU_MEMORYTYPE_HOST;
        src.srcPitch = (size_t)st.strides[0];
        src.srcDevice = st.cuda_src ? st.cuda_src + (CUdeviceptr)st.offsets[0] : 0;
        src.WidthInBytes = (size_t)st.width * 4;
        src.Height = (size_t)st.height;
        if (!st.cuda_src) {
            const size_t len = (size_t)st.strides[0] * (size_t)st.height;
            if (st.cuda_stage_len != len) {
                if (st.cuda_stage) {
                    CuMemFreeHost(st.cuda_stage);
                }
                st.cuda_stage_len = 0;
                st.cuda_stage = NULL;
                if (CuMemAllocHost((void **)&st.cuda_stage, len) == CUDA_SUCCESS) {
                    st.cuda_stage_len = len;
                }
            }
            ok = st.cuda_stage != NULL;
            if (ok) {
                wc_copy(st.cuda_stage, (const uint8_t *)st.map_ptr + st.offsets[0], len);
                src.srcHost = st.cuda_stage;
            }
        }
    }
    if (ok) {
        ok = hud_cuda_geometry(&st.hud_cuda, (uint32_t)st.width, (uint32_t)st.height)
             && (fresh || st.hud_cuda.clean_valid)
             && hud_cuda_compose(&st.hud_cuda, (CUdeviceptr)GST_VIDEO_FRAME_PLANE_DATA(&vf, 0),
                                 (size_t)GST_VIDEO_FRAME_PLANE_STRIDE(&vf, 0), fresh ? &src : NULL, st.flip,
                                 layers, n, (uint32_t)st.strides[0], black);
    }
    if (pushed) {
        gst_cuda_context_pop(NULL);
    }
    gst_video_frame_unmap(&vf);
    if (!ok && st.cuda_failed == 0) {
        log_msg("WARN: zero-copy: the GPU did not compose a frame");
    }
    return ok;
}

static int cuda_hud_layers(HudLayerFrame *layers)
{
    if (!st.hud_on || !hud_frame_blendable()) {
        return 0;
    }
    return hud_layers_hold(&st.hud, (uint32_t)st.width, (uint32_t)st.height, hud_layers_now_ns(), layers);
}

static GstBuffer *cuda_repeat_frame(bool *keep)
{
    HudCuda *h = &st.hud_cuda;
    HudLayerFrame layers[HUD_SURFACE_LAYERS];
    const bool fits = h->clean_valid && h->width == (uint32_t)st.width && h->height == (uint32_t)st.height;
    const int n = fits ? cuda_hud_layers(layers) : 0;
    GstBuffer *buf = NULL;
    if (fits && !hud_cuda_same(h, layers, n) && st.cuda_pool
        && gst_buffer_pool_acquire_buffer(st.cuda_pool, &buf, NULL) == GST_FLOW_OK
        && !cuda_hud_compose(buf, false, layers, n, NULL)) {
        gst_buffer_unref(buf);
        buf = NULL;
    }
    hud_layers_release(&st.hud);
    if (!buf) {
        return gst_buffer_ref(st.last_buf);
    }
    hud_cuda_keep(h);
    *keep = true;
    return buf;
}

// Repeats rebuild from last_buf's saved clean tiles: a held frame never gets the HUD twice.
static GstBuffer *repeat_frame(bool *keep)
{
    *keep = false;
    if (!st.last_buf) {
        return NULL;
    }
    if (st.zerocopy) {
        return cuda_repeat_frame(keep);
    }
    HudCompose *c = &st.hud_comp;
    const gsize size = gst_buffer_get_size(st.last_buf);
    const bool fits = st.hud_on && c->covered && c->width == (uint32_t)st.width && c->height == (uint32_t)st.height
                      && size == (gsize)c->stride * c->height && hud_frame_blendable();
    HudLayerFrame layers[HUD_SURFACE_LAYERS];
    const int n = fits ? hud_layers_hold(&st.hud, c->width, c->height, hud_layers_now_ns(), layers) : 0;
    if (!fits || hud_compose_same(c, layers, n)) {
        hud_layers_release(&st.hud);
        return gst_buffer_ref(st.last_buf);
    }
    GstBuffer *buf = frame_buffer(size);
    GstMapInfo src, dst;
    if (!gst_buffer_map(buf, &dst, GST_MAP_WRITE)) {
        hud_layers_release(&st.hud);
        gst_buffer_unref(buf);
        return gst_buffer_ref(st.last_buf);
    }
    if (!gst_buffer_map(st.last_buf, &src, GST_MAP_READ)) {
        hud_layers_release(&st.hud);
        gst_buffer_unmap(buf, &dst);
        gst_buffer_unref(buf);
        return gst_buffer_ref(st.last_buf);
    }
    memcpy(dst.data, src.data, size);
    gst_buffer_unmap(st.last_buf, &src);
    hud_compose_restore(c, dst.data);
    hud_compose_apply(c, dst.data, layers, n);
    hud_layers_release(&st.hud);
    gst_buffer_unmap(buf, &dst);
    *keep = true;
    return buf;
}

typedef struct {
    GstBuffer *buf;
    int width, height, stride;
    bool rgbx;
    char *path;
} SnapshotJob;

static gpointer write_snapshot(gpointer data)
{
    SnapshotJob *j = data;
    GstMapInfo mi;
    bool ok = false;
    if (gst_buffer_map(j->buf, &mi, GST_MAP_READ)) {
        char *tmp = g_strdup_printf("%s.tmp", j->path);
        char *dims = g_strdup_printf("%s.dims", j->path);
        FILE *f = fopen(tmp, "wb");
        ok = f != NULL;
        const size_t row = (size_t)j->width * 4;
        uint8_t *line = g_malloc(row);
        for (int y = 0; ok && y < j->height; y++) {
            memcpy(line, mi.data + (size_t)y * j->stride, row);
            for (size_t x = 0; j->rgbx && x < row; x += 4) {
                const uint8_t r = line[x];
                line[x] = line[x + 2];
                line[x + 2] = r;
            }
            ok = fwrite(line, 1, row, f) == row;
        }
        g_free(line);
        if (f && fclose(f) != 0) {
            ok = false;
        }
        FILE *d = ok ? fopen(dims, "w") : NULL;
        if (d) {
            fprintf(d, "%d %d\n", j->width, j->height);
            ok = fclose(d) == 0;
        } else {
            ok = false;
        }
        if (ok) {
            ok = rename(tmp, j->path) == 0;
        }
        if (!ok) {
            unlink(tmp);
        }
        g_free(tmp);
        g_free(dims);
        gst_buffer_unmap(j->buf, &mi);
    }
    if (!ok) {
        log_msg("WARN: snapshot: could not write %s", j->path);
    }
    gst_buffer_unref(j->buf);
    g_free(j->path);
    g_free(j);
    g_atomic_int_set(&st.snap_busy, 0);
    return NULL;
}

static GstBuffer *cuda_download(GstBuffer *buf)
{
    GstVideoFrame vf;
    if (!gst_video_frame_map(&vf, &st.cuda_info, buf, GST_MAP_READ | GST_MAP_CUDA)) {
        return NULL;
    }
    const size_t row = (size_t)st.width * 4;
    uint8_t *data = g_malloc(row * (size_t)st.height);
    CUDA_MEMCPY2D c;
    memset(&c, 0, sizeof(c));
    c.srcMemoryType = CU_MEMORYTYPE_DEVICE;
    c.srcDevice = (CUdeviceptr)GST_VIDEO_FRAME_PLANE_DATA(&vf, 0);
    c.srcPitch = (size_t)GST_VIDEO_FRAME_PLANE_STRIDE(&vf, 0);
    c.dstMemoryType = CU_MEMORYTYPE_HOST;
    c.dstHost = data;
    c.dstPitch = row;
    c.WidthInBytes = row;
    c.Height = (size_t)st.height;
    bool ok = gst_cuda_context_push(st.cuda_ctx);
    if (ok) {
        ok = CuMemcpy2D(&c) == CUDA_SUCCESS;
        gst_cuda_context_pop(NULL);
    }
    gst_video_frame_unmap(&vf);
    if (!ok) {
        g_free(data);
        return NULL;
    }
    return gst_buffer_new_wrapped(data, row * (size_t)st.height);
}

static void snapshot_frame(GstBuffer *out)
{
    if (!st.snap_armed || st.width <= 0 || st.height <= 0) {
        return;
    }
    if (!st.zerocopy && gst_buffer_get_size(out) < (gsize)st.strides[0] * st.height) {
        return;
    }
    st.snap_armed = false;
    GstBuffer *pixels = st.zerocopy ? cuda_download(out) : gst_buffer_ref(out);
    if (!pixels) {
        log_msg("WARN: snapshot: could not copy the frame off the GPU");
        return;
    }
    g_atomic_int_set(&st.snap_busy, 1);
    SnapshotJob *j = g_new0(SnapshotJob, 1);
    j->buf = pixels;
    j->width = st.width;
    j->height = st.height;
    j->stride = st.zerocopy ? st.width * 4 : st.strides[0];
    j->rgbx = g_strcmp0(fourcc_to_gst(st.fourcc), "RGBx") == 0;
    j->path = g_strdup(st.snap_path);
    GThread *t = g_thread_try_new("vkcap-snapshot", write_snapshot, j, NULL);
    if (t) {
        g_thread_unref(t);
    } else {
        log_msg("WARN: snapshot: no thread for it, skipped");
        gst_buffer_unref(j->buf);
        g_free(j->path);
        g_free(j);
        g_atomic_int_set(&st.snap_busy, 0);
    }
}

static gboolean poll_snapshot(gpointer user)
{
    (void)user;
    if (st.snap_armed || g_atomic_int_get(&st.snap_busy)) {
        return G_SOURCE_CONTINUE;
    }
    char *req = g_strdup_printf("%s.req", st.snap_path);
    if (unlink(req) == 0) {
        st.snap_armed = true;
    }
    g_free(req);
    return G_SOURCE_CONTINUE;
}

static bool stamp_and_push(GstBuffer *out, guint64 steps, bool keep, bool fill);

// Build a buffer from the current shared frame (or repeat the last good frame
// while the layer is transiently gone) and push it into the pipeline. Shared by
// the fps timer (on_tick) and the per-present signal (on_present_signal). `steps`
// is how many presents this push stands for (>1 when eventfd pokes coalesced).
// Returns false to stop the main loop.
static bool push_one_frame(guint64 steps)
{
    if (!st.appsrc) return true;
    // Hold in READY until we have a frame AND the gate is open, then go PLAYING so
    // the pulsesrc audio starts in lockstep with the first recorded video frame.
    if (!st.playing) {
        if (!st.have_frame || !start_gate_open()) return true;
        gst_element_set_state(st.pipeline, GST_STATE_PLAYING);
        st.playing = true;
        return true;   // push from the next tick/present, as before
    }

    GstBuffer *out = NULL;
    bool keep = false;

    if (st.have_frame && st.zerocopy && (st.cuda_src || st.map_ptr)) {
        // Zero-copy: one GPU copy (or, on the fallback, an upload from the host map)
        // into a pooled CUDA buffer. The shared image is overwritten on the next
        // present, so this is a copy, just never through the CPU when imported.
        set_caps_if_needed();
        GstBuffer *buf = NULL;
        if (!st.cuda_pool || gst_buffer_pool_acquire_buffer(st.cuda_pool, &buf, NULL) != GST_FLOW_OK) {
            return !hud_mode() || cuda_frame_failed();
        }
        if (hud_mode()) {
            HudLayerFrame layers[HUD_SURFACE_LAYERS];
            bool black = false;
            const bool ok = cuda_hud_compose(buf, true, layers, cuda_hud_layers(layers), st.hold_black && st.last_buf ? &black : NULL);
            hud_layers_release(&st.hud);
            flush_frame_ack();
            if (!ok) {
                gst_buffer_unref(buf);
                return cuda_frame_failed();
            }
            st.cuda_failed = 0;
            if (black && st.black_held < st.fps * 3) {
                st.black_held++;
                gst_buffer_unref(buf);
                out = repeat_frame(&keep);
            } else {
                st.black_held = 0;
                hud_cuda_keep(&st.hud_cuda);
                keep = true;
                out = buf;
            }
        } else {
            if (!cuda_copy_frame(buf)) { gst_buffer_unref(buf); return true; }
            if (st.last_buf) gst_buffer_unref(st.last_buf);
            st.last_buf = gst_buffer_ref(buf);
            out = buf;  // push (transfers ownership)
        }
    } else if (st.have_frame && st.map_ptr) {
        set_caps_if_needed();

        // Copy the shared host-mapped image into a fresh buffer (the layer
        // overwrites it on cs2's next present). Single plane assumed.
        const size_t row = (size_t)st.strides[0];
        const size_t sz  = row * (size_t)st.height;
        GstBuffer *buf = frame_buffer(sz);
        GstMapInfo mi;
        if (!gst_buffer_map(buf, &mi, GST_MAP_WRITE)) { gst_buffer_unref(buf); return true; }

        const uint8_t *src = (const uint8_t *)st.map_ptr + st.offsets[0];
        if (st.flip) {
            for (int y = 0; y < st.height; y++)   // bottom-up -> top-down
                wc_copy(mi.data + (size_t)y * row, src + (size_t)(st.height - 1 - y) * row, row);
        } else {
            wc_copy(mi.data, src, sz);
        }
        // Seek/reload black-frame hold: a demo seek makes cs2 present a pure-black
        // reload frame. Detect it (fast read of the just-copied SYSTEM buffer) and
        // repeat the last good frame instead, so a seek shows a brief hold→new-view
        // rather than a black flash. Capped (~3s) so a genuinely black scene isn't
        // frozen forever. Checked while still mapped.
        if (st.hud_on) {
            flush_frame_ack();
        }
        bool black = st.hold_black && st.last_buf
                     && frame_is_black(mi.data, st.strides[0], st.height);
        const bool held = black && st.black_held < st.fps * 3;
        if (st.hud_on && !held) {
            hud_blend_fresh(mi.data);
        }
        gst_buffer_unmap(buf, &mi);

        if (held) {
            st.black_held++;
            gst_buffer_unref(buf);
            if (hud_mode()) {
                out = repeat_frame(&keep);
            } else {
                out = gst_buffer_ref(st.last_buf);   // hold last good frame over the reload
            }
        } else if (hud_mode()) {
            st.black_held = 0;
            keep = true;
            out = buf;
        } else {
            st.black_held = 0;
            // Keep this as the "last good frame" to repeat if the layer blips.
            if (st.last_buf) gst_buffer_unref(st.last_buf);
            st.last_buf = gst_buffer_ref(buf);
            out = buf;  // push (transfers ownership)
        }
    } else if (st.last_buf) {
        // Layer transiently gone (cs2 swapchain rebuild on seek): repeat the last
        // frame so the stream holds instead of dying + tripping client reconnects.
        if (hud_mode()) {
            out = repeat_frame(&keep);
        } else {
            out = gst_buffer_ref(st.last_buf);
        }
    } else {
        return true;  // nothing captured yet
    }

    return stamp_and_push(out, steps, keep, false);
}

static bool stamp_and_push(GstBuffer *out, guint64 steps, bool keep, bool fill)
{

    if (st.fixed_ts) {
        // Present N = base + N/fps. The base is the pipeline running time at the first
        // frame, the same timeline pulsesrc stamps audio on, so A/V start together.
        // Coalesced pokes advance N by every present they stand for, so the timeline
        // stays one step per present (videorate fills the gap with a repeat).
        GstClockTime rt = running_time_now();
        if (st.pts_frames == 0) { st.pts_base = rt; st.pts_first_rt = rt; }
        // With the idle fill the first stamp is where the count starts, whatever came before it.
        if (steps < 1 || (st.idle_fill && st.pts_frames == 0)) { steps = 1; }
        st.pts_frames += steps;
        st.pts_last_rt = rt;
        GstClockTime pts = st.pts_base + gst_util_uint64_scale(st.pts_frames - 1, GST_SECOND, st.fps);
        if (st.pace_skip) {
            // Grid pacing: keep the stamps on the clock (see FRAME_PTS_GRID_MAX_LAG_FRAMES).
            // Reads only ever add lag, so the window's smallest lag is the stamps' real
            // offset from the clock.
            const GstClockTimeDiff lag = GST_CLOCK_DIFF(pts, rt);
            if (st.grid_lag_frames == 0 || lag < st.grid_lag_min) st.grid_lag_min = lag;
            if (!fill && ++st.grid_lag_frames >= FRAME_PTS_GRID_WINDOW_FRAMES) {
                const GstClockTimeDiff max_off = (GstClockTimeDiff)
                    gst_util_uint64_scale(FRAME_PTS_GRID_MAX_LAG_FRAMES, GST_SECOND, st.fps);
                if (st.grid_lag_min > max_off) {
                    st.pts_base += (GstClockTime)st.grid_lag_min;
                    pts += (GstClockTime)st.grid_lag_min;
                    st.grid_reanchors++;
                    log_msg("grid restart: frame stamps were %" G_GINT64_FORMAT "ms behind the clock — re-anchored",
                            (gint64)(st.grid_lag_min / GST_MSECOND));
                } else if (st.grid_lag_min < -max_off) {
                    st.grid_slew = st.grid_lag_min;
                    st.grid_reanchors++;
                    log_msg("frame stamps %" G_GINT64_FORMAT "ms ahead of the clock — slewing back",
                            (gint64)(-st.grid_lag_min / GST_MSECOND));
                }
                st.grid_lag_frames = 0;
            }
            if (st.grid_slew < 0) {
                const GstClockTimeDiff step = MAX(st.grid_slew, -(GstClockTimeDiff)
                    gst_util_uint64_scale(1, GST_SECOND, (guint64)st.fps * FRAME_PTS_GRID_SLEW_DIVISOR));
                st.pts_base -= (GstClockTime)(-step);
                pts -= (GstClockTime)(-step);
                st.grid_slew -= step;
                // The next window must not find this part of the lead again and take it back twice.
                st.grid_lag_min -= step;
            }
        } else if (rt > pts + FRAME_PTS_MAX_LAG) {
            // Fixed timestep: if the render can't hold the rate, game time (and these
            // stamps) fall behind the wall clock the live audio runs on, and the muxer's
            // audio queue backs up until the audio source blocks — at EOS that
            // deadlocked the whole pipeline. Bound the lag: past it, re-anchor the count
            // to the clock (the slowdown then shows as videorate repeats instead of
            // piling up).
            const GstClockTime shift = rt - FRAME_PTS_MAX_LAG - pts;
            st.pts_base += shift;
            pts += shift;
            if (st.pts_reanchors++ == 0)
                log_msg("WARN: render fell %" G_GUINT64_FORMAT "ms behind the %dfps timestep — re-anchoring frame stamps to the clock",
                        (guint64)((shift + FRAME_PTS_MAX_LAG) / GST_MSECOND), st.fps);
        }
        if (st.pts_frames == steps) st.pts_first = pts;
        st.pts_last = pts;
        out = gst_buffer_make_writable(out);   // a held last_buf is shared
        GST_BUFFER_PTS(out) = pts;
        GST_BUFFER_DTS(out) = GST_CLOCK_TIME_NONE;
        GST_BUFFER_DURATION(out) = gst_util_uint64_scale(1, GST_SECOND, st.fps);
    }
    if (keep) {
        if (st.last_buf) {
            gst_buffer_unref(st.last_buf);
        }
        st.last_buf = gst_buffer_ref(out);
    }
    if (st.snap_path) {
        snapshot_frame(out);
    }

    // Default: PTS is stamped by appsrc (do-timestamp=TRUE); downstream videorate locks CFR.
    // Present-driven pushing feeds videorate distinct, render-aligned frames, so it
    // corrects only on a real cs2 frame dip (not timer phase-drift dups). Video
    // rides the same live clock as the pulsesrc audio, so A/V stays synced and the
    // clip's duration always matches wall-clock (no time-compression).
    GstFlowReturn fr = gst_app_src_push_buffer(st.appsrc, out); // takes ownership
    if (fr != GST_FLOW_OK) {
        log_msg("appsrc push returned %d — stopping", fr);
        g_main_loop_quit(st.loop);
        return false;
    }
    if (!st.pushed_first) { st.pushed_first = true; log_msg("first frame pushed — recording"); }
    return true;
}

static gboolean on_tick(gpointer user)
{
    (void)user;
    if (st.present_locked) return G_SOURCE_REMOVE;  // presents drive the push now
    return push_one_frame(1) ? G_SOURCE_CONTINUE : G_SOURCE_REMOVE;
}

// First present poke from a patched layer: switch from the wall-clock timer to
// present-driven, deterministic-CFR pushing.
static void engage_present_lock(void)
{
    if (st.present_locked) return;
    st.present_locked = true;
    // Presents now drive the push; drop the wall-clock sampler. Timestamping stays
    // on do-timestamp + videorate (A/V-safe; duration tracks wall-clock even if cs2
    // dips below fps_max). Sampling is what we lock to the render, not the clock.
    if (st.tick_src) { g_source_remove(st.tick_src); st.tick_src = 0; }
    log_msg("present-lock ENGAGED (layer pokes per present; fps=%d, present-driven sampling)", st.fps);
}

// eventfd readable: the layer poked us one or more presents. Drain the counter and
// push exactly one CFR frame (fps_max==capture fps keeps the count ≈1 in steady state).
static gboolean on_present_signal(gint fd, GIOCondition cond, gpointer user)
{
    (void)user;
    if (cond & (G_IO_HUP | G_IO_ERR)) { st.present_src = 0; return G_SOURCE_REMOVE; }
    uint64_t cnt = 0;
    ssize_t n = read(fd, &cnt, sizeof(cnt));
    if (n != (ssize_t)sizeof(cnt)) return G_SOURCE_CONTINUE;  // spurious / EAGAIN
    if (!st.present_locked) engage_present_lock();
    st.present_signals += cnt;
    const gint64 t0 = g_get_monotonic_time();
    if (st.ack_fd >= 0) {
        st.ack_pending += cnt;
    }
    const bool stamps = st.have_frame || st.last_buf;
    const guint64 steps = st.idle_fill && stamps ? idle_fill_present(&st.idle, t0, cnt) : cnt;
    const bool ok = push_one_frame(steps);
    const gint64 took = g_get_monotonic_time() - t0;
    st.dbg_wakeups++;
    st.dbg_read_us_sum += took;
    if (took > st.dbg_read_us_max) st.dbg_read_us_max = took;
    // The frame is copied out (or deliberately skipped): release the shared image to
    // the layer's next copy. The running total makes a late ack harmless.
    // Count every poke since the fds went out, even before the texture message has
    // set st.handoff: the layer counts them all, so skipping one (the first poke can
    // be handled before the texture message) left our total short for good and every
    // later frame waited the layer's full 20ms ack timeout. Without frame_ack there is
    // no ack socket (ack_fd < 0); an unpatched layer just never reads it.
    flush_frame_ack();
    if (!ok) { st.present_src = 0; return G_SOURCE_REMOVE; }
    return G_SOURCE_CONTINUE;
}

// A dead cs2 must not hide behind repeats; a pidfd stays right across pid reuse and zombies.
static bool cs2_exited(void)
{
    struct pollfd p = { .fd = st.layer_pidfd, .events = POLLIN };
    if (!st.layer_exited && p.fd >= 0 && poll(&p, 1, 0) > 0) {
        st.layer_exited = true;
        log_msg("cs2 exited: no more repeats of its last frame");
    }
    return st.layer_exited;
}

#ifndef PIDFD_OPEN
#define PIDFD_OPEN(pid) ((int)syscall(SYS_pidfd_open, (pid), 0))
#endif

static void forget_held_frame(void)
{
    if (st.last_buf) {
        gst_buffer_unref(st.last_buf);
        st.last_buf = NULL;
        hud_compose_forget(&st.hud_comp);
        hud_cuda_forget(&st.hud_cuda);
    }
}

static void follow_layer_process(int fd)
{
    struct ucred peer = { 0 };
    socklen_t len = sizeof(peer);
    const bool ended = st.layer_pidfd >= 0 && cs2_exited();
    const bool repeats_ended = st.layer_exited;
    if (st.layer_pidfd >= 0) {
        close(st.layer_pidfd);
        st.layer_pidfd = -1;
    }
    st.layer_exited = false;
    if (getsockopt(fd, SOL_SOCKET, SO_PEERCRED, &peer, &len) != 0 || peer.pid <= 0) {
        peer.pid = 0;
    }
    const bool another = ended || peer.pid == 0 || peer.pid != st.layer_pid;
    if (another || repeats_ended) {
        idle_fill_restart(&st.idle);
    }
    if (another && st.last_buf) {
        log_msg("another cs2 connected: the last one's frame is not repeated");
        forget_held_frame();
    }
    st.layer_pid = peer.pid;
    if (peer.pid > 0) {
        st.layer_pidfd = PIDFD_OPEN(peer.pid);
    }
    if (st.layer_pidfd < 0) {
        log_msg("WARN: idle fill: cannot watch cs2's process (%s), repeats end with its connection", peer.pid > 0 ? strerror(errno) : "its pid is not known");
    }
}

// The layer keeps its connection over a swapchain rebuild (capture_stop only clears a
// flag), so its end is cs2's when there is no pidfd to say so.
static void layer_gone(void)
{
    if (st.idle_fill && st.layer_pidfd < 0 && !st.layer_exited) {
        st.layer_exited = true;
        log_msg("cs2's connection ended: no more repeats of its last frame");
    }
}

#ifndef IDLE_FILL_TEST_HOOK
#define IDLE_FILL_TEST_HOOK() ((void)0)
#endif

// Present-lock removed the tick timer: without this a cs2 loading a map stalls the stream.
static gboolean on_idle_fill(gpointer user)
{
    (void)user;
    if (!st.playing || !st.present_locked || st.eos.sent_us) {
        return G_SOURCE_CONTINUE;
    }
    IDLE_FILL_TEST_HOOK();
    struct pollfd poke = { .fd = st.present_efd, .events = POLLIN };
    if (!st.last_buf || poll(&poke, 1, 0) != 0 || cs2_exited()) {
        return G_SOURCE_CONTINUE;
    }
    const gint64 now_us = g_get_monotonic_time();
    const guint64 steps = idle_fill_due(&st.idle, now_us);
    if (steps == 0) {
        return G_SOURCE_CONTINUE;
    }
    bool keep = false;
    GstBuffer *out = repeat_frame(&keep);
    st.idle_fills++;
    if (now_us - MAX(st.idle.present_us, st.silent_logged_us) >= 30 * G_TIME_SPAN_SECOND) {
        st.silent_logged_us = now_us;
        log_msg("cs2 has presented nothing for %" G_GINT64_FORMAT "s: repeating its last frame", (now_us - st.idle.present_us) / G_TIME_SPAN_SECOND);
    }
    if (!stamp_and_push(out, steps, keep, true)) {
        st.idle_src = 0;
        return G_SOURCE_REMOVE;
    }
    return G_SOURCE_CONTINUE;
}

// VKCAP_DEBUG: once a second, report present rate and mode so we can confirm 1:1
// present->frame locking and spot drops.
static gboolean on_debug_tick(gpointer user)
{
    (void)user;
    guint64 d = st.present_signals - st.dbg_last;
    st.dbg_last = st.present_signals;
    // presents/s counts grid slots under grid pacing (skipped=slots no frame came for);
    // read = wakeup -> frame copied + pushed, which the frame handoff waits on.
    const guint64 w = st.dbg_wakeups;
    log_msg("DEBUG %s: presents/s=%llu frames=%llu skipped=%llu read avg/max=%.1f/%.1fms (total=%llu)",
            st.present_locked ? "present-locked" : "timer-fallback",
            (unsigned long long)d, (unsigned long long)w, (unsigned long long)(d > w ? d - w : 0),
            w ? (double)st.dbg_read_us_sum / (double)w / 1000.0 : 0.0, (double)st.dbg_read_us_max / 1000.0,
            (unsigned long long)st.present_signals);
    st.dbg_wakeups = 0;
    st.dbg_read_us_sum = 0;
    st.dbg_read_us_max = 0;
    if (st.idle_fills > 0) {
        log_msg("DEBUG idle-fill: %llu repeats while cs2 was silent", (unsigned long long)st.idle_fills);
        st.idle_fills = 0;
    }
    if (st.fixed_ts && st.pts_frames > 0) {
        // Game time (presents/fps) vs wall-clock over the same frames. Negative =
        // render fell behind the pacing grid (a stall the layer couldn't catch up).
        // The clip renderer retimes the audio by the final figures (timing file).
        gint64 video_ms = (gint64)((st.pts_last - st.pts_first) / GST_MSECOND) + 1000 / st.fps;
        gint64 wall_ms  = (gint64)((st.pts_last_rt - st.pts_first_rt) / GST_MSECOND) + 1000 / st.fps;
        log_msg("DEBUG frame-pts: frames=%llu video=%" G_GINT64_FORMAT "ms wall=%" G_GINT64_FORMAT
                "ms drift=%+" G_GINT64_FORMAT "ms grid-reanchors=%llu",
                (unsigned long long)st.pts_frames, video_ms, wall_ms, video_ms - wall_ms,
                (unsigned long long)st.grid_reanchors);
    }
    return G_SOURCE_CONTINUE;
}

static void emit_flow_diag(const char *line) { log_msg("%s", line); }
static gboolean on_flow_diag_tick(gpointer user)
{
    (void)user;
    vkcap_flow_report(st.flow_diag, running_time_now(), emit_flow_diag);
    return G_SOURCE_CONTINUE;
}

static gboolean on_srt_diag_tick(gpointer user)
{
    (void)user;
    vkcap_srt_diag_report(st.srt_diag, emit_flow_diag);
    return G_SOURCE_CONTINUE;
}

// ---- TEST mode: log + dump one frame -------------------------------------
static void test_handle_frame(void)
{
    char fs[5]; fourcc_str(st.fourcc, fs);
    log_msg("TEXTURE #%llu: %dx%d fourcc=%s(0x%08x) modifier=0x%016llx nfd=%d "
            "stride0=%d offset0=%d flip=%d",
            (unsigned long long)st.frame_no, st.width, st.height, fs, st.fourcc,
            (unsigned long long)st.modifier, st.nfd, st.strides[0], st.offsets[0], st.flip);
    st.frame_no++;

    if (!st.map_ptr && st.nfd > 0 && st.fds[0] >= 0) {
        st.map_len = (size_t)st.strides[0] * (size_t)st.height + (size_t)st.offsets[0];
        st.map_ptr = mmap(NULL, st.map_len, PROT_READ, MAP_SHARED, st.fds[0], 0);
        if (st.map_ptr == MAP_FAILED) {
            st.map_ptr = NULL;
            log_msg("  mmap(fd0) FAILED: %s", strerror(errno));
        } else {
            log_msg("  mmap(fd0) OK (%zu bytes)", st.map_len);
            FILE *f = fopen(st.test_dump_path, "wb");
            if (f) {
                fwrite((uint8_t *)st.map_ptr + st.offsets[0], 1,
                       (size_t)st.strides[0] * (size_t)st.height, f);
                fclose(f);
                log_msg("  dumped one raw frame -> %s (%s %dx%d, view with: ffmpeg -f rawvideo "
                        "-pix_fmt bgra -s %dx%d -i %s frame.png)",
                        st.test_dump_path, fs, st.width, st.height, st.width, st.height,
                        st.test_dump_path);
            }
        }
    }

    if (--st.test_frames_left <= 0) {
        log_msg("TEST: captured enough — exiting. (host-map %s)",
                st.map_ptr ? "WORKS" : "did NOT work");
        g_main_loop_quit(st.loop);
    }
}

// ---- socket receive -------------------------------------------------------
static gboolean on_client_data(gint fd, GIOCondition cond, gpointer user)
{
    (void)user;
    if (cond & (G_IO_HUP | G_IO_ERR)) {
        log_msg("layer disconnected");
        goto drop;
    }

    uint8_t buf[CAPTURE_TEXTURE_DATA_SIZE];
    struct iovec io = { .iov_base = buf, .iov_len = sizeof(buf) };
    char cmsg_buf[CMSG_SPACE(sizeof(int)) * 4];
    struct msghdr msg = {0};
    msg.msg_iov = &io; msg.msg_iovlen = 1;
    msg.msg_control = cmsg_buf; msg.msg_controllen = sizeof(cmsg_buf);

    ssize_t n = recvmsg(fd, &msg, MSG_NOSIGNAL);
    if (n <= 0) {
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) return G_SOURCE_CONTINUE;
        log_msg("layer recvmsg ended (%zd): %s", n, n < 0 ? strerror(errno) : "eof");
        goto drop;
    }

    switch (buf[0]) {
    case CAPTURE_CLIENT_DATA_TYPE: {
        struct capture_client_data *cd = (void *)buf;
        cd->exe[sizeof(cd->exe) - 1] = '\0';
        log_msg("layer hello: exe='%s' -> capturing=1 (linear+map_host%s)", cd->exe,
                st.present_efd >= 0 ? ", requesting present-signal" : "");
        send_control(fd, true);
        break;
    }
    case CAPTURE_TEXTURE_DATA_TYPE: {
        struct capture_texture_data *td = (void *)buf;
        // collect fds passed via SCM_RIGHTS
        int got_fds[4] = {-1,-1,-1,-1};
        int nfd = 0;
        for (struct cmsghdr *c = CMSG_FIRSTHDR(&msg); c; c = CMSG_NXTHDR(&msg, c)) {
            if (c->cmsg_level == SOL_SOCKET && c->cmsg_type == SCM_RIGHTS) {
                nfd = (c->cmsg_len - CMSG_LEN(0)) / sizeof(int);
                if (nfd > 4) nfd = 4;
                memcpy(got_fds, CMSG_DATA(c), nfd * sizeof(int));
                break;
            }
        }
        if (!geometry_ok(td, nfd)) {
            log_msg("ignoring texture: bad geometry %dx%d stride0=%d nfd=%d",
                    td->width, td->height, td->strides[0], nfd);
            for (int i = 0; i < nfd; i++) if (got_fds[i] >= 0) close(got_fds[i]);
            break;
        }
        const bool resized = st.width != td->width || st.height != td->height || st.strides[0] != td->strides[0]
                             || st.fourcc != (uint32_t)td->format;
        // new shared texture -> drop the old mapping/fds
        release_frame();
        st.width = td->width; st.height = td->height; st.fourcc = (uint32_t)td->format;
        st.modifier = td->modifier; st.flip = td->flip != 0;
        memcpy(st.strides, td->strides, sizeof(st.strides));
        memcpy(st.offsets, td->offsets, sizeof(st.offsets));
        st.nfd = nfd;
        memcpy(st.fds, got_fds, sizeof(st.fds));
        st.caps_set = false; // geometry may have changed
        if (hud_mode() && resized && st.last_buf) {
            gst_buffer_unref(st.last_buf);
            st.last_buf = NULL;
            hud_compose_forget(&st.hud_comp);
            hud_cuda_forget(&st.hud_cuda);
            log_msg("new frame size or format (%dx%d): the held frame is dropped", st.width, st.height);
        }
        if (st.hud_on) {
            hud_layers_set_size(&st.hud, st.width, st.height);
        }

        if (st.test_mode) {
            test_handle_frame();
            break;
        }
        if (st.nfd < 1 || st.fds[0] < 0) break;
        // Frame-count PTS needs the layer's exact pacing: engage it only when the
        // layer echoes the rate we asked for (older layers send 0). Decided before
        // recording starts, then held for the whole capture.
        if (st.frame_ack && st.ack_fd >= 0) {
            // Once per texture (i.e. per swapchain), so the log shows which way it went.
            st.handoff = td->frame_ack != 0;
            log_msg(st.handoff ? "frame handoff ENGAGED (poke after the GPU copy lands; layer waits for our read)"
                               : "WARN: layer has no frame handoff (image predates it?) — reads can race the GPU copy");
        }
        if (st.frame_pts && !st.playing) {
            const bool paced = st.pace_fps > 0 && td->pace_fps == st.pace_fps
                               && (!st.pace_skip || td->pace_skip);
            if (paced != st.fixed_ts) {
                st.fixed_ts = paced;
                g_object_set(st.appsrc, "do-timestamp", paced ? FALSE : TRUE, NULL);
            }
            if (paced)
                log_msg("%s ENGAGED (layer paces at %dfps; frame-count PTS)",
                        st.pace_skip ? "grid pacing" : "fixed timestep", st.pace_fps);
            else
                log_msg("WARN: layer didn't confirm %dfps%s pacing (got %dfps%s) — wall-clock PTS",
                        st.pace_fps, st.pace_skip ? " grid" : "", td->pace_fps,
                        st.pace_skip && !td->pace_skip ? ", no grid support" : "");
        }
        if (st.zerocopy && st.cuda_import) {
            if (!cuda_import_texture(td)) {
                // Ask for the host-mapped image instead and upload from it; the layer
                // reinits and resends the texture.
                log_msg("WARN: zero-copy import unavailable — switching to the host-mapped image + CUDA upload");
                st.cuda_import = false;
                release_frame();
                send_control(fd, true);
                break;
            }
            st.have_frame = true;
            log_msg("zero-copy ENGAGED: shared image imported into CUDA (%dx%d, %llu bytes), GPU-to-GPU copies at %dfps",
                    st.width, st.height, (unsigned long long)td->mem_size, st.fps);
        } else {
            // host-map copy path: mmap the shared image so push_one_frame can sample it.
            st.map_len = (size_t)st.strides[0] * (size_t)st.height + (size_t)st.offsets[0];
            st.map_ptr = mmap(NULL, st.map_len, PROT_READ, MAP_SHARED, st.fds[0], 0);
            if (st.map_ptr == MAP_FAILED) {
                st.map_ptr = NULL;
                log_msg("ERROR: mmap(fd0) failed: %s", strerror(errno));
                break;
            }
            st.have_frame = true;
            log_msg("shared texture ready: %dx%d, sampling at %dfps", st.width, st.height, st.fps);
        }
        // Armed. push_one_frame flips the pipeline to PLAYING on the next tick /
        // present once the start gate is open, so audio starts with the first
        // recorded frame rather than with the layer handshake.
        signal_armed();
        break;
    }
    default:
        log_msg("unknown message type %u (%zd bytes)", buf[0], n);
        break;
    }
    return G_SOURCE_CONTINUE;

drop:
    layer_gone();
    release_frame();
    if (st.client_src) { g_source_remove(st.client_src); st.client_src = 0; }
    if (st.client_fd >= 0) { close(st.client_fd); st.client_fd = -1; }
    return G_SOURCE_REMOVE;
}

static gboolean on_listen(gint fd, GIOCondition cond, gpointer user)
{
    (void)cond; (void)user;
    int cfd = accept4(fd, NULL, NULL, SOCK_CLOEXEC | SOCK_NONBLOCK);
    if (cfd < 0) {
        if (errno != EAGAIN && errno != EWOULDBLOCK) log_msg("accept4: %s", strerror(errno));
        return G_SOURCE_CONTINUE;
    }
    if (st.client_fd >= 0) { // only one game at a time
        log_msg("second client connected — ignoring (already capturing)");
        close(cfd);
        return G_SOURCE_CONTINUE;
    }
    log_msg("layer connected (fd=%d)", cfd);
    st.client_fd = cfd;
    if (st.idle_fill) {
        follow_layer_process(cfd);
    }
    st.client_src = g_unix_fd_add(cfd, G_IO_IN | G_IO_HUP | G_IO_ERR, on_client_data, NULL);
    return G_SOURCE_CONTINUE;
}

// ---- shutdown -------------------------------------------------------------
// EOS for every source but appsrc, sent off the main loop. When the muxer is waiting
// on video, a live audio source sits blocked on a full queue holding its stream lock,
// and gst_element_send_event blocks until that clears; on the main loop that wedged
// everything (no EOS reached the video, the backstop timer never ran). appsrc's own
// EOS lets the muxer drain the audio, which unblocks the source and this thread.
static gpointer send_eos_to_other_sources(gpointer pipeline)
{
    GstIterator *it = gst_bin_iterate_sources(GST_BIN(pipeline));
    GValue v = G_VALUE_INIT;
    while (gst_iterator_next(it, &v) == GST_ITERATOR_OK) {
        GstElement *src = g_value_get_object(&v);
        if (src != GST_ELEMENT(st.appsrc))
            gst_element_send_event(src, gst_event_new_eos());
        g_value_reset(&v);
    }
    g_value_unset(&v);
    gst_iterator_free(it);
    gst_object_unref(pipeline);
    return NULL;
}

// Backstop in case EOS never reaches the bus (the EOS bus handler quits too).
static gboolean eos_backstop(gpointer user)
{
    (void)user;
    const gint64 now = g_get_monotonic_time();
    guint64 queued = 0;
    g_object_get(st.appsrc, "current-level-buffers", &queued, NULL);
    if (eos_drain_waiting(&st.eos, now, queued))
        return G_SOURCE_CONTINUE;
    log_msg("WARN: no EOS %" G_GINT64_FORMAT "ms after the stop signal (%" G_GUINT64_FORMAT
            " frames still queued), quitting: the mp4 is not finalized",
            (now - st.eos.sent_us) / G_TIME_SPAN_MILLISECOND, queued);
    g_main_loop_quit(st.loop);
    return G_SOURCE_REMOVE;
}

static gboolean on_sigint(gpointer user)
{
    (void)user;
    log_msg("SIGINT — sending EOS and finalizing");
    if (st.tick_src)    { g_source_remove(st.tick_src);    st.tick_src = 0; }
    if (st.present_src) { g_source_remove(st.present_src); st.present_src = 0; }
    if (st.idle_src) {
        g_source_remove(st.idle_src);
        st.idle_src = 0;
    }
    // No more reads: closing our ack end tells the layer to stop waiting on us now,
    // instead of timing out on every present until it notices the disconnect.
    if (st.ack_fd >= 0) { close(st.ack_fd); st.ack_fd = -1; st.handoff = false; }
    if (st.pipeline && st.playing) {
        if (st.eos.sent_us) return G_SOURCE_REMOVE;   // SIGINT and SIGTERM: EOS once
        // EOS the WHOLE pipeline (same as `gst-launch -e`) so BOTH the video appsrc
        // and the audio pulsesrc branch drain into qtmux and the moov atom is
        // written — EOS-ing only appsrc would leave audio open and truncate the mp4.
        guint64 queued = 0;
        g_object_get(st.appsrc, "current-level-buffers", &queued, NULL);
        eos_drain_start(&st.eos, g_get_monotonic_time(), queued);
        if (queued > 30)
            log_msg("EOS queued behind %" G_GUINT64_FORMAT " frames (the encode fell behind)",
                    queued);
        gst_app_src_end_of_stream(st.appsrc);   // queued behind the frames; never blocks
        g_thread_unref(g_thread_new("vkcap-eos", send_eos_to_other_sources, gst_object_ref(st.pipeline)));
        g_timeout_add(250, eos_backstop, NULL);
    } else {
        g_main_loop_quit(st.loop);
    }
    return G_SOURCE_REMOVE;
}

// A network or sound error says nothing about the GPU path; one from the elements between does.
static bool from_the_gpu_path(GstObject *src)
{
    if (!st.zerocopy || !GST_IS_ELEMENT(src)) {
        return false;
    }
    return src == GST_OBJECT(st.appsrc)
           || !(GST_OBJECT_FLAG_IS_SET(src, GST_ELEMENT_FLAG_SINK) || GST_OBJECT_FLAG_IS_SET(src, GST_ELEMENT_FLAG_SOURCE));
}

static gboolean on_bus(GstBus *bus, GstMessage *m, gpointer user)
{
    (void)bus; (void)user;
    switch (GST_MESSAGE_TYPE(m)) {
    case GST_MESSAGE_EOS:
        if (st.eos.sent_us && g_get_monotonic_time() - st.eos.sent_us > G_TIME_SPAN_SECOND)
            log_msg("pipeline EOS %" G_GINT64_FORMAT "ms after the stop signal",
                    (g_get_monotonic_time() - st.eos.sent_us) / G_TIME_SPAN_MILLISECOND);
        else
            log_msg("pipeline EOS");
        g_main_loop_quit(st.loop);
        break;
    case GST_MESSAGE_ERROR: {
        GError *e = NULL; gchar *dbg = NULL;
        gst_message_parse_error(m, &e, &dbg);
        log_msg("pipeline ERROR: %s | %s", e ? e->message : "?", dbg ? dbg : "");
        if (e) g_error_free(e); g_free(dbg);
        if (from_the_gpu_path(GST_MESSAGE_SRC(m))) {
            cuda_give_up("the pipeline failed with its frames on the GPU");
        }
        g_main_loop_quit(st.loop);
        break;
    }
    default: break;
    }
    return TRUE;
}

// ---- socket setup ---------------------------------------------------------
static int make_listen_socket(void)
{
    int fd = socket(PF_LOCAL, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0);
    if (fd < 0) { log_msg("socket: %s", strerror(errno)); return -1; }
    struct sockaddr_un addr = {0};
    addr.sun_family = AF_LOCAL;
    addr.sun_path[0] = '\0'; // abstract namespace
    memcpy(&addr.sun_path[1], SOCK_NAME, sizeof(SOCK_NAME) - 1);
    socklen_t len = offsetof(struct sockaddr_un, sun_path) + 1 + (sizeof(SOCK_NAME) - 1);
    if (bind(fd, (struct sockaddr *)&addr, len) < 0) {
        log_msg("bind %s: %s (another consumer/OBS already running?)", SOCK_NAME, strerror(errno));
        close(fd); return -1;
    }
    if (listen(fd, 1) < 0) { log_msg("listen: %s", strerror(errno)); close(fd); return -1; }
    return fd;
}

// HUD show/hide: read VKCAP_HUD_CTL ("1"/"0") and set the compositor HUD pad's
// alpha on change. (Unmapping the window would break the ximagesrc grab.)
static gboolean poll_hud_ctl(gpointer user)
{
    (void)user;
    if ((!st.hud_pad && !st.hud_on) || !st.hud_ctl_path) {
        return G_SOURCE_REMOVE;
    }
    FILE *f = fopen(st.hud_ctl_path, "r");
    if (!f) return G_SOURCE_CONTINUE;
    int c = fgetc(f);
    fclose(f);
    int v = (c == '0') ? 0 : (c == '1') ? 1 : st.hud_visible;
    if (v != st.hud_visible) {
        st.hud_visible = v;
        if (st.hud_pad) {
            g_object_set(st.hud_pad, "alpha", v ? 1.0 : 0.0, NULL);
            log_msg("hud overlay %s (compositor alpha)", v ? "shown" : "hidden");
        }
        if (st.hud_on) {
            st.hud.hidden = !v;
            log_msg("hud layers %s", v ? "shown" : "hidden");
        }
    }
    return G_SOURCE_CONTINUE;
}

int main(int argc, char **argv)
{
    st.test_mode = getenv("VKCAP_TEST") && atoi(getenv("VKCAP_TEST")) != 0;
    st.test_dump_path = getenv("VKCAP_TEST_DUMP"); if (!st.test_dump_path) st.test_dump_path = "/tmp/vkcap-frame.raw";
    st.test_frames_left = getenv("VKCAP_TEST_FRAMES") ? atoi(getenv("VKCAP_TEST_FRAMES")) : 5;
    st.fps = getenv("VKCAP_FPS") ? atoi(getenv("VKCAP_FPS")) : 60;
    if (st.fps <= 0) st.fps = 60;
    st.debug = getenv("VKCAP_DEBUG") && atoi(getenv("VKCAP_DEBUG")) != 0;
    // Zero-copy is opt-in (VKCAP_ZEROCOPY=1).
    { const char *z = getenv("VKCAP_ZEROCOPY"); st.zerocopy = z && atoi(z) != 0; }
    { const char *p = getenv("VKCAP_ZEROCOPY_OFF_FILE"); st.cuda_off_path = (p && *p) ? p : NULL; }
    // Black-frame hold defaults ON (host-map/composite path only — needs pixel
    // access; the zero-copy clip path doesn't read pixels). VKCAP_BLACK_HOLD=0 off.
    { const char *z = getenv("VKCAP_BLACK_HOLD"); st.hold_black = !z || atoi(z) != 0; }
    { const char *p = getenv("VKCAP_READY_FILE"); st.ready_path = (p && *p) ? (char *)p : NULL; }
    { const char *p = getenv("VKCAP_START_FILE"); st.start_path = (p && *p) ? (char *)p : NULL; }
    { const char *t = getenv("VKCAP_START_TIMEOUT_MS"); st.start_timeout_ms = t ? atoi(t) : 10000; }
    st.frame_pts = getenv("VKCAP_FRAME_PTS") && atoi(getenv("VKCAP_FRAME_PTS")) != 0;
    st.pace_fps  = getenv("VKCAP_PACE_FPS") ? atoi(getenv("VKCAP_PACE_FPS")) : 0;
    st.pace_skip = getenv("VKCAP_PACE_SKIP") && atoi(getenv("VKCAP_PACE_SKIP")) != 0;
    { const char *p = getenv("VKCAP_TIMING_FILE"); st.timing_path = (p && *p) ? p : NULL; }
    st.frame_ack = getenv("VKCAP_FRAME_ACK") && atoi(getenv("VKCAP_FRAME_ACK")) != 0;
    { const char *p = getenv("VKCAP_HUD_SURFACES"); st.hud_socket = (p && *p) ? p : NULL; }
    st.idle_fill = getenv("VKCAP_IDLE_FILL") && atoi(getenv("VKCAP_IDLE_FILL")) != 0;
    { const char *p = getenv("VKCAP_SNAPSHOT"); st.snap_path = (p && *p) ? p : NULL; }
    if (st.idle_fill && (st.ready_path || st.start_path || st.timing_path || (st.frame_pts && !st.pace_skip))) {
        log_msg("WARN: VKCAP_IDLE_FILL is for live capture only: off for this clip");
        st.idle_fill = false;
    }
    st.ack_fd = st.ack_peer = -1;
    for (int i = 0; i < 4; i++) st.fds[i] = -1;

    if (!st.test_mode) {
        if (argc < 2) {
            log_msg("usage: %s '<gstreamer pipeline with appsrc name=vksrc>'   (or VKCAP_TEST=1 %s)",
                    argv[0], argv[0]);
            return 2;
        }
        gst_init(&argc, &argv);
        if (st.zerocopy && !cuda_init()) {
            log_msg("WARN: zero-copy unavailable — host-map copy");
            st.zerocopy = false;
        }
        if (st.zerocopy && (st.hud_socket || st.idle_fill)) {
            const char *why = "";
            if (!hud_cuda_init(&st.hud_cuda, st.cuda_ctx, &why)) {
                log_msg("WARN: hud on the GPU: %s — the CPU blends it into a host-map copy", why);
                st.zerocopy = false;
            } else {
                mark_crashes();
            }
        }
        GError *err = NULL;
        // FATAL_ERRORS: a missing element must fail here so the shell falls back to
        // ximagesrc, not return a half-linked pipeline that limps to "not-linked".
        st.pipeline = gst_parse_launch_full(argv[1], NULL, GST_PARSE_FLAG_FATAL_ERRORS, &err);
        if (!st.pipeline) { log_msg("bad pipeline: %s", err ? err->message : "?"); return 2; }
        GstElement *src = gst_bin_get_by_name(GST_BIN(st.pipeline), "vksrc");
        if (!src) { log_msg("pipeline has no element named 'vksrc'"); return 2; }
        st.appsrc = GST_APP_SRC(src);
        // The shell tags the source capsfilter (vkcaps) with memory:CUDAMemory when it
        // asks for zero-copy: share our CUDA context with the pipeline's CUDA
        // elements, or, without CUDA, drop the feature so cudaupload uploads as before.
        if (st.zerocopy) {
            GstContext *ctx = gst_context_new_cuda_context(st.cuda_ctx);
            gst_element_set_context(st.pipeline, ctx);
            gst_context_unref(ctx);
        } else {
            GstElement *vkcaps = gst_bin_get_by_name(GST_BIN(st.pipeline), "vkcaps");
            if (vkcaps) {
                GstCaps *caps = NULL;
                g_object_get(vkcaps, "caps", &caps, NULL);
                if (caps) {
                    caps = gst_caps_make_writable(caps);
                    for (guint i = 0; i < gst_caps_get_size(caps); i++)
                        gst_caps_set_features(caps, i, NULL);   // system memory
                    g_object_set(vkcaps, "caps", caps, NULL);
                    gst_caps_unref(caps);
                }
                gst_object_unref(vkcaps);
            }
        }
        gst_app_src_set_stream_type(st.appsrc, GST_APP_STREAM_TYPE_STREAM);
        // do-timestamp stays on until the layer confirms pacing (see the texture handler).
        g_object_set(src, "is-live", TRUE, "format", GST_FORMAT_TIME, "do-timestamp", TRUE, NULL);
        if (st.frame_pts || st.pace_fps > 0)
            log_msg("%s requested: frame-pts=%d pace=%dfps", st.pace_skip ? "grid pacing" : "fixed timestep",
                    st.frame_pts, st.pace_fps);
        GstBus *bus = gst_element_get_bus(st.pipeline);
        gst_bus_add_watch(bus, on_bus, NULL);
        gst_object_unref(bus);
        if (st.hud_socket) {
            const char *isa = "";
            hud_layers_init(&st.hud, log_msg);
            st.hud.unmapping = hud_layer_unmapping;
            st.hud_comp.blend = hud_blend_row_best(&isa);
            st.hud_on = hud_layers_listen(&st.hud, st.hud_socket);
            if (st.hud_on) {
                log_msg("hud layers: listening on %s (blend %s)", st.hud_socket, st.zerocopy ? "cuda" : isa);
            } else {
                log_msg("WARN: hud layers: cannot listen on %s: %s — no HUD in this capture", st.hud_socket, strerror(errno));
            }
        }
        // HUD toggle: grab the compositor's HUD pad (sink_1) for poll_hud_ctl,
        // when a 'comp' element + VKCAP_HUD_CTL exist.
        const char *hud_ctl = getenv("VKCAP_HUD_CTL");
        if (hud_ctl && *hud_ctl) {
            GstElement *comp = gst_bin_get_by_name(GST_BIN(st.pipeline), "comp");
            if (comp) {
                st.hud_pad = gst_element_get_static_pad(comp, "sink_1");
                gst_object_unref(comp);
                if (st.hud_pad) {
                    st.hud_ctl_path = g_strdup(hud_ctl);
                    st.hud_visible = 1;   // stream.sh seeds the file to "1"
                    log_msg("hud toggle armed (compositor sink_1 alpha <- %s)", hud_ctl);
                } else {
                    log_msg("hud toggle: compositor 'comp' has no sink_1 pad — toggle disabled");
                }
            }
            if (st.hud_on && !st.hud_ctl_path) {
                st.hud_ctl_path = g_strdup(hud_ctl);
                st.hud_visible = 1;
                poll_hud_ctl(NULL);
                log_msg("hud toggle armed (layers <- %s)", hud_ctl);
            }
        }
        // READY (not PLAYING): we flip to PLAYING when the first frame arrives, so
        // the live pulsesrc audio starts together with video (no audio lead-in).
        st.flow_diag = vkcap_flow_start(st.pipeline,
            g_strcmp0(getenv("VKCAP_PIPELINE_DIAG"), "1") == 0);
        if (st.flow_diag) st.flow_diag_src = g_timeout_add_seconds(5, on_flow_diag_tick, NULL);
        st.srt_diag = vkcap_srt_diag_start(st.pipeline, getenv("VKCAP_SRT_DIAG_S"));
        if (st.srt_diag) g_timeout_add(st.srt_diag->interval_ms, on_srt_diag_tick, NULL);
        gst_element_set_state(st.pipeline, GST_STATE_READY);
    } else {
        log_msg("TEST mode: will log %d texture update(s), dump to %s, no encode",
                st.test_frames_left, st.test_dump_path);
    }

    st.listen_fd = make_listen_socket();
    if (st.listen_fd < 0) return 1;

    st.loop = g_main_loop_new(NULL, FALSE);
    st.listen_src = g_unix_fd_add(st.listen_fd, G_IO_IN, on_listen, NULL);
    g_unix_signal_add(SIGINT,  on_sigint, NULL);
    g_unix_signal_add(SIGTERM, on_sigint, NULL);
    if (!st.test_mode) {
        // Present-lock channel: an eventfd we hand the layer (via send_control's
        // SCM_RIGHTS). A patched layer pokes it per present -> on_present_signal
        // engages present-lock and disarms the timer below. Unpatched layer never
        // pokes -> timer path runs unchanged.
        st.present_efd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
        if (st.present_efd < 0)
            log_msg("WARN: eventfd failed (%s) — present-lock off, fps timer only", strerror(errno));
        else
            st.present_src = g_unix_fd_add(st.present_efd, G_IO_IN | G_IO_ERR, on_present_signal, NULL);
        if (st.frame_ack && st.present_efd >= 0) {
            int sv[2];
            if (socketpair(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0, sv) == 0) {
                st.ack_fd = sv[0];
                st.ack_peer = sv[1];
            } else {
                log_msg("WARN: ack socketpair failed (%s) — no frame handoff", strerror(errno));
            }
        }

        guint interval_ms = (guint)(1000 / st.fps);
        if (interval_ms < 1) interval_ms = 1;   // clamp: absurd VKCAP_FPS -> 0 -> busy loop
        st.tick_src = g_timeout_add(interval_ms, on_tick, NULL);
        if (st.hud_pad || (st.hud_on && st.hud_ctl_path)) {
            g_timeout_add(250, poll_hud_ctl, NULL);
        }
        if (st.debug)   g_timeout_add_seconds(1, on_debug_tick, NULL);
        if (st.idle_fill) {
            idle_fill_init(&st.idle, st.fps);
            st.idle_src = g_timeout_add(interval_ms, on_idle_fill, NULL);
        }
        if (st.snap_path) {
            g_timeout_add(250, poll_snapshot, NULL);
        }
    } else {
        // TEST mode always terminates: the layer may send texture metadata only
        // ONCE (then you sample asynchronously), so don't rely on the frame count.
        guint secs = getenv("VKCAP_TEST_SECS") ? (guint)atoi(getenv("VKCAP_TEST_SECS")) : 15;
        g_timeout_add_seconds(secs, (GSourceFunc)g_main_loop_quit, st.loop);
    }

    log_msg("listening on %s (test=%d fps=%d) — waiting for cs2's vkcapture layer",
            SOCK_NAME, st.test_mode, st.fps);
    g_main_loop_run(st.loop);

    // teardown
    if (st.flow_diag_src) g_source_remove(st.flow_diag_src);
    if (st.flow_diag) on_flow_diag_tick(NULL);
    if (st.timing_path && st.fixed_ts && st.pts_frames > 0) {
        // Video (game) span vs the wall-clock span the same frames took: the clip
        // renderer stretches the pulsesrc audio by wall/video so the two line up.
        FILE *f = fopen(st.timing_path, "w");
        if (f) {
            const GstClockTime frame = gst_util_uint64_scale(1, GST_SECOND, st.fps);
            fprintf(f, "frames=%llu fps=%d video_ns=%llu wall_ns=%llu reanchors=%llu\n",
                    (unsigned long long)st.pts_frames, st.fps,
                    (unsigned long long)(st.pts_last - st.pts_first + frame),
                    (unsigned long long)(st.pts_last_rt - st.pts_first_rt + frame),
                    (unsigned long long)st.pts_reanchors);
            fclose(f);
        }
    }
    if (st.last_buf) gst_buffer_unref(st.last_buf);
    if (st.hud_pad) gst_object_unref(st.hud_pad);
    g_free(st.hud_ctl_path);
    if (st.pipeline) {
        // A streaming thread that's still stuck must not hang the process: the shell
        // waits on our exit before it can probe (or retry) the segment.
        alarm(5);
        gst_element_set_state(st.pipeline, GST_STATE_NULL);
        vkcap_flow_free(st.flow_diag);
        gst_object_unref(st.pipeline);
    }
    release_frame();
    if (st.hud_on) {
        hud_layers_close(&st.hud);
    }
    hud_compose_free(&st.hud_comp);
    hud_cuda_free(&st.hud_cuda);
    if (st.cuda_stage && gst_cuda_context_push(st.cuda_ctx)) {
        CuMemFreeHost(st.cuda_stage);
        gst_cuda_context_pop(NULL);
    }
    if (st.layer_pidfd >= 0) {
        close(st.layer_pidfd);
    }
    if (st.frame_pool) {
        gst_buffer_pool_set_active(st.frame_pool, FALSE);
        gst_object_unref(st.frame_pool);
    }
    if (st.cuda_pool) { gst_buffer_pool_set_active(st.cuda_pool, FALSE); gst_object_unref(st.cuda_pool); }
    if (st.cuda_ctx) gst_object_unref(st.cuda_ctx);
    if (st.cuda_own_ctx) CuCtxDestroy(st.cuda_own_ctx);
    if (st.present_src) g_source_remove(st.present_src);
    if (st.present_efd >= 0) close(st.present_efd);
    if (st.ack_fd >= 0) close(st.ack_fd);
    if (st.ack_peer >= 0) close(st.ack_peer);
    if (st.client_fd >= 0) close(st.client_fd);
    if (st.listen_fd >= 0) close(st.listen_fd);
    log_msg("exit");
    return 0;
}
