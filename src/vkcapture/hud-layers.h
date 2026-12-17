#pragma once
#include <errno.h>
#include <fcntl.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>
#include <glib.h>
#include <glib-unix.h>

#include "hud-surface.h"
#include "hud-blend.h"

#define HUD_LAYERS_CONNS 8
#define HUD_LAYERS_MSG_MAX 512
#ifndef HUD_LAYERS_HELLO_MS
#define HUD_LAYERS_HELLO_MS 5000
#endif
#define HUD_LAYERS_BACKOFF_MS 1000
#ifndef HUD_LAYERS_STARTED
#define HUD_LAYERS_STARTED(fd) hud_layers_started(fd)
#endif
#define HUD_LAYERS_SEALS (F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL)

typedef struct HudLayers HudLayers;

typedef struct {
    HudLayers *owner;
    int fd;
    guint src;
    guint hello_src;
    int index;
    bool mapped;
    bool held;
    uint64_t gen;
    uint64_t started;
    int sent_width;
    int sent_height;
    struct hud_surface_view view;
} HudConn;

struct HudLayers {
    int listen_fd;
    guint listen_src;
    guint backoff_src;
    bool refusing[HUD_SURFACE_LAYERS];
    HudConn conns[HUD_LAYERS_CONNS];
    int width;
    int height;
    uint64_t next_gen;
    bool hidden;
    void (*log)(const char *fmt, ...);
    void (*unmapping)(const uint8_t *base);
};

static inline uint64_t hud_layers_now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

/* When the process at the other end started, in clock ticks since boot; 0 when unknown. */
static inline uint64_t hud_layers_started(int fd)
{
    struct ucred peer = { 0 };
    socklen_t len = sizeof(peer);
    if (getsockopt(fd, SOL_SOCKET, SO_PEERCRED, &peer, &len) != 0 || peer.pid <= 0) {
        return 0;
    }
    char name[32], stat[512];
    snprintf(name, sizeof(name), "/proc/%d/stat", (int)peer.pid);
    const int f = open(name, O_RDONLY | O_CLOEXEC);
    if (f < 0) {
        return 0;
    }
    const ssize_t n = read(f, stat, sizeof(stat) - 1);
    close(f);
    if (n <= 0) {
        return 0;
    }
    stat[n] = '\0';
    const char *p = strrchr(stat, ')');
    for (int field = 2; p && field < 22; field++) {
        p = strchr(p + 1, ' ');
    }
    return p ? strtoull(p + 1, NULL, 10) : 0;
}

static inline void hud_layers_unmap(HudConn *c)
{
    if (c->mapped) {
        if (c->owner->unmapping) {
            c->owner->unmapping(c->view.base);
        }
        munmap(c->view.base, c->view.len);
    }
    c->mapped = false;
    c->held = false;
    c->index = -1;
    memset(&c->view, 0, sizeof(c->view));
}

static inline void hud_layers_drop(HudConn *c, const char *why)
{
    if (c->fd < 0) {
        return;
    }
    if (why && c->index >= 0 && c->owner->log) {
        c->owner->log("hud layer %d dropped: %s", c->index, why);
    }
    hud_layers_unmap(c);
    if (c->src) {
        g_source_remove(c->src);
    }
    if (c->hello_src) {
        g_source_remove(c->hello_src);
    }
    close(c->fd);
    c->src = 0;
    c->hello_src = 0;
    c->fd = -1;
    c->sent_width = 0;
    c->sent_height = 0;
}

static inline void hud_layers_send_size(HudConn *c)
{
    HudLayers *L = c->owner;
    if (!c->mapped || L->width <= 0 || L->height <= 0) {
        return;
    }
    if (c->sent_width == L->width && c->sent_height == L->height) {
        return;
    }
    char msg[96];
    const int n = snprintf(msg, sizeof(msg), "{\"t\":\"size\",\"width\":%d,\"height\":%d}", L->width, L->height);
    if (send(c->fd, msg, (size_t)n, MSG_DONTWAIT | MSG_NOSIGNAL) == n) {
        c->sent_width = L->width;
        c->sent_height = L->height;
    }
}

static inline void hud_layers_set_size(HudLayers *L, int width, int height)
{
    L->width = width;
    L->height = height;
    for (int i = 0; i < HUD_LAYERS_CONNS; i++) {
        if (L->conns[i].fd >= 0) {
            hud_layers_send_size(&L->conns[i]);
        }
    }
}

static inline const char *hud_layers_json_value(const char *json, const char *key)
{
    const size_t klen = strlen(key);
    for (const char *p = strchr(json, '"'); p; p = strchr(p + 1, '"')) {
        if (strncmp(p + 1, key, klen) != 0 || p[1 + klen] != '"') {
            continue;
        }
        const char *v = p + 2 + klen;
        while (*v == ' ' || *v == '\t' || *v == '\n' || *v == '\r') {
            v++;
        }
        if (*v != ':') {
            continue;
        }
        v++;
        while (*v == ' ' || *v == '\t' || *v == '\n' || *v == '\r') {
            v++;
        }
        return v;
    }
    return NULL;
}

static inline bool hud_layers_json_uint(const char *json, const char *key, uint32_t max, uint32_t *out)
{
    const char *v = hud_layers_json_value(json, key);
    if (!v || *v < '0' || *v > '9') {
        return false;
    }
    uint64_t n = 0;
    while (*v >= '0' && *v <= '9') {
        n = n * 10 + (uint64_t)(*v - '0');
        if (n > max) {
            return false;
        }
        v++;
    }
    *out = (uint32_t)n;
    return true;
}

static inline bool hud_layers_json_is(const char *json, const char *key, const char *want)
{
    const char *v = hud_layers_json_value(json, key);
    const size_t wlen = strlen(want);
    return v && v[0] == '"' && strncmp(v + 1, want, wlen) == 0 && v[1 + wlen] == '"';
}

static inline const char *hud_layers_map(int fd, uint32_t index, uint32_t width, uint32_t height, struct hud_surface_view *v)
{
    const int seals = fcntl(fd, F_GET_SEALS);
    if (seals < 0 || (seals & HUD_LAYERS_SEALS) != HUD_LAYERS_SEALS) {
        return "memfd is not sealed against shrinking and growing";
    }
    struct stat sb;
    if (fstat(fd, &sb) != 0 || sb.st_size <= 0) {
        return "memfd has no size";
    }
    if ((uint64_t)sb.st_size > HUD_SURFACE_MAX_BYTES) {
        return "memfd larger than the cap";
    }
    void *base = mmap(NULL, (size_t)sb.st_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (base == MAP_FAILED) {
        return "mmap failed";
    }
    const char *why = hud_surface_check(v, base, (size_t)sb.st_size, index, width, height);
    if (why) {
        munmap(base, (size_t)sb.st_size);
    }
    return why;
}

static inline void hud_layers_close_fds(const int *fds, int n)
{
    for (int i = 0; i < n; i++) {
        close(fds[i]);
    }
}

static inline gboolean hud_layers_on_message(gint fd, GIOCondition cond, gpointer user)
{
    HudConn *c = user;
    HudLayers *L = c->owner;
    char buf[HUD_LAYERS_MSG_MAX + 1];
    char cbuf[CMSG_SPACE(sizeof(int) * 4)];
    struct iovec io = { .iov_base = buf, .iov_len = HUD_LAYERS_MSG_MAX };
    struct msghdr msg = { .msg_iov = &io, .msg_iovlen = 1, .msg_control = cbuf, .msg_controllen = sizeof(cbuf) };
    const ssize_t n = recvmsg(fd, &msg, MSG_DONTWAIT | MSG_CMSG_CLOEXEC);
    int fds[4];
    int nfds = 0;
    if (n >= 0) {
        for (struct cmsghdr *cm = CMSG_FIRSTHDR(&msg); cm; cm = CMSG_NXTHDR(&msg, cm)) {
            if (cm->cmsg_level != SOL_SOCKET || cm->cmsg_type != SCM_RIGHTS) {
                continue;
            }
            const int k = (int)((cm->cmsg_len - CMSG_LEN(0)) / sizeof(int));
            for (int i = 0; i < k && nfds < 4; i++) {
                memcpy(&fds[nfds++], CMSG_DATA(cm) + (size_t)i * sizeof(int), sizeof(int));
            }
        }
    }
    if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) {
        return G_SOURCE_CONTINUE;
    }
    if (n <= 0) {
        hud_layers_close_fds(fds, nfds);
        c->src = 0;
        hud_layers_drop(c, (cond & (G_IO_HUP | G_IO_ERR)) || n == 0 ? "producer closed its socket" : "socket error");
        return G_SOURCE_REMOVE;
    }
    if (msg.msg_flags & (MSG_TRUNC | MSG_CTRUNC)) {
        hud_layers_close_fds(fds, nfds);
        c->src = 0;
        hud_layers_drop(c, "message too large");
        return G_SOURCE_REMOVE;
    }
    buf[n] = '\0';
    if (!hud_layers_json_is(buf, "t", "layer")) {
        hud_layers_close_fds(fds, nfds);
        return G_SOURCE_CONTINUE;
    }
    uint32_t index = 0, width = 0, height = 0;
    const char *why = NULL;
    if (!hud_layers_json_uint(buf, "index", 0xFFFFFFFFu, &index) || index >= HUD_SURFACE_LAYERS) {
        why = "bad layer index";
    } else if (!hud_layers_json_uint(buf, "width", HUD_SURFACE_MAX_DIM, &width)
               || !hud_layers_json_uint(buf, "height", HUD_SURFACE_MAX_DIM, &height)) {
        why = "bad size";
    } else if (nfds != 1) {
        why = "layer message needs exactly one memfd";
    }
    struct hud_surface_view view;
    memset(&view, 0, sizeof(view));
    if (!why) {
        why = hud_layers_map(fds[0], index, width, height, &view);
    }
    hud_layers_close_fds(fds, nfds);
    if (why) {
        c->src = 0;
        c->index = (int)index;
        hud_layers_drop(c, why);
        return G_SOURCE_REMOVE;
    }
    HudConn *holder = NULL;
    for (int i = 0; i < HUD_LAYERS_CONNS; i++) {
        HudConn *o = &L->conns[i];
        if (o != c && o->fd >= 0 && o->mapped && o->index == (int)index) {
            holder = o;
        }
    }
    if (holder && c->started < holder->started && hud_surface_fresh(&holder->view, hud_layers_now_ns())) {
        munmap(view.base, view.len);
        c->src = 0;
        hud_layers_unmap(c);
        hud_layers_drop(c, NULL);
        if (!L->refusing[index] && L->log) {
            L->log("hud layer %d: an older process keeps claiming it, keeping the newer one's", (int)index);
        }
        L->refusing[index] = true;
        return G_SOURCE_REMOVE;
    }
    L->refusing[index] = false;
    hud_layers_unmap(c);
    if (holder) {
        hud_layers_drop(holder, "replaced by a newer producer");
    }
    if (c->hello_src) {
        g_source_remove(c->hello_src);
        c->hello_src = 0;
    }
    c->view = view;
    c->mapped = true;
    c->index = (int)index;
    c->gen = ++L->next_gen;
    c->sent_width = 0;
    c->sent_height = 0;
    if (L->log) {
        L->log("hud layer %d attached (%ux%u)", c->index, width, height);
    }
    hud_layers_send_size(c);
    return G_SOURCE_CONTINUE;
}

static inline gboolean hud_layers_no_hello(gpointer user)
{
    HudConn *c = user;
    c->hello_src = 0;
    hud_layers_drop(c, NULL);
    return G_SOURCE_REMOVE;
}

static inline gboolean hud_layers_on_accept(gint fd, GIOCondition cond, gpointer user);

static inline gboolean hud_layers_listen_again(gpointer user)
{
    HudLayers *L = user;
    L->backoff_src = 0;
    L->listen_src = g_unix_fd_add(L->listen_fd, G_IO_IN, hud_layers_on_accept, L);
    return G_SOURCE_REMOVE;
}

static inline gboolean hud_layers_on_accept(gint fd, GIOCondition cond, gpointer user)
{
    (void)cond;
    HudLayers *L = user;
    const int cfd = accept4(fd, NULL, NULL, SOCK_CLOEXEC | SOCK_NONBLOCK);
    if (cfd < 0) {
        if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR || errno == ECONNABORTED) {
            return G_SOURCE_CONTINUE;
        }
        if (L->log) {
            L->log("hud layers: accept failed (%s), trying again in %d ms", strerror(errno), HUD_LAYERS_BACKOFF_MS);
        }
        L->listen_src = 0;
        L->backoff_src = g_timeout_add(HUD_LAYERS_BACKOFF_MS, hud_layers_listen_again, L);
        return G_SOURCE_REMOVE;
    }
    for (int i = 0; i < HUD_LAYERS_CONNS; i++) {
        HudConn *c = &L->conns[i];
        if (c->fd < 0) {
            c->fd = cfd;
            c->started = HUD_LAYERS_STARTED(cfd);
            c->index = -1;
            c->src = g_unix_fd_add(cfd, G_IO_IN | G_IO_HUP | G_IO_ERR, hud_layers_on_message, c);
            c->hello_src = g_timeout_add(HUD_LAYERS_HELLO_MS, hud_layers_no_hello, c);
            return G_SOURCE_CONTINUE;
        }
    }
    if (L->log) {
        L->log("hud layers: too many producers, refusing one");
    }
    close(cfd);
    return G_SOURCE_CONTINUE;
}

static inline void hud_layers_init(HudLayers *L, void (*log)(const char *fmt, ...))
{
    memset(L, 0, sizeof(*L));
    L->listen_fd = -1;
    L->log = log;
    for (int i = 0; i < HUD_LAYERS_CONNS; i++) {
        L->conns[i].owner = L;
        L->conns[i].fd = -1;
        L->conns[i].index = -1;
    }
}

static inline bool hud_layers_listen(HudLayers *L, const char *socket_path)
{
    struct sockaddr_un addr = { .sun_family = AF_UNIX };
    if (strlen(socket_path) >= sizeof(addr.sun_path)) {
        return false;
    }
    strcpy(addr.sun_path, socket_path);
    const int fd = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC | SOCK_NONBLOCK, 0);
    if (fd < 0) {
        return false;
    }
    unlink(socket_path);
    if (bind(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0 || chmod(socket_path, 0600) != 0 || listen(fd, 4) != 0) {
        close(fd);
        return false;
    }
    L->listen_fd = fd;
    L->listen_src = g_unix_fd_add(fd, G_IO_IN, hud_layers_on_accept, L);
    return true;
}

static inline void hud_layers_close(HudLayers *L)
{
    for (int i = 0; i < HUD_LAYERS_CONNS; i++) {
        hud_layers_drop(&L->conns[i], NULL);
    }
    if (L->listen_src) {
        g_source_remove(L->listen_src);
        L->listen_src = 0;
    }
    if (L->backoff_src) {
        g_source_remove(L->backoff_src);
        L->backoff_src = 0;
    }
    if (L->listen_fd >= 0) {
        close(L->listen_fd);
        L->listen_fd = -1;
    }
}

static inline int hud_layers_hold(HudLayers *L, uint32_t width, uint32_t height, uint64_t now_ns, HudLayerFrame *out)
{
    int n = 0;
    if (L->hidden) {
        return 0;
    }
    for (int index = 0; index < (int)HUD_SURFACE_LAYERS; index++) {
        for (int i = 0; i < HUD_LAYERS_CONNS; i++) {
            HudConn *c = &L->conns[i];
            if (c->fd < 0 || !c->mapped || c->index != index) {
                continue;
            }
            if (c->view.width != width || c->view.height != height || !hud_surface_fresh(&c->view, now_ns)) {
                continue;
            }
            uint64_t published = 0;
            const int slot = hud_surface_acquire(&c->view, HUD_SURFACE_LANE_CAPTURE, &published);
            if (slot < 0) {
                continue;
            }
            c->held = true;
            out[n].pixels = hud_surface_pixels(&c->view, slot);
            out[n].coverage = hud_surface_coverage(&c->view, slot);
            out[n].gen = c->gen;
            out[n].published = published;
            out[n].base = c->view.base;
            out[n].len = c->view.len;
            n++;
        }
    }
    return n;
}

static inline void hud_layers_release(HudLayers *L)
{
    for (int i = 0; i < HUD_LAYERS_CONNS; i++) {
        HudConn *c = &L->conns[i];
        if (c->held && c->mapped) {
            hud_surface_release(&c->view, HUD_SURFACE_LANE_CAPTURE);
        }
        c->held = false;
    }
}
