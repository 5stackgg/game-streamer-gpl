#define _GNU_SOURCE
#include <dirent.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#include <sys/resource.h>
#define HUD_LAYERS_HELLO_MS 300
#include <stdint.h>
static uint64_t next_started = 1000;
#define HUD_LAYERS_STARTED(fd) ((void)hud_layers_started(fd), next_started)
#include "hud-layers.h"

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); exit(1); } } while (0)

static char sock_path[256];

static void test_log(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "  [layers] ");
    vfprintf(stderr, fmt, ap);
    fprintf(stderr, "\n");
    va_end(ap);
}

static void pump(void)
{
    for (int i = 0; i < 50; i++) {
        while (g_main_context_iteration(NULL, FALSE)) {
        }
        usleep(1000);
    }
}

typedef struct {
    int fd;
    int memfd;
    uint8_t *base;
    size_t len;
    uint32_t w, h;
} Producer;

typedef void (*Spoil)(struct hud_surface_header *h);

static struct hud_surface_header *hdr(Producer *p)
{
    return (struct hud_surface_header *)(void *)p->base;
}

static Producer producer_make(uint32_t index, uint32_t w, uint32_t h, bool seal, Spoil spoil)
{
    Producer p = { .fd = -1, .w = w, .h = h };
    p.len = (size_t)hud_surface_bytes(w, h);
    p.memfd = memfd_create("hud-test", MFD_CLOEXEC | MFD_ALLOW_SEALING);
    CHECK(p.memfd >= 0);
    CHECK(ftruncate(p.memfd, (off_t)p.len) == 0);
    p.base = mmap(NULL, p.len, PROT_READ | PROT_WRITE, MAP_SHARED, p.memfd, 0);
    CHECK(p.base != MAP_FAILED);
    struct hud_surface_header *x = hdr(&p);
    memcpy(x->magic, HUD_SURFACE_MAGIC, 8);
    x->version = 1;
    x->layer = index;
    x->width = w;
    x->height = h;
    x->stride = w * 4;
    x->tile = 32;
    x->slots = 4;
    x->coverage_bytes = hud_surface_coverage_bytes(w, h);
    x->heartbeat_ns = hud_layers_now_ns();
    for (int i = 0; i < 4; i++) {
        x->lanes[i] = HUD_SURFACE_LANE_FREE;
        x->pixel_offset[i] = HUD_SURFACE_HEADER_BYTES + (uint64_t)i * w * 4 * h;
        x->coverage_offset[i] = HUD_SURFACE_HEADER_BYTES + 4ull * w * 4 * h + (uint64_t)i * x->coverage_bytes;
    }
    if (spoil) {
        spoil(x);
    }
    if (seal) {
        CHECK(fcntl(p.memfd, F_ADD_SEALS, F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL) == 0);
    }
    return p;
}

static int producer_connect(void)
{
    const int fd = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
    struct sockaddr_un a = { .sun_family = AF_UNIX };
    strcpy(a.sun_path, sock_path);
    CHECK(connect(fd, (struct sockaddr *)&a, sizeof(a)) == 0);
    return fd;
}

static void send_with_fd(int sock, const char *json, int fd)
{
    struct iovec io = { .iov_base = (void *)json, .iov_len = strlen(json) };
    char cbuf[CMSG_SPACE(sizeof(int))];
    struct msghdr m = { .msg_iov = &io, .msg_iovlen = 1 };
    if (fd >= 0) {
        m.msg_control = cbuf;
        m.msg_controllen = sizeof(cbuf);
        struct cmsghdr *c = CMSG_FIRSTHDR(&m);
        c->cmsg_level = SOL_SOCKET;
        c->cmsg_type = SCM_RIGHTS;
        c->cmsg_len = CMSG_LEN(sizeof(int));
        memcpy(CMSG_DATA(c), &fd, sizeof(int));
    }
    CHECK(sendmsg(sock, &m, MSG_NOSIGNAL) == (ssize_t)strlen(json));
}

static Producer producer_attach(uint32_t index, uint32_t w, uint32_t h)
{
    Producer p = producer_make(index, w, h, true, NULL);
    p.fd = producer_connect();
    char msg[128];
    snprintf(msg, sizeof(msg), "{\"t\":\"layer\",\"index\":%u,\"width\":%u,\"height\":%u}", index, w, h);
    send_with_fd(p.fd, msg, p.memfd);
    pump();
    return p;
}

static void producer_free(Producer *p)
{
    if (p->fd >= 0) {
        close(p->fd);
    }
    munmap(p->base, p->len);
    close(p->memfd);
    p->fd = -1;
}

static bool read_reply(int fd, char *out, size_t cap)
{
    const ssize_t n = recv(fd, out, cap - 1, MSG_DONTWAIT);
    if (n <= 0) {
        return false;
    }
    out[n] = '\0';
    return true;
}

static bool closed_by_peer(int fd)
{
    char b[64];
    return recv(fd, b, sizeof(b), MSG_DONTWAIT | MSG_PEEK) == 0;
}

static void publish(Producer *p, uint64_t seq, uint32_t slot, uint32_t tile_bit)
{
    struct hud_surface_header *x = hdr(p);
    memset(p->base + x->coverage_offset[slot], 0, x->coverage_bytes);
    p->base[x->coverage_offset[slot] + tile_bit / 8] |= (uint8_t)(1u << (tile_bit % 8));
    x->heartbeat_ns = hud_layers_now_ns();
    __atomic_store_n(&x->published, (seq << 2) | slot, __ATOMIC_SEQ_CST);
}

static int count_fds(void)
{
    int n = 0;
    DIR *d = opendir("/proc/self/fd");
    while (d && readdir(d)) {
        n++;
    }
    if (d) {
        closedir(d);
    }
    return n;
}

static void spoil_layer(struct hud_surface_header *h) { h->layer = 0; }
static void spoil_offset(struct hud_surface_header *h) { h->pixel_offset[2] = 1ull << 40; }

static void refused(const char *what, Producer p, const char *msg, int send_fd)
{
    p.fd = producer_connect();
    send_with_fd(p.fd, msg, send_fd == -2 ? p.memfd : send_fd);
    pump();
    printf("  refused: %s\n", what);
    CHECK(closed_by_peer(p.fd));
    producer_free(&p);
}

static void empty_messages_leak_no_fd(void)
{
    const int before = count_fds();
    for (int i = 0; i < 20; i++) {
        const int fd = producer_connect();
        const int m = memfd_create("x", MFD_CLOEXEC);
        send_with_fd(fd, "", m);
        close(m);
        pump();
        CHECK(closed_by_peer(fd));
        close(fd);
    }
    CHECK(count_fds() == before);
}

static void a_full_fd_table_does_not_spin(HudLayers *L)
{
    const int client = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
    int taken[256];
    int n = 0;
    struct rlimit old, low;
    getrlimit(RLIMIT_NOFILE, &old);
    low = old;
    low.rlim_cur = 128;
    setrlimit(RLIMIT_NOFILE, &low);
    while (n < 256 && (taken[n] = dup(0)) >= 0) {
        n++;
    }
    struct sockaddr_un a = { .sun_family = AF_UNIX };
    strcpy(a.sun_path, sock_path);
    CHECK(connect(client, (struct sockaddr *)&a, sizeof(a)) == 0);
    int turns = 0;
    const uint64_t t0 = hud_layers_now_ns();
    while (hud_layers_now_ns() - t0 < 300000000ull) {
        if (g_main_context_iteration(NULL, FALSE)) {
            turns++;
        }
        usleep(100);
    }
    printf("  full fd table: %d main loop turns in 300 ms\n", turns);
    CHECK(turns < 10);
    for (int i = 0; i < n; i++) {
        close(taken[i]);
    }
    setrlimit(RLIMIT_NOFILE, &old);
    bool accepted = false;
    for (int i = 0; i < 30 && !accepted; i++) {
        pump();
        for (int k = 0; k < HUD_LAYERS_CONNS; k++) {
            accepted = accepted || L->conns[k].fd >= 0;
        }
    }
    CHECK(accepted);
    close(client);
    pump();
}

static void silent_clients_give_their_slots_back(void)
{
    int silent[HUD_LAYERS_CONNS];
    for (int i = 0; i < HUD_LAYERS_CONNS; i++) {
        silent[i] = producer_connect();
        pump();
    }
    for (int i = 0; i < 10; i++) {
        pump();
    }
    for (int i = 0; i < HUD_LAYERS_CONNS; i++) {
        CHECK(closed_by_peer(silent[i]));
        close(silent[i]);
    }
    Producer p = producer_attach(2, 640, 384);
    char reply[256];
    CHECK(read_reply(p.fd, reply, sizeof(reply)));
    for (int i = 0; i < 10; i++) {
        pump();
    }
    CHECK(!closed_by_peer(p.fd));
    producer_free(&p);
    pump();
}

static int log_lines;
static void counting_log(const char *fmt, ...)
{
    (void)fmt;
    log_lines++;
}

static bool closed_after_its_mail(int fd)
{
    char b[64];
    ssize_t n;
    while ((n = recv(fd, b, sizeof(b), MSG_DONTWAIT)) > 0) {
    }
    return n == 0;
}

static Producer producer_started(uint64_t started)
{
    const uint64_t was = next_started;
    next_started = started;
    Producer p = producer_attach(2, 640, 384);
    next_started = was;
    return p;
}

static void the_newest_process_keeps_a_layer(HudLayers *L)
{
    Producer older = producer_started(100), newer = producer_started(200);
    CHECK(closed_after_its_mail(older.fd));
    hdr(&newer)->heartbeat_ns = hud_layers_now_ns();
    L->log = counting_log;
    log_lines = 0;
    for (int i = 0; i < 20; i++) {
        Producer again = producer_started(100);
        CHECK(closed_after_its_mail(again.fd));
        producer_free(&again);
    }
    CHECK(log_lines <= 1);
    CHECK(!closed_after_its_mail(newer.fd));
    L->log = test_log;
    HudLayerFrame held[HUD_SURFACE_LAYERS];
    publish(&newer, 3, 2, 0);
    CHECK(hud_layers_hold(L, 640, 384, hud_layers_now_ns(), held) == 1);
    hud_layers_release(L);

    Producer itself = producer_started(200);
    CHECK(closed_after_its_mail(newer.fd));
    hdr(&itself)->heartbeat_ns = hud_layers_now_ns();
    Producer next = producer_started(300);
    CHECK(closed_after_its_mail(itself.fd));

    hdr(&next)->heartbeat_ns = hud_layers_now_ns() - 3000000000ull;
    Producer takes_over = producer_started(100);
    CHECK(closed_after_its_mail(next.fd));
    CHECK(!closed_after_its_mail(takes_over.fd));
    producer_free(&older);
    producer_free(&newer);
    producer_free(&itself);
    producer_free(&next);
    producer_free(&takes_over);
    pump();
}

static void a_process_start_is_read_from_proc(void)
{
    int pair[2];
    CHECK(socketpair(AF_UNIX, SOCK_SEQPACKET, 0, pair) == 0);
    const uint64_t mine = hud_layers_started(pair[0]);
    close(pair[0]);
    close(pair[1]);
    struct timespec up;
    clock_gettime(CLOCK_BOOTTIME, &up);
    const uint64_t now = (uint64_t)up.tv_sec * (uint64_t)sysconf(_SC_CLK_TCK);
    printf("  this process started at tick %llu of %llu\n", (unsigned long long)mine, (unsigned long long)now);
    CHECK(mine > 0 && mine <= now + 200);
    CHECK(hud_layers_started(-1) == 0);
}

/* The blend walks a layer by the frame's size: of a smaller one it would read what is behind it. */
static void a_layer_of_another_size_is_never_held(HudLayers *L, Producer *p)
{
    const uint32_t others[][2] = { { 640, 192 }, { 160, 192 }, { 320, 384 }, { 320, 96 }, { 640, 384 }, { 160, 96 }, { 352, 192 }, { 320, 224 },
                                  { 640, 96 }, { 160, 384 }, { 319, 192 }, { 320, 191 } };
    HudLayerFrame held[HUD_SURFACE_LAYERS];
    for (size_t i = 0; i < sizeof(others) / sizeof(others[0]); i++) {
        CHECK(hud_layers_hold(L, others[i][0], others[i][1], hud_layers_now_ns(), held) == 0);
        CHECK(hdr(p)->lanes[0] == HUD_SURFACE_LANE_FREE);
    }
    CHECK(hud_layers_hold(L, 320, 192, hud_layers_now_ns(), held) == 1);
    hud_layers_release(L);
}

int main(void)
{
    char dir[] = "/tmp/hud-layers-test.XXXXXX";
    CHECK(mkdtemp(dir) != NULL);
    snprintf(sock_path, sizeof(sock_path), "%s/surface.sock", dir);
    HudLayers L;
    hud_layers_init(&L, test_log);
    CHECK(hud_layers_listen(&L, sock_path));
    struct stat sb;
    CHECK(stat(sock_path, &sb) == 0 && (sb.st_mode & 0777) == 0600);
    const int fds_at_start = count_fds();
    char reply[256];
    HudLayerFrame held[HUD_SURFACE_LAYERS];

    Producer hud = producer_attach(2, 320, 192);
    CHECK(!read_reply(hud.fd, reply, sizeof(reply)));
    hud_layers_set_size(&L, 320, 192);
    CHECK(read_reply(hud.fd, reply, sizeof(reply)));
    CHECK(strcmp(reply, "{\"t\":\"size\",\"width\":320,\"height\":192}") == 0);
    hud_layers_set_size(&L, 320, 192);
    CHECK(!read_reply(hud.fd, reply, sizeof(reply)));

    CHECK(hud_layers_hold(&L, 320, 192, hud_layers_now_ns(), held) == 0);
    publish(&hud, 1, 1, 3);
    CHECK(hud_layers_hold(&L, 320, 192, hud_layers_now_ns(), held) == 1);
    CHECK(hdr(&hud)->lanes[0] == 1);
    CHECK(held[0].pixels == L.conns[0].view.base + hdr(&hud)->pixel_offset[1]);
    CHECK(held[0].published == ((1ull << 2) | 1));
    CHECK(hud_surface_tile_covered(held[0].coverage, 10, 3, 0));
    hud_layers_release(&L);
    CHECK(hdr(&hud)->lanes[0] == HUD_SURFACE_LANE_FREE);

    a_layer_of_another_size_is_never_held(&L, &hud);

    L.hidden = true;
    CHECK(hud_layers_hold(&L, 320, 192, hud_layers_now_ns(), held) == 0);
    L.hidden = false;

    hdr(&hud)->heartbeat_ns = hud_layers_now_ns() - 2500000000ull;
    CHECK(hud_layers_hold(&L, 320, 192, hud_layers_now_ns(), held) == 0);
    CHECK(hdr(&hud)->lanes[0] == HUD_SURFACE_LANE_FREE);
    hdr(&hud)->heartbeat_ns = hud_layers_now_ns();
    CHECK(hud_layers_hold(&L, 320, 192, hud_layers_now_ns(), held) == 1);
    hud_layers_release(&L);

    Producer web = producer_attach(0, 320, 192);
    CHECK(read_reply(web.fd, reply, sizeof(reply)));
    publish(&web, 4, 0, 0);
    CHECK(hud_layers_hold(&L, 320, 192, hud_layers_now_ns(), held) == 2);
    CHECK(held[0].pixels == L.conns[1].view.base + hdr(&web)->pixel_offset[0]);
    CHECK(held[1].published == ((1ull << 2) | 1));
    hud_layers_release(&L);

    hud_layers_set_size(&L, 640, 384);
    CHECK(read_reply(hud.fd, reply, sizeof(reply)) && strstr(reply, "\"width\":640"));
    CHECK(read_reply(web.fd, reply, sizeof(reply)) && strstr(reply, "\"height\":384"));
    CHECK(hud_layers_hold(&L, 640, 384, hud_layers_now_ns(), held) == 0);
    Producer hud2 = producer_make(2, 640, 384, true, NULL);
    char msg[128];
    snprintf(msg, sizeof(msg), "{\"t\":\"layer\",\"index\":2,\"width\":640,\"height\":384}");
    send_with_fd(hud.fd, msg, hud2.memfd);
    pump();
    CHECK(!closed_by_peer(hud.fd));
    CHECK(read_reply(hud.fd, reply, sizeof(reply)) && strstr(reply, "\"width\":640"));
    publish(&hud2, 9, 3, 0);
    CHECK(hud_layers_hold(&L, 640, 384, hud_layers_now_ns(), held) == 1);
    CHECK(held[0].published == ((9ull << 2) | 3));
    hud_layers_release(&L);
    CHECK(hdr(&hud)->lanes[0] == HUD_SURFACE_LANE_FREE);

    Producer newer = producer_attach(2, 640, 384);
    publish(&newer, 1, 0, 0);
    CHECK(closed_by_peer(hud.fd));
    CHECK(hud_layers_hold(&L, 640, 384, hud_layers_now_ns(), held) == 1);
    CHECK(held[0].published == ((1ull << 2) | 0));
    hud_layers_release(&L);

    close(newer.fd);
    newer.fd = -1;
    pump();
    CHECK(hud_layers_hold(&L, 640, 384, hud_layers_now_ns(), held) == 0);

    refused("bad index", producer_make(2, 640, 384, true, NULL), "{\"t\":\"layer\",\"index\":5,\"width\":640,\"height\":384}", -2);
    refused("index past the header", producer_make(2, 640, 384, true, spoil_layer), "{\"t\":\"layer\",\"index\":2,\"width\":640,\"height\":384}", -2);
    refused("offsets out of bounds", producer_make(2, 640, 384, true, spoil_offset), "{\"t\":\"layer\",\"index\":2,\"width\":640,\"height\":384}", -2);
    refused("unsealed memfd", producer_make(2, 640, 384, false, NULL), "{\"t\":\"layer\",\"index\":2,\"width\":640,\"height\":384}", -2);
    refused("size differs from the memfd", producer_make(2, 640, 384, true, NULL), "{\"t\":\"layer\",\"index\":2,\"width\":641,\"height\":384}", -2);
    refused("no memfd", producer_make(2, 640, 384, true, NULL), "{\"t\":\"layer\",\"index\":2,\"width\":640,\"height\":384}", -1);
    char big[700];
    memset(big, ' ', sizeof(big));
    memcpy(big, "{\"t\":\"layer\",\"index\":2,\"width\":640,\"height\":384", 47);
    big[sizeof(big) - 2] = '}';
    big[sizeof(big) - 1] = '\0';
    refused("oversized message", producer_make(2, 640, 384, true, NULL), big, -2);
    CHECK(hud_layers_hold(&L, 640, 384, hud_layers_now_ns(), held) == 0);

    const int quiet = producer_connect();
    send_with_fd(quiet, "{\"t\":\"ping\"}", -1);
    pump();
    CHECK(!closed_by_peer(quiet));

    int extra[HUD_LAYERS_CONNS + 2];
    int open_conns = 0;
    for (int i = 0; i < HUD_LAYERS_CONNS + 2; i++) {
        extra[i] = producer_connect();
        while (g_main_context_iteration(NULL, FALSE)) {
        }
    }
    for (int i = 0; i < HUD_LAYERS_CONNS + 2; i++) {
        open_conns += !closed_by_peer(extra[i]);
        close(extra[i]);
    }
    CHECK(open_conns == HUD_LAYERS_CONNS - 2);
    close(quiet);
    pump();

    producer_free(&hud);
    producer_free(&hud2);
    producer_free(&web);
    producer_free(&newer);
    pump();
    for (int i = 0; i < HUD_LAYERS_CONNS; i++) {
        CHECK(L.conns[i].fd < 0 && !L.conns[i].mapped);
    }
    CHECK(count_fds() == fds_at_start);
    empty_messages_leak_no_fd();
    a_full_fd_table_does_not_spin(&L);
    silent_clients_give_their_slots_back();
    the_newest_process_keeps_a_layer(&L);
    a_process_start_is_read_from_proc();
    CHECK(count_fds() == fds_at_start);
    hud_layers_close(&L);
    unlink(sock_path);
    rmdir(dir);
    puts("PASS: producers attach over SEQPACKET with a sealed memfd, get the capture size, and a bad, stale, hidden, replaced or crashed layer is not drawn");
    return 0;
}
