#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include "idle-fill.h"

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); exit(1); } } while (0)

#define FPS 60
#ifndef IDLE_FILL_GUARD
#define IDLE_FILL_GUARD true
#endif
#define SLOT_NS (1000000000LL / FPS)
#define MS 1000000LL
#define SLOTS_US(n) (((n) * 1000000LL + FPS - 1) / FPS)

static uint64_t rng;
static double uniform(void)
{
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return (double)(rng >> 11) * (1.0 / 9007199254740992.0);
}

/* stamp_and_push's grid-paced stamps. */
typedef struct {
    int64_t base, last_pts, lag_min, slew, max_lead, max_lag;
    uint64_t frames;
    int window, slews, reanchors;
} Stamps;

static void stamp(Stamps *s, int64_t rt, uint64_t steps, bool fill)
{
    if (s->frames == 0) {
        s->base = rt;
    }
    s->frames += steps < 1 ? 1 : steps;
    int64_t pts = s->base + (int64_t)(s->frames - 1) * SLOT_NS;
    const int64_t lag = rt - pts;
    if (s->window == 0 || lag < s->lag_min) {
        s->lag_min = lag;
    }
    if (!fill && ++s->window >= 30) {
        if (s->lag_min > 2 * SLOT_NS) {
            s->base += s->lag_min;
            pts += s->lag_min;
            s->reanchors++;
        } else if (s->lag_min < -2 * SLOT_NS) {
            s->slew = s->lag_min;
            s->slews++;
        }
        s->window = 0;
    }
    if (s->slew < 0) {
        const int64_t step = s->slew > -(SLOT_NS / 10) ? s->slew : -(SLOT_NS / 10);
        s->base += step;
        pts += step;
        s->slew -= step;
        s->lag_min -= step;
    }
    CHECK(s->frames <= 1 || pts > s->last_pts);
    s->last_pts = pts;
    if (pts - rt > s->max_lead) {
        s->max_lead = pts - rt;
    }
    if (rt - pts > s->max_lag) {
        s->max_lag = rt - pts;
    }
}

typedef struct {
    const char *name;
    double hitch;
    int64_t lo, hi;
    double lead_frames, lag_frames;
    bool restart;
    int burst;
} Traffic;

typedef struct {
    bool fill, guard;
    int64_t tick_ns;
    double stall;
    int64_t stall_ns;
} Consumer;

/* The layer's capture_pace_present with pace_skip against a consumer whose main loop can
 * stall: pokes add up in the eventfd, a late timer fires once. restart: a long gap rebuilds
 * the swapchain, so its first present counts one slot for the whole gap. */
static Stamps drive(const Traffic *t, const Consumer *c, uint64_t seed, int secs)
{
    Stamps s = { 0 };
    IdleFill f;
    idle_fill_init(&f, FPS);
    rng = seed;
    int64_t pace_next = 0, ready = 1005 * MS, at = 0, now = 1000 * MS;
    uint64_t slots = 0, pending = 0;
    int64_t tick = now + (int64_t)(uniform() * (double)c->tick_ns);
    const int64_t end = now + (int64_t)secs * 1000 * MS;
    int since = 0;
    bool have = false;
    while (now < end) {
        while (true) {
            if (!have) {
                slots = 1;
                if (pace_next == 0 || (t->restart && ready - pace_next > 250 * MS)) {
                    at = ready;
                    pace_next = ready + SLOT_NS;
                } else if (ready >= pace_next) {
                    const int64_t missed = (ready - pace_next) / SLOT_NS;
                    slots = 1 + (uint64_t)missed;
                    pace_next += (missed + 1) * SLOT_NS;
                    at = ready;
                } else {
                    at = pace_next;
                    pace_next += SLOT_NS;
                }
                int64_t render = t->lo + (int64_t)(uniform() * (double)(t->hi - t->lo));
                if (uniform() < t->hitch) {
                    render = 34 * MS + (int64_t)(uniform() * 16.0 * MS);
                }
                if (t->burst && ++since % t->burst) {
                    render = 8 * MS;
                }
                ready = at + render;
                have = true;
            }
            if (at > now) {
                break;
            }
            pending += slots;
            have = false;
        }
        const bool due = c->fill && tick <= now;
        if (due) {
            tick = now + c->tick_ns;
            const uint64_t steps = c->guard && pending ? 0 : idle_fill_due(&f, now / 1000);
            if (steps) {
                stamp(&s, now, steps, true);
            }
        }
        if (pending) {
            stamp(&s, now, c->fill ? idle_fill_present(&f, now / 1000, pending) : pending, false);
            pending = 0;
        }
        int64_t wake = at + (int64_t)(uniform() * 300000.0);
        if (c->fill && tick < wake) {
            wake = tick;
        }
        now = wake > now ? wake : now;
        if (uniform() < c->stall) {
            now += (int64_t)(uniform() * (double)c->stall_ns);
        }
    }
    return s;
}

static Stamps worst_of(const Traffic *t, Consumer c, int secs)
{
    const int64_t ticks[] = { 16 * MS, 17 * MS, 5 * MS };
    Stamps w = { 0 };
    for (uint64_t seed = 1; seed <= 20; seed++) {
        for (size_t k = 0; k < sizeof(ticks) / sizeof(ticks[0]); k++) {
            c.tick_ns = ticks[k];
            const Stamps s = drive(t, &c, seed * 88172645463325252ull + 1, secs);
            w.max_lead = s.max_lead > w.max_lead ? s.max_lead : w.max_lead;
            w.max_lag = s.max_lag > w.max_lag ? s.max_lag : w.max_lag;
            w.slews += s.slews;
            w.reanchors += s.reanchors;
        }
    }
    return w;
}

int main(void)
{
    const Traffic traffic[] = {
        { "steady 60 fps", 0, 8 * MS, 12 * MS, 1, 1, false, 0 },
        { "steady 36-44 ms (25 fps)", 0, 36 * MS, 44 * MS, 1, 4, false, 0 },
        { "steady 45-55 ms (20 fps)", 0, 45 * MS, 55 * MS, 1, 4, false, 0 },
        { "60 fps with 2 hitches a second", 2.0 / 60, 8 * MS, 12 * MS, 1, 4, false, 0 },
        { "30-200 ms apart", 0, 30 * MS, 200 * MS, 1, 4, false, 0 },
        { "1.5-2.5 s silences", 0, 1500 * MS, 2500 * MS, 2, 4, false, 0 },
        { "a map load every second, then play", 0, 1500 * MS, 2500 * MS, 2, 5, true, 60 },
        { "0.3-0.9 s swapchain rebuilds, then play", 0, 300 * MS, 900 * MS, 2, 5, true, 40 },
        { "only swapchain rebuilds, nothing between", 0, 1500 * MS, 2500 * MS, 2, 7, true, 0 },
    };
    const struct { const char *name; double stall; int64_t ns; } stalls[] = {
        { "prompt reads", 0, 0 },
        { "reads up to 60 ms late", 0.02, 60 * MS },
    };
    bool ok = true;
    for (size_t k = 0; k < sizeof(stalls) / sizeof(stalls[0]); k++) {
        printf("  %s\n", stalls[k].name);
        for (size_t i = 0; i < sizeof(traffic) / sizeof(traffic[0]); i++) {
            const Consumer with = { .fill = true, .guard = IDLE_FILL_GUARD, .stall = stalls[k].stall, .stall_ns = stalls[k].ns };
            const Consumer without = { .stall = stalls[k].stall, .stall_ns = stalls[k].ns };
            const Stamps s = worst_of(&traffic[i], with, 60), base = worst_of(&traffic[i], without, 60);
            const double lead = (double)s.max_lead / SLOT_NS, lag = (double)s.max_lag / SLOT_NS;
            const double slack = (double)stalls[k].ns / SLOT_NS;
            const double lead_max = traffic[i].lead_frames + (double)base.max_lead / SLOT_NS;
            const bool good = lead <= lead_max + 0.05 && lag <= traffic[i].lag_frames + slack + 0.05;
            printf("    %s %-42s lead %.1f (limit %.1f)  lag %.1f (limit %.1f)  %d slews, %d re-anchors | no fill: lead %.1f lag %.1f\n",
                   good ? "ok  " : "FAIL", traffic[i].name, lead, lead_max, lag, traffic[i].lag_frames + slack, s.slews, s.reanchors,
                   (double)base.max_lead / SLOT_NS, (double)base.max_lag / SLOT_NS);
            ok = ok && good;
        }
    }
    CHECK(ok);

    IdleFill f;
    const int64_t t0 = 5000000000LL;
    idle_fill_init(&f, FPS);
    CHECK(idle_fill_due(&f, t0 + SLOTS_US(10)) == 0);
    CHECK(idle_fill_present(&f, t0, 1) == 1);
    CHECK(idle_fill_due(&f, t0 + SLOTS_US(3) - 1) == 0);
    CHECK(idle_fill_due(&f, t0 + SLOTS_US(3)) == 2);
    CHECK(idle_fill_due(&f, t0 + SLOTS_US(4) - 1) == 0);
    CHECK(idle_fill_due(&f, t0 + SLOTS_US(6)) == 3);
    CHECK(idle_fill_present(&f, t0 + SLOTS_US(6) + 1, 6) == 1);
    CHECK(idle_fill_present(&f, t0 + SLOTS_US(7), 1) == 1);

    idle_fill_init(&f, FPS);
    idle_fill_restart(&f);
    CHECK(idle_fill_present(&f, t0, 1) == 1);
    idle_fill_restart(&f);
    CHECK(idle_fill_present(&f, t0 + SLOTS_US(300), 1) == 300);
    CHECK(idle_fill_present(&f, t0 + SLOTS_US(300) + 1, 2) == 2);
    CHECK(idle_fill_due(&f, t0 + SLOTS_US(310)) == 8);
    idle_fill_restart(&f);
    CHECK(idle_fill_present(&f, t0 + SLOTS_US(400), 1) == 91);

    const int64_t half_hour = 1800LL * 1000000;
    uint64_t filled = 0;
    idle_fill_init(&f, FPS);
    CHECK(idle_fill_present(&f, t0, 1) == 1);
    for (int64_t t = 0; t <= half_hour; t += 16000) {
        filled += idle_fill_due(&f, t0 + t);
    }
    printf("  half an hour of silence: %llu slots filled of %d\n", (unsigned long long)filled, 1800 * FPS);
    CHECK(filled == 1800 * FPS - 1);
    CHECK(idle_fill_present(&f, t0 + half_hour + 1, 1800 * FPS) == 1);
    puts("PASS: only slots that are over are filled, so the stamps stay on the clock at every frame rate");
    return 0;
}
