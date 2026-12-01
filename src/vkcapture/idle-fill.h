#pragma once
#include <stdbool.h>
#include <stdint.h>

#define IDLE_FILL_SILENT_SLOTS 3

typedef struct {
    int64_t fps;
    int64_t present_us;
    uint64_t filled;
    int64_t carry;
    bool restarted;
} IdleFill;

static inline void idle_fill_init(IdleFill *f, int fps)
{
    f->fps = fps > 0 ? fps : 60;
    f->present_us = 0;
    f->filled = 0;
    f->carry = 0;
    f->restarted = false;
}

static inline void idle_fill_restart(IdleFill *f)
{
    f->restarted = f->present_us != 0;
}

/* Fills claim only slots that were over, so a poke that counts no more slots than they did is a restarted grid. */
static inline uint64_t idle_fill_present(IdleFill *f, int64_t now_us, uint64_t slots)
{
    uint64_t steps = slots;
    if (f->filled > 0 || f->restarted) {
        uint64_t through = slots;
        if (f->restarted || slots <= f->filled) {
            const int64_t gap = (now_us - f->present_us) * f->fps + f->carry;
            through = (uint64_t)(gap / 1000000);
            f->carry = gap % 1000000;
        }
        steps = through > f->filled ? through - f->filled : 1;
    }
    f->present_us = now_us;
    f->filled = 0;
    f->restarted = false;
    return steps;
}

static inline uint64_t idle_fill_due(IdleFill *f, int64_t now_us)
{
    if (f->present_us == 0 || now_us <= f->present_us) {
        return 0;
    }
    const uint64_t elapsed = (uint64_t)((now_us - f->present_us) * f->fps / 1000000);
    if (elapsed < IDLE_FILL_SILENT_SLOTS || elapsed - 1 <= f->filled) {
        return 0;
    }
    const uint64_t steps = elapsed - 1 - f->filled;
    f->filled = elapsed - 1;
    return steps;
}
