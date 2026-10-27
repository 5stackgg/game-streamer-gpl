#pragma once
#include <glib.h>

// EOS queues behind the frames appsrc still holds, and a software encode that can't keep
// the rate (x264 on the few capture cores) builds seconds of them: a flat 5s quit threw
// the whole segment away, since qtmux faststart writes nothing before EOS. So wait while
// that backlog goes down, and quit once it has been stuck for EOS_STALL_MS, or at
// EOS_MAX_MS: with the teardown's alarm(5) on top, that stays inside the 20s
// stop_clip_capture gives us before kill -9.
#define EOS_STALL_MS 5000
#define EOS_MAX_MS   9500

typedef struct {
    gint64  sent_us;
    gint64  moved_us;
    guint64 queued;
} EosDrain;

static void eos_drain_start(EosDrain *d, gint64 now_us, guint64 queued)
{
    d->sent_us = d->moved_us = now_us;
    d->queued = queued;
}

static gboolean eos_drain_waiting(EosDrain *d, gint64 now_us, guint64 queued)
{
    if (queued < d->queued) {
        d->queued = queued;
        d->moved_us = now_us;
    }
    return now_us - d->moved_us < EOS_STALL_MS * G_TIME_SPAN_MILLISECOND &&
           now_us - d->sent_us < EOS_MAX_MS * G_TIME_SPAN_MILLISECOND;
}
