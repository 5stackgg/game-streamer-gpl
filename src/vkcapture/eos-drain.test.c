#include <stdio.h>
#include "eos-drain.h"

// Monotonic time is far from 0 on a real node, so a start that drops its clock shows.
static gint64 at(gint64 ms) { return (100000 + ms) * G_TIME_SPAN_MILLISECOND; }

int main(void)
{
    EosDrain d;

    // A CPU encode still working through its backlog past EOS_STALL_MS must not be cut
    // off: the segment's mp4 is only written once EOS gets through.
    eos_drain_start(&d, at(0), 40);
    for (gint64 t = 250; t <= 7000; t += 250)
        g_assert_true(eos_drain_waiting(&d, at(t), 40 - t / 250));

    eos_drain_start(&d, at(0), 40);
    g_assert_true(eos_drain_waiting(&d, at(EOS_STALL_MS - 250), 40));
    g_assert_false(eos_drain_waiting(&d, at(EOS_STALL_MS), 40));

    eos_drain_start(&d, at(0), 40);
    g_assert_true(eos_drain_waiting(&d, at(3000), 30));
    g_assert_true(eos_drain_waiting(&d, at(3000 + EOS_STALL_MS - 250), 30));
    g_assert_false(eos_drain_waiting(&d, at(3000 + EOS_STALL_MS), 30));

    eos_drain_start(&d, at(0), 1000);
    for (gint64 t = 250; t < EOS_MAX_MS; t += 250)
        g_assert_true(eos_drain_waiting(&d, at(t), 1000 - t / 250));
    g_assert_false(eos_drain_waiting(&d, at(EOS_MAX_MS), 1000 - EOS_MAX_MS / 250));

    puts("PASS: a draining backlog is waited on, a stuck one quits after the stall, and the cap holds");
    return 0;
}
