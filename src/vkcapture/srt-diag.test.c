#include <stdio.h>
#include <string.h>
#include "srt-diag.h"

static GString *emitted;
static void emit(const char *line) { g_string_assign(emitted, line); }

static GstStructure *stats(gint64 sent, gint lost, gint retrans, gint dropped)
{
    return gst_structure_new("application/x-srt-statistics",
        "packets-sent", G_TYPE_INT64, sent,
        "packets-sent-lost", G_TYPE_INT, lost,
        "packets-retransmitted", G_TYPE_INT, retrans,
        "packets-sent-dropped", G_TYPE_INT, dropped,
        "bytes-sent", G_TYPE_UINT64, (guint64)sent * 1316,
        "negotiated-latency-ms", G_TYPE_INT, 1000,
        "rtt-ms", G_TYPE_DOUBLE, 0.42, NULL);
}

static void assert_line(VkcapSrtDiag *d, GstStructure *s, const char *expected)
{
    GString *line = g_string_new(NULL);
    gboolean ok = vkcap_srt_diag_line(d, s, line);
    if (expected) {
        g_assert_true(ok);
        g_assert_cmpstr(line->str, ==, expected);
    } else {
        g_assert_false(ok);
    }
    g_string_free(line, TRUE);
    gst_structure_free(s);
}

static GstElement *parse(const char *description)
{
    GError *error = NULL;
    GstElement *pipeline = gst_parse_launch(description, &error);
    g_assert_no_error(error); g_assert_nonnull(pipeline);
    return pipeline;
}

static gint64 field(const char *line, const char *name)
{
    const char *at = strstr(line, name);
    g_assert_nonnull(at);
    return g_ascii_strtoll(at + strlen(name), NULL, 10);
}

int main(int argc, char **argv)
{
    gst_init(&argc, &argv);
    emitted = g_string_new(NULL);

    VkcapSrtDiag d = {0};
    assert_line(&d, gst_structure_new("application/x-srt-statistics",
                                      "bytes-sent-total", G_TYPE_UINT64, (guint64)0, NULL), NULL);
    assert_line(&d, stats(15000, 12, 12, 0),
                "SRT-DIAG: rtt=0.4ms latency=1000ms sent=15000 lost=12 retrans=12 dropped=0 "
                "(total lost=12 retrans=12 dropped=0)");
    assert_line(&d, stats(30000, 15, 14, 1),
                "SRT-DIAG: rtt=0.4ms latency=1000ms sent=15000 lost=3 retrans=2 dropped=1 "
                "(total lost=15 retrans=14 dropped=1)");
    assert_line(&d, stats(500, 0, 0, 0),
                "SRT-DIAG: rtt=0.4ms latency=1000ms sent=500 lost=0 retrans=0 dropped=0 "
                "(total lost=0 retrans=0 dropped=0)");

    GstElement *tx = parse("videotestsrc is-live=true ! video/x-raw,width=320,height=180,framerate=30/1 ! "
        "x264enc tune=zerolatency speed-preset=ultrafast key-int-max=30 ! h264parse ! mpegtsmux alignment=7 ! "
        "srtsink uri=srt://127.0.0.1:47011 latency=1000 auto-reconnect=false");
    g_assert_null(vkcap_srt_diag_start(tx, NULL));
    g_assert_null(vkcap_srt_diag_start(tx, "0"));
    GstElement *plain = parse("videotestsrc ! fakesink");
    g_assert_null(vkcap_srt_diag_start(plain, "15"));
    gst_object_unref(plain);
    VkcapSrtDiag *live = vkcap_srt_diag_start(tx, "0.2");
    g_assert_nonnull(live);
    g_assert_cmpuint(live->interval_ms, ==, 200);

    // A sender's latency wins over a lower one at the receiver: SRT takes the larger.
    GstElement *rx = parse("srtsrc uri=\"srt://:47011?mode=listener\" latency=120 ! fakesink sync=false");
    g_assert_cmpint(gst_element_set_state(rx, GST_STATE_PLAYING), !=, GST_STATE_CHANGE_FAILURE);
    g_assert_cmpint(gst_element_set_state(tx, GST_STATE_PLAYING), !=, GST_STATE_CHANGE_FAILURE);
    g_usleep(2500000);
    vkcap_srt_diag_report(live, emit);
    puts(emitted->str);
    g_assert_true(g_str_has_prefix(emitted->str, "SRT-DIAG: rtt="));
    g_assert_nonnull(strstr(emitted->str, " latency=1000ms "));
    g_assert_cmpint(field(emitted->str, " sent="), >, 0);
    gint64 first = live->sent;
    g_usleep(1000000);
    vkcap_srt_diag_report(live, emit);
    puts(emitted->str);
    g_assert_cmpint(field(emitted->str, " sent="), ==, live->sent - first);
    g_assert_cmpint(live->sent, >, first);

    gst_element_set_state(tx, GST_STATE_NULL);
    gst_element_set_state(rx, GST_STATE_NULL);
    gst_object_unref(live->sink);
    g_free(live);
    gst_object_unref(tx);
    gst_object_unref(rx);
    g_string_free(emitted, TRUE);
    puts("srt-diag: ok");
    return 0;
}
