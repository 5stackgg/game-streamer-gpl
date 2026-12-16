// The sender's view of its SRT connection, from srtsink's stats property.
#pragma once
#include <gst/gst.h>

typedef struct {
    GstElement *sink;
    guint interval_ms;
    gint64 sent, lost, retrans, dropped;
} VkcapSrtDiag;

// srtsink mixes int, int64 and uint64 counters.
static gboolean vkcap_srt_field(const GstStructure *s, const char *name, gdouble *out)
{
    const GValue *v = gst_structure_get_value(s, name);
    if (!v) return FALSE;
    GValue d = G_VALUE_INIT;
    g_value_init(&d, G_TYPE_DOUBLE);
    gboolean ok = g_value_transform(v, &d);
    if (ok) *out = g_value_get_double(&d);
    g_value_unset(&d);
    return ok;
}

// The pipeline's srtsink, sampled every `seconds`. NULL without either.
static VkcapSrtDiag *vkcap_srt_diag_start(GstElement *pipeline, const char *seconds)
{
    gdouble s = seconds ? g_ascii_strtod(seconds, NULL) : 0;
    if (!(s > 0)) return NULL;
    GstElement *sink = NULL;
    GstIterator *it = gst_bin_iterate_recurse(GST_BIN(pipeline));
    GValue value = G_VALUE_INIT;
    while (!sink && gst_iterator_next(it, &value) == GST_ITERATOR_OK) {
        GstElement *e = g_value_get_object(&value);
        GstElementFactory *factory = gst_element_get_factory(e);
        if (factory && g_strcmp0(gst_plugin_feature_get_name(GST_PLUGIN_FEATURE(factory)), "srtsink") == 0)
            sink = gst_object_ref(e);
        g_value_reset(&value);
    }
    if (G_IS_VALUE(&value)) g_value_unset(&value);
    gst_iterator_free(it);
    if (!sink) return NULL;
    VkcapSrtDiag *d = g_new0(VkcapSrtDiag, 1);
    d->sink = sink;
    d->interval_ms = MAX(1u, (guint)(s * 1000));
    return d;
}

// One SRT-DIAG line: packets sent, reported lost, resent and given up on since the
// last line, then the totals. FALSE while the stats hold no connection.
static gboolean vkcap_srt_diag_line(VkcapSrtDiag *d, const GstStructure *s, GString *out)
{
    gdouble sent = 0, lost = 0, retrans = 0, dropped = 0, rtt = 0, latency = 0;
    if (!vkcap_srt_field(s, "packets-sent", &sent) || !vkcap_srt_field(s, "packets-sent-lost", &lost) ||
        !vkcap_srt_field(s, "packets-retransmitted", &retrans) ||
        !vkcap_srt_field(s, "packets-sent-dropped", &dropped))
        return FALSE;
    vkcap_srt_field(s, "rtt-ms", &rtt);
    vkcap_srt_field(s, "negotiated-latency-ms", &latency);
    gint64 now[4] = {(gint64)sent, (gint64)lost, (gint64)retrans, (gint64)dropped};
    gint64 *last[4] = {&d->sent, &d->lost, &d->retrans, &d->dropped};
    gint64 since[4];
    for (int i = 0; i < 4; i++) {
        since[i] = now[i] >= *last[i] ? now[i] - *last[i] : now[i];
        *last[i] = now[i];
    }
    g_string_printf(out,
                    "SRT-DIAG: rtt=%.1fms latency=%.0fms sent=%" G_GINT64_FORMAT " lost=%" G_GINT64_FORMAT
                    " retrans=%" G_GINT64_FORMAT " dropped=%" G_GINT64_FORMAT " (total lost=%" G_GINT64_FORMAT
                    " retrans=%" G_GINT64_FORMAT " dropped=%" G_GINT64_FORMAT ")",
                    rtt, latency, since[0], since[1], since[2], since[3], now[1], now[2], now[3]);
    return TRUE;
}

static void vkcap_srt_diag_report(VkcapSrtDiag *d, void (*emit)(const char *))
{
    if (!d) return;
    GstStructure *s = NULL;
    g_object_get(d->sink, "stats", &s, NULL);
    if (!s) return;
    GString *line = g_string_new(NULL);
    if (vkcap_srt_diag_line(d, s, line)) emit(line->str);
    g_string_free(line, TRUE);
    gst_structure_free(s);
}
