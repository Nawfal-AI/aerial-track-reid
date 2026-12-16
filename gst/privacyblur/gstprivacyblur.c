/*
 * privacyblur: GStreamer video filter that pixelates the region outside (or inside) a polygon.
 *
 * Properties
 *   polygon      "x,y;x,y;x,y;..." vertices in pixels, or in 0..1 when normalized=true
 *   normalized   interpret polygon coordinates as fractions of the frame size
 *   mode         outside (default): blur everything outside the polygon, keep the property visible
 *                inside: blur the polygon, for example a neighbour window that must never be shown
 *   block-size   pixelation block in pixels (default 16). Pixelation cannot be reversed like a light blur.
 *   enabled      false makes the element a pass through
 *
 * Supported formats: RGB, BGR, RGBA, BGRA, RGBx, BGRx, GRAY8. Processing is in place, no copy.
 * With no polygon the element passes frames through unchanged.
 * The polygon can be changed while the pipeline runs (for example from the drone pose).
 */
#ifdef HAVE_CONFIG_H
#include "config.h"
#endif
#include <gst/gst.h>
#include <gst/video/video.h>
#include <gst/video/gstvideofilter.h>
#include <stdlib.h>
#include <string.h>

#ifndef PACKAGE
#define PACKAGE "aerialtrack"
#endif

GST_DEBUG_CATEGORY_STATIC (gst_privacy_blur_debug);
#define GST_CAT_DEFAULT gst_privacy_blur_debug

#define GST_TYPE_PRIVACY_BLUR (gst_privacy_blur_get_type ())
G_DECLARE_FINAL_TYPE (GstPrivacyBlur, gst_privacy_blur, GST, PRIVACY_BLUR, GstVideoFilter)

typedef enum { MODE_OUTSIDE = 0, MODE_INSIDE = 1 } PrivacyBlurMode;

struct _GstPrivacyBlur
{
  GstVideoFilter parent;
  gchar *polygon_str;
  gdouble *poly;          /* x0,y0,x1,y1,... */
  gint n_poly;
  gboolean normalized;
  gint mode;
  guint block;
  gboolean enabled;
  guint8 *mask;           /* 1 where pixels are pixelated */
  gint mask_w, mask_h;
  gboolean mask_dirty;
};

enum { PROP_0, PROP_POLYGON, PROP_NORMALIZED, PROP_MODE, PROP_BLOCK, PROP_ENABLED };

#define CAPS_FORMATS "{ RGB, BGR, RGBA, BGRA, RGBx, BGRx, GRAY8 }"
static GstStaticPadTemplate sink_template = GST_STATIC_PAD_TEMPLATE ("sink", GST_PAD_SINK, GST_PAD_ALWAYS,
    GST_STATIC_CAPS ("video/x-raw, format=(string)" CAPS_FORMATS ", width=(int)[1,MAX], height=(int)[1,MAX], framerate=(fraction)[0/1,MAX]"));
static GstStaticPadTemplate src_template = GST_STATIC_PAD_TEMPLATE ("src", GST_PAD_SRC, GST_PAD_ALWAYS,
    GST_STATIC_CAPS ("video/x-raw, format=(string)" CAPS_FORMATS ", width=(int)[1,MAX], height=(int)[1,MAX], framerate=(fraction)[0/1,MAX]"));

G_DEFINE_TYPE (GstPrivacyBlur, gst_privacy_blur, GST_TYPE_VIDEO_FILTER);

static GType
gst_privacy_blur_mode_get_type (void)
{
  static GType type = 0;
  static const GEnumValue values[] = {
    {MODE_OUTSIDE, "Blur everything outside the polygon", "outside"},
    {MODE_INSIDE, "Blur the polygon itself", "inside"},
    {0, NULL, NULL}
  };
  if (!type)
    type = g_enum_register_static ("GstPrivacyBlurMode", values);
  return type;
}

static gboolean
parse_polygon (const gchar * s, gdouble ** out, gint * n_out)
{
  gchar **pts;
  gint n, i;
  gdouble *poly;

  *out = NULL;
  *n_out = 0;
  if (s == NULL || *s == '\0')
    return TRUE;
  pts = g_strsplit (s, ";", -1);
  n = g_strv_length (pts);
  poly = g_new0 (gdouble, 2 * n);
  for (i = 0; i < n; i++) {
    gchar **xy = g_strsplit (pts[i], ",", 2);
    if (g_strv_length (xy) != 2) {
      g_strfreev (xy);
      g_strfreev (pts);
      g_free (poly);
      return FALSE;
    }
    poly[2 * i] = g_ascii_strtod (g_strstrip (xy[0]), NULL);
    poly[2 * i + 1] = g_ascii_strtod (g_strstrip (xy[1]), NULL);
    g_strfreev (xy);
  }
  g_strfreev (pts);
  *out = poly;
  *n_out = n;
  return TRUE;
}

static gboolean
point_in_poly (const gdouble * poly, gint n, gdouble x, gdouble y)
{
  gboolean inside = FALSE;
  gint i, j = n - 1;
  for (i = 0; i < n; i++) {
    gdouble xi = poly[2 * i], yi = poly[2 * i + 1], xj = poly[2 * j], yj = poly[2 * j + 1];
    if ((yi > y) != (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi) + xi)
      inside = !inside;
    j = i;
  }
  return inside;
}

static void
rebuild_mask (GstPrivacyBlur * self, gint w, gint h)
{
  gint x, y;
  gdouble sx = self->normalized ? w : 1.0, sy = self->normalized ? h : 1.0;
  gdouble *scaled = NULL;
  gint i;

  g_free (self->mask);
  self->mask = NULL;
  self->mask_w = w;
  self->mask_h = h;
  self->mask_dirty = FALSE;
  if (self->n_poly < 3)
    return;
  scaled = g_new (gdouble, 2 * self->n_poly);
  for (i = 0; i < self->n_poly; i++) {
    scaled[2 * i] = self->poly[2 * i] * sx;
    scaled[2 * i + 1] = self->poly[2 * i + 1] * sy;
  }
  self->mask = g_malloc0 ((gsize) w * h);
  for (y = 0; y < h; y++)
    for (x = 0; x < w; x++) {
      gboolean in = point_in_poly (scaled, self->n_poly, x + 0.5, y + 0.5);
      self->mask[(gsize) y * w + x] = (self->mode == MODE_OUTSIDE) ? !in : in;
    }
  g_free (scaled);
}

static void
gst_privacy_blur_set_property (GObject * object, guint prop_id, const GValue * value, GParamSpec * pspec)
{
  GstPrivacyBlur *self = GST_PRIVACY_BLUR (object);
  GST_OBJECT_LOCK (self);
  switch (prop_id) {
    case PROP_POLYGON:{
      gdouble *poly;
      gint n;
      const gchar *s = g_value_get_string (value);
      if (parse_polygon (s, &poly, &n)) {
        g_free (self->poly);
        g_free (self->polygon_str);
        self->poly = poly;
        self->n_poly = n;
        self->polygon_str = g_strdup (s);
        self->mask_dirty = TRUE;
      } else {
        GST_WARNING_OBJECT (self, "Invalid polygon string, keeping the previous one");
      }
      break;
    }
    case PROP_NORMALIZED:
      self->normalized = g_value_get_boolean (value);
      self->mask_dirty = TRUE;
      break;
    case PROP_MODE:
      self->mode = g_value_get_enum (value);
      self->mask_dirty = TRUE;
      break;
    case PROP_BLOCK:
      self->block = g_value_get_uint (value);
      break;
    case PROP_ENABLED:
      self->enabled = g_value_get_boolean (value);
      break;
    default:
      G_OBJECT_WARN_INVALID_PROPERTY_ID (object, prop_id, pspec);
  }
  GST_OBJECT_UNLOCK (self);
}

static void
gst_privacy_blur_get_property (GObject * object, guint prop_id, GValue * value, GParamSpec * pspec)
{
  GstPrivacyBlur *self = GST_PRIVACY_BLUR (object);
  GST_OBJECT_LOCK (self);
  switch (prop_id) {
    case PROP_POLYGON: g_value_set_string (value, self->polygon_str); break;
    case PROP_NORMALIZED: g_value_set_boolean (value, self->normalized); break;
    case PROP_MODE: g_value_set_enum (value, self->mode); break;
    case PROP_BLOCK: g_value_set_uint (value, self->block); break;
    case PROP_ENABLED: g_value_set_boolean (value, self->enabled); break;
    default: G_OBJECT_WARN_INVALID_PROPERTY_ID (object, prop_id, pspec);
  }
  GST_OBJECT_UNLOCK (self);
}

static gboolean
gst_privacy_blur_set_info (GstVideoFilter * filter, GstCaps * incaps, GstVideoInfo * in_info, GstCaps * outcaps, GstVideoInfo * out_info)
{
  GstPrivacyBlur *self = GST_PRIVACY_BLUR (filter);
  GST_OBJECT_LOCK (self);
  self->mask_dirty = TRUE;  /* frame size may have changed */
  GST_OBJECT_UNLOCK (self);
  return TRUE;
}

static GstFlowReturn
gst_privacy_blur_transform_frame_ip (GstVideoFilter * filter, GstVideoFrame * frame)
{
  GstPrivacyBlur *self = GST_PRIVACY_BLUR (filter);
  gint w = GST_VIDEO_FRAME_WIDTH (frame), h = GST_VIDEO_FRAME_HEIGHT (frame);
  guint8 *data = GST_VIDEO_FRAME_PLANE_DATA (frame, 0);
  gint stride = GST_VIDEO_FRAME_PLANE_STRIDE (frame, 0);
  gint pstride = GST_VIDEO_FRAME_COMP_PSTRIDE (frame, 0);
  gint channels = pstride >= 3 ? 3 : 1;
  guint block;
  gint bx, by, x, y, c;

  GST_OBJECT_LOCK (self);
  if (!self->enabled || self->n_poly < 3) {
    GST_OBJECT_UNLOCK (self);
    return GST_FLOW_OK;
  }
  if (self->mask_dirty || self->mask == NULL || self->mask_w != w || self->mask_h != h)
    rebuild_mask (self, w, h);
  block = self->block;
  if (self->mask == NULL) {
    GST_OBJECT_UNLOCK (self);
    return GST_FLOW_OK;
  }

  for (by = 0; by < h; by += block) {
    for (bx = 0; bx < w; bx += block) {
      guint64 sum[3] = { 0, 0, 0 };
      guint count = 0;
      gint ye = MIN ((gint) (by + block), h), xe = MIN ((gint) (bx + block), w);
      for (y = by; y < ye; y++)
        for (x = bx; x < xe; x++)
          if (self->mask[(gsize) y * w + x]) {
            guint8 *p = data + (gsize) y * stride + (gsize) x * pstride;
            for (c = 0; c < channels; c++)
              sum[c] += p[c];
            count++;
          }
      if (count == 0)
        continue;
      for (y = by; y < ye; y++)
        for (x = bx; x < xe; x++)
          if (self->mask[(gsize) y * w + x]) {
            guint8 *p = data + (gsize) y * stride + (gsize) x * pstride;
            for (c = 0; c < channels; c++)
              p[c] = (guint8) (sum[c] / count);
          }
    }
  }
  GST_OBJECT_UNLOCK (self);
  return GST_FLOW_OK;
}

static void
gst_privacy_blur_finalize (GObject * object)
{
  GstPrivacyBlur *self = GST_PRIVACY_BLUR (object);
  g_free (self->poly);
  g_free (self->polygon_str);
  g_free (self->mask);
  G_OBJECT_CLASS (gst_privacy_blur_parent_class)->finalize (object);
}

static void
gst_privacy_blur_class_init (GstPrivacyBlurClass * klass)
{
  GObjectClass *gobject_class = G_OBJECT_CLASS (klass);
  GstElementClass *element_class = GST_ELEMENT_CLASS (klass);
  GstVideoFilterClass *vfilter_class = GST_VIDEO_FILTER_CLASS (klass);

  gobject_class->set_property = gst_privacy_blur_set_property;
  gobject_class->get_property = gst_privacy_blur_get_property;
  gobject_class->finalize = gst_privacy_blur_finalize;

  g_object_class_install_property (gobject_class, PROP_POLYGON,
      g_param_spec_string ("polygon", "Polygon", "Vertices as x,y;x,y;... (pixels, or 0..1 when normalized)", NULL,
          G_PARAM_READWRITE | G_PARAM_STATIC_STRINGS));
  g_object_class_install_property (gobject_class, PROP_NORMALIZED,
      g_param_spec_boolean ("normalized", "Normalized", "Polygon coordinates are fractions of the frame size", FALSE,
          G_PARAM_READWRITE | G_PARAM_STATIC_STRINGS));
  g_object_class_install_property (gobject_class, PROP_MODE,
      g_param_spec_enum ("mode", "Mode", "Which side of the polygon is pixelated", gst_privacy_blur_mode_get_type (), MODE_OUTSIDE,
          G_PARAM_READWRITE | G_PARAM_STATIC_STRINGS));
  g_object_class_install_property (gobject_class, PROP_BLOCK,
      g_param_spec_uint ("block-size", "Block size", "Pixelation block size in pixels", 2, 256, 16,
          G_PARAM_READWRITE | G_PARAM_STATIC_STRINGS));
  g_object_class_install_property (gobject_class, PROP_ENABLED,
      g_param_spec_boolean ("enabled", "Enabled", "Disable to pass frames through", TRUE,
          G_PARAM_READWRITE | G_PARAM_STATIC_STRINGS));

  gst_element_class_set_static_metadata (element_class, "Privacy blur", "Filter/Effect/Video",
      "Pixelates the area outside or inside a polygon", "Nawfal Abdul Malick");
  gst_element_class_add_static_pad_template (element_class, &sink_template);
  gst_element_class_add_static_pad_template (element_class, &src_template);

  vfilter_class->set_info = GST_DEBUG_FUNCPTR (gst_privacy_blur_set_info);
  vfilter_class->transform_frame_ip = GST_DEBUG_FUNCPTR (gst_privacy_blur_transform_frame_ip);
}

static void
gst_privacy_blur_init (GstPrivacyBlur * self)
{
  self->block = 16;
  self->enabled = TRUE;
  self->mode = MODE_OUTSIDE;
  self->mask_dirty = TRUE;
}

static gboolean
plugin_init (GstPlugin * plugin)
{
  GST_DEBUG_CATEGORY_INIT (gst_privacy_blur_debug, "privacyblur", 0, "privacy blur element");
  return gst_element_register (plugin, "privacyblur", GST_RANK_NONE, GST_TYPE_PRIVACY_BLUR);
}

GST_PLUGIN_DEFINE (GST_VERSION_MAJOR, GST_VERSION_MINOR, privacyblur, "Privacy blur video filter",
    plugin_init, "0.1.0", "MIT", "aerialtrack", "https://github.com/Nawfal-AI/aerial-track-reid")
