// Shared letterbox + normalise math. Compiled by nvcc for the GPU kernel and by a plain C++
// compiler for the CPU reference, so both execute the SAME arithmetic.
//
// Transform (matches edgebench/preprocess.py and aerialtrack/detector.py letterbox):
//   1. scale the BGR uint8 image to fit a size x size square, keeping aspect ratio
//      (bilinear, half pixel centres, as OpenCV INTER_LINEAR)
//   2. place it on a canvas filled with 114, offset by (left, top)
//   3. convert BGR to RGB, divide by 255, write planar CHW float32
#pragma once
#include <cmath>
#include <cstdint>

#if defined(__CUDACC__)
#define LB_HD __host__ __device__
#else
#define LB_HD
#endif

struct LetterboxParams {
  int src_w, src_h, size;
  int new_w, new_h, left, top;
  float scale_x, scale_y;  // source pixels per destination pixel
};

// Host only. Uses double precision and round half to even, like Python's round().
inline LetterboxParams make_letterbox_params(int src_w, int src_h, int size) {
  LetterboxParams p;
  p.src_w = src_w;
  p.src_h = src_h;
  p.size = size;
  double r = std::fmin(size / static_cast<double>(src_h), size / static_cast<double>(src_w));
  p.new_h = static_cast<int>(std::nearbyint(src_h * r));
  p.new_w = static_cast<int>(std::nearbyint(src_w * r));
  double pad_w = (size - p.new_w) / 2.0, pad_h = (size - p.new_h) / 2.0;
  p.left = static_cast<int>(std::nearbyint(pad_w - 0.1));
  p.top = static_cast<int>(std::nearbyint(pad_h - 0.1));
  p.scale_x = static_cast<float>(src_w) / static_cast<float>(p.new_w);
  p.scale_y = static_cast<float>(src_h) / static_cast<float>(p.new_h);
  return p;
}

// Value (0..255 scale, float) of source channel c at destination pixel (dx, dy) of the resized image.
LB_HD inline float bilinear_at(const uint8_t* src, int pitch, const LetterboxParams& p, int dx, int dy, int c) {
  float sx = (dx + 0.5f) * p.scale_x - 0.5f;
  float sy = (dy + 0.5f) * p.scale_y - 0.5f;
  int x0 = static_cast<int>(floorf(sx));
  int y0 = static_cast<int>(floorf(sy));
  float ax = sx - x0, ay = sy - y0;
  if (x0 < 0) { x0 = 0; ax = 0.f; }
  if (y0 < 0) { y0 = 0; ay = 0.f; }
  if (x0 >= p.src_w - 1) { x0 = p.src_w - 1; ax = 0.f; }
  if (y0 >= p.src_h - 1) { y0 = p.src_h - 1; ay = 0.f; }
  int x1 = ax > 0.f ? x0 + 1 : x0;
  int y1 = ay > 0.f ? y0 + 1 : y0;
  const uint8_t* r0 = src + y0 * pitch;
  const uint8_t* r1 = src + y1 * pitch;
  float v00 = r0[x0 * 3 + c], v01 = r0[x1 * 3 + c], v10 = r1[x0 * 3 + c], v11 = r1[x1 * 3 + c];
  float top = v00 + (v01 - v00) * ax;
  float bot = v10 + (v11 - v10) * ax;
  return top + (bot - top) * ay;
}

// Output value for destination canvas pixel (x, y) and output channel oc (0=R, 1=G, 2=B).
LB_HD inline float letterbox_pixel(const uint8_t* src, int pitch, const LetterboxParams& p, int x, int y, int oc) {
  int dx = x - p.left, dy = y - p.top;
  if (dx < 0 || dy < 0 || dx >= p.new_w || dy >= p.new_h) return 114.0f / 255.0f;
  return bilinear_at(src, pitch, p, dx, dy, 2 - oc) / 255.0f;  // BGR source, RGB output
}
