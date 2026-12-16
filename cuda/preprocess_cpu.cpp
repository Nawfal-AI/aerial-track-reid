// CPU reference of the CUDA preprocessing kernel, exported with C linkage for tests (ctypes).
#include "preprocess_ref.h"

extern "C" {

void lb_params(int src_w, int src_h, int size, int* out /* new_w, new_h, left, top */) {
  LetterboxParams p = make_letterbox_params(src_w, src_h, size);
  out[0] = p.new_w;
  out[1] = p.new_h;
  out[2] = p.left;
  out[3] = p.top;
}

// src: BGR uint8, row major, src_h x src_w x 3. dst: float32, 3 x size x size (CHW, RGB, 0..1).
void lb_cpu(const uint8_t* src, int src_w, int src_h, int size, float* dst) {
  LetterboxParams p = make_letterbox_params(src_w, src_h, size);
  for (int c = 0; c < 3; ++c)
    for (int y = 0; y < size; ++y)
      for (int x = 0; x < size; ++x)
        dst[(c * size + y) * size + x] = letterbox_pixel(src, src_w * 3, p, x, y, c);
}

}  // extern "C"
