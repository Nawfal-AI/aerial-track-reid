// CUDA letterbox + normalise kernel. One thread per output pixel, all three channels per thread.
// Not compiled or run in the environment where this repository was generated (no nvcc, no GPU).
// The arithmetic is shared with the CPU reference, which is tested against OpenCV.
#include <cuda_runtime.h>

#include "preprocess_ref.h"

__global__ void letterbox_kernel(const uint8_t* __restrict__ src, int pitch, LetterboxParams p, float* __restrict__ dst) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= p.size || y >= p.size) return;
  size_t plane = static_cast<size_t>(p.size) * p.size;
  size_t idx = static_cast<size_t>(y) * p.size + x;
  dst[idx] = letterbox_pixel(src, pitch, p, x, y, 0);
  dst[plane + idx] = letterbox_pixel(src, pitch, p, x, y, 1);
  dst[2 * plane + idx] = letterbox_pixel(src, pitch, p, x, y, 2);
}

// d_src: device pointer to BGR uint8 image with row pitch in bytes. d_dst: device float32 3 x size x size.
// Asynchronous on `stream`. Returns the launch status.
cudaError_t launch_letterbox(const uint8_t* d_src, int pitch, const LetterboxParams& p, float* d_dst, cudaStream_t stream) {
  dim3 block(32, 8);
  dim3 grid((p.size + block.x - 1) / block.x, (p.size + block.y - 1) / block.y);
  letterbox_kernel<<<grid, block, 0, stream>>>(d_src, pitch, p, d_dst);
  return cudaGetLastError();
}
