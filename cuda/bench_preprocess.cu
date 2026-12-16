// Stand alone benchmark: CPU reference versus GPU kernel, and one stream versus two streams.
// Build with CMake when a CUDA toolkit is present. Run: ./bench_preprocess [width height size iterations]
// Pinned host memory is required for copies to overlap with kernels.
#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "preprocess_ref.h"

cudaError_t launch_letterbox(const uint8_t*, int, const LetterboxParams&, float*, cudaStream_t);

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); std::exit(1); } } while (0)

static double ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

int main(int argc, char** argv) {
  int W = argc > 1 ? std::atoi(argv[1]) : 1920, H = argc > 2 ? std::atoi(argv[2]) : 1080;
  int S = argc > 3 ? std::atoi(argv[3]) : 1280, N = argc > 4 ? std::atoi(argv[4]) : 200;
  LetterboxParams p = make_letterbox_params(W, H, S);
  size_t in_bytes = static_cast<size_t>(W) * H * 3, out_elems = 3ull * S * S;

  uint8_t* h_in; CK(cudaMallocHost(&h_in, in_bytes));
  for (size_t i = 0; i < in_bytes; ++i) h_in[i] = static_cast<uint8_t>((i * 31) & 255);

  // CPU reference
  std::vector<float> cpu_out(out_elems);
  auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < 5; ++i)
    for (int c = 0; c < 3; ++c)
      for (int y = 0; y < S; ++y)
        for (int x = 0; x < S; ++x) cpu_out[(c * S + y) * S + x] = letterbox_pixel(h_in, W * 3, p, x, y, c);
  std::printf("cpu reference (single thread): %.2f ms per frame\n", ms_since(t0) / 5);

  const int NS = 2;
  uint8_t* d_in[NS]; float* d_out[NS]; cudaStream_t st[NS];
  for (int i = 0; i < NS; ++i) { CK(cudaMalloc(&d_in[i], in_bytes)); CK(cudaMalloc(&d_out[i], out_elems * sizeof(float))); CK(cudaStreamCreate(&st[i])); }

  // correctness: GPU result equals the CPU reference
  std::vector<float> gpu_out(out_elems);
  CK(cudaMemcpy(d_in[0], h_in, in_bytes, cudaMemcpyHostToDevice));
  CK(launch_letterbox(d_in[0], W * 3, p, d_out[0], st[0]));
  CK(cudaStreamSynchronize(st[0]));
  CK(cudaMemcpy(gpu_out.data(), d_out[0], out_elems * sizeof(float), cudaMemcpyDeviceToHost));
  double max_err = 0;
  for (size_t i = 0; i < out_elems; ++i) max_err = std::fmax(max_err, std::fabs(gpu_out[i] - cpu_out[i]));
  std::printf("max abs difference GPU vs CPU reference: %.3e (expect below 1e-5, small FMA differences are normal)\n", max_err);

  // one stream, everything serialised
  cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
  CK(cudaEventRecord(a, st[0]));
  for (int i = 0; i < N; ++i) {
    CK(cudaMemcpyAsync(d_in[0], h_in, in_bytes, cudaMemcpyHostToDevice, st[0]));
    CK(launch_letterbox(d_in[0], W * 3, p, d_out[0], st[0]));
  }
  CK(cudaEventRecord(b, st[0])); CK(cudaEventSynchronize(b));
  float one = 0; CK(cudaEventElapsedTime(&one, a, b));
  std::printf("1 stream : %.3f ms per frame (copy + kernel)\n", one / N);

  // two streams alternate, so the copy of frame i+1 overlaps the kernel of frame i
  CK(cudaDeviceSynchronize());
  auto t1 = std::chrono::steady_clock::now();
  for (int i = 0; i < N; ++i) {
    int s = i % NS;
    CK(cudaMemcpyAsync(d_in[s], h_in, in_bytes, cudaMemcpyHostToDevice, st[s]));
    CK(launch_letterbox(d_in[s], W * 3, p, d_out[s], st[s]));
  }
  CK(cudaDeviceSynchronize());
  std::printf("2 streams: %.3f ms per frame (copy + kernel)\n", ms_since(t1) / N);
  return 0;
}
