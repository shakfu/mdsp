// Per-frame `tick` against 64-frame `process`, through the C ABI shims.
// Built and run by bench_c_abi.py, which defines UNITS as X(gain) X(svf) ...
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

struct Port {
  int64_t address, channels;
};

#define X(k)                                                                   \
  extern "C" {                                                                 \
  int64_t k##_size();                                                          \
  void k##_init(int64_t, double);                                              \
  void k##_deinit(int64_t);                                                    \
  float k##_tick(int64_t, float);                                              \
  void k##_process(int64_t, int64_t, int64_t, int64_t);                        \
  }
UNITS
#undef X

template <class S, class I, class D, class T, class P>
void run(const char *name, S size, I init, D deinit, T tick, P process) {
  const int64_t n = 1 << 20, block = 64;
  std::vector<float> x(n), y(n);
  for (int64_t i = 0; i < n; i++) x[i] = rand() / (float)RAND_MAX - 0.5f;
  void *state = aligned_alloc(64, (size() + 63) / 64 * 64);
  auto a = (int64_t)state;
  init(a, 48000.0);

  // Feedback stops the compiler hoisting or vectorising the tick loop.
  auto t0 = std::chrono::steady_clock::now();
  float fb = 0.f;
  for (int64_t i = 0; i < n; i++) y[i] = fb = tick(a, x[i] + 0.1f * fb);
  auto t1 = std::chrono::steady_clock::now();
  Port ports[4] = {{0, 1}, {0, 1}, {0, 1}, {0, 1}};
  for (int64_t i = 0; i < n; i += block) {
    ports[0].address = (int64_t)(x.data() + i);
    process(a, (int64_t)ports, (int64_t)(y.data() + i), block);
  }
  auto t2 = std::chrono::steady_clock::now();

  deinit(a);
  free(state);
  using ns = std::chrono::duration<double, std::nano>;
  double per_tick = ns(t1 - t0).count() / n, per_block = ns(t2 - t1).count() / n;
  printf("%-11s tick %7.2f ns/frame   process(64) %7.2f ns/frame   %5.1fx\n",
         name, per_tick, per_block, per_tick / per_block);
}

int main() {
#define X(k) run(#k, k##_size, k##_init, k##_deinit, k##_tick, k##_process);
  UNITS
#undef X
}
