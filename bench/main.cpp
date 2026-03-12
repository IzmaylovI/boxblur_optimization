#include "boxblur.h"
#include <benchmark/benchmark.h>
#include <cstdint>
#include <vector>

static std::vector<uint8_t> makeImage(int width, int height,
                                      uint8_t value = 128) {
  return std::vector<uint8_t>(width * height, value);
}

#define BENCH_BOXBLUR(name, func)                                              \
  static void BM_##name(benchmark::State &state) {                             \
    int W = state.range(0);                                                    \
    int H = state.range(1);                                                    \
    int r = state.range(2);                                                    \
    int srcW = W + 2 * r;                                                      \
    int srcH = H + 2 * r;                                                      \
    auto src = makeImage(srcW, srcH);                                          \
    std::vector<uint8_t> dst(W *H);                                            \
    for (auto _ : state) {                                                     \
      func(src, dst, srcW, srcH, r);                                           \
      benchmark::ClobberMemory();                                              \
    }                                                                          \
    state.SetItemsProcessed(state.iterations() * W * H);                       \
    state.SetBytesProcessed(state.iterations() * W * H * sizeof(uint8_t));     \
    state.SetComplexityN(W *H);                                                \
  }                                                                            \
  BENCHMARK(BM_##name)                                                         \
      ->Args({1024, 1024, 3})                                                  \
      ->Args({1024, 1024, 5})                                                  \
      ->Args({2048, 2048, 3})                                                  \
      ->Args({2048, 2048, 5})                                                  \
      ->Unit(benchmark::kMillisecond);

BENCH_BOXBLUR(Naive, boxblur_naive)
BENCH_BOXBLUR(Separable, boxblur_separable)
BENCH_BOXBLUR(Rolling, boxblur_rolling)
BENCH_BOXBLUR(RollingOmp, boxblur_rolling_omp)

static void BM_Rolling_Radius(benchmark::State &state) {
  int W = 1024, H = 1024;
  int r = state.range(0);
  int srcW = W + 2 * r;
  int srcH = H + 2 * r;
  auto src = makeImage(srcW, srcH);
  std::vector<uint8_t> dst(W * H);
  for (auto _ : state) {
    boxblur_rolling(src, dst, srcW, srcH, r);
    benchmark::ClobberMemory();
  }
  state.SetItemsProcessed(state.iterations() * W * H);
}
BENCHMARK(BM_Rolling_Radius)
    ->DenseRange(1, 16, 1)
    ->Unit(benchmark::kMillisecond);

BENCHMARK_MAIN();
