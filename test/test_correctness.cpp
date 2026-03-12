#include "boxblur.h"
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <iostream>

bool images_equal(const std::vector<uint8_t> &a, const std::vector<uint8_t> &b,
                  int max_diff = 1) {
  if (a.size() != b.size())
    return false;
  for (size_t i = 0; i < a.size(); ++i) {
    if (std::abs(static_cast<int>(a[i]) - static_cast<int>(b[i])) > max_diff)
      return false;
  }
  return true;
}

void test_correctness() {
  const int W = 64, H = 64, r = 3;
  int srcW = W + 2 * r, srcH = H + 2 * r;
  std::vector<uint8_t> src(srcW * srcH);
  std::vector<uint8_t> dst_naive(W * H);
  std::vector<uint8_t> dst_opt(W * H);

  // Заполняем случайными числами
  std::srand(std::time(nullptr));
  for (auto &p : src)
    p = std::rand() % 256;

  // Эталон
  boxblur_naive(src, dst_naive, srcW, srcH, r);

  // Проверяем каждую оптимизированную версию
  std::cout << "Testing separable... ";
  boxblur_separable(src, dst_opt, srcW, srcH, r);
  std::cout << (images_equal(dst_naive, dst_opt) ? "PASSED" : "FAILED")
            << std::endl;

  std::cout << "Testing rolling... ";
  boxblur_rolling(src, dst_opt, srcW, srcH, r);
  std::cout << (images_equal(dst_naive, dst_opt) ? "PASSED" : "FAILED")
            << std::endl;

  std::cout << "Testing rolling OpenMP... ";
  boxblur_rolling_omp(src, dst_opt, srcW, srcH, r);
  std::cout << (images_equal(dst_naive, dst_opt) ? "PASSED" : "FAILED")
            << std::endl;

}

int main() {
  test_correctness();
  return 0;
}
