#include "boxblur.h"
#include <cassert>
#include <cstring>
#include <immintrin.h> // для AVX2
#include <omp.h>

void boxblur_naive(const std::vector<uint8_t> &src, std::vector<uint8_t> &dst,
                   int width, int height, int r) {
  int size = 2 * r + 1;
  float inv_area = 1.0f / (size * size);
  int outW = width - 2 * r;
  int outH = height - 2 * r;
  for (int y = r; y < height - r; ++y) {
    for (int x = r; x < width - r; ++x) {
      int sum = 0;
      for (int dy = -r; dy <= r; ++dy) {
        for (int dx = -r; dx <= r; ++dx) {
          sum += src[(y + dy) * width + (x + dx)];
        }
      }
      dst[(y - r) * outW + (x - r)] = static_cast<uint8_t>(sum * inv_area);
    }
  }
}

static void boxblur_horizontal(const std::vector<uint8_t> &src,
                               std::vector<int> &tmp, int width, int height,
                               int r) {
  int size = 2 * r + 1;
  int outW = width - 2 * r;
  for (int y = 0; y < height; ++y) {
    for (int x = r; x < width - r; ++x) {
      int sum = 0;
      for (int dx = -r; dx <= r; ++dx) {
        sum += src[y * width + (x + dx)];
      }
      tmp[y * outW + (x - r)] = sum;
    }
  }
}

static void boxblur_vertical(const std::vector<int> &tmp,
                             std::vector<uint8_t> &dst, int width, int height,
                             int r) {
  int size = 2 * r + 1;
  float inv_area = 1.0f / (size * size);
  int outW = width - 2 * r;
  int outH = height - 2 * r;
  for (int y = r; y < height - r; ++y) {
    for (int x = 0; x < outW; ++x) {
      int sum = 0;
      for (int dy = -r; dy <= r; ++dy) {
        sum += tmp[(y + dy) * outW + x];
      }
      dst[(y - r) * outW + x] = static_cast<uint8_t>(sum * inv_area);
    }
  }
}

void boxblur_separable(const std::vector<uint8_t> &src,
                       std::vector<uint8_t> &dst, int width, int height,
                       int r) {
  int outW = width - 2 * r;
  int outH = height - 2 * r;
  std::vector<int> tmp(outW * height);
  boxblur_horizontal(src, tmp, width, height, r);
  boxblur_vertical(tmp, dst, width, height, r);
}

static void boxblur_horizontal_rolling(const std::vector<uint8_t> &src,
                                       std::vector<int> &tmp, int width,
                                       int height, int r) {
  int size = 2 * r + 1;
  int outW = width - 2 * r;
  for (int y = 0; y < height; ++y) {
    const uint8_t *row = &src[y * width];
    int sum = 0;
    for (int dx = 0; dx < size; ++dx) {
      sum += row[dx];
    }
    tmp[y * outW] = sum;
    for (int x = r + 1; x < width - r; ++x) {
      sum += row[x + r] - row[x - r - 1];
      tmp[y * outW + (x - r)] = sum;
    }
  }
}

static void boxblur_vertical_rolling(const std::vector<int> &tmp,
                                     std::vector<uint8_t> &dst, int width,
                                     int height, int r) {
  int size = 2 * r + 1;
  float inv_area = 1.0f / (size * size);
  int outW = width - 2 * r;
  int outH = height - 2 * r;

  for (int x = 0; x < outW; ++x) {
    int sum = 0;
    for (int dy = 0; dy < size; ++dy) {
      sum += tmp[dy * outW + x];
    }
    dst[0 * outW + x] = static_cast<uint8_t>(sum * inv_area);

    for (int y = r + 1; y < height - r; ++y) {
      sum += tmp[(y + r) * outW + x] - tmp[(y - r - 1) * outW + x];
      dst[(y - r) * outW + x] = static_cast<uint8_t>(sum * inv_area);
    }
  }
}

void boxblur_rolling(const std::vector<uint8_t> &src, std::vector<uint8_t> &dst,
                     int width, int height, int r) {
  int outW = width - 2 * r;
  std::vector<int> tmp(outW * height);
  boxblur_horizontal_rolling(src, tmp, width, height, r);
  boxblur_vertical_rolling(tmp, dst, width, height, r);
}

static void boxblur_horizontal_rolling_omp(const std::vector<uint8_t> &src,
                                           std::vector<int> &tmp, int width,
                                           int height, int r) {
  int size = 2 * r + 1;
  int outW = width - 2 * r;
#pragma omp parallel for
  for (int y = 0; y < height; ++y) {
    const uint8_t *row = &src[y * width];
    int sum = 0;
    for (int dx = 0; dx < size; ++dx)
      sum += row[dx];
    tmp[y * outW] = sum;
    for (int x = r + 1; x < width - r; ++x) {
      sum += row[x + r] - row[x - r - 1];
      tmp[y * outW + (x - r)] = sum;
    }
  }
}

static void boxblur_vertical_rolling_omp(const std::vector<int> &tmp,
                                         std::vector<uint8_t> &dst, int width,
                                         int height, int r) {
  int size = 2 * r + 1;
  float inv_area = 1.0f / (size * size);
  int outW = width - 2 * r;
  int outH = height - 2 * r;

#pragma omp parallel for
  for (int x = 0; x < outW; ++x) {
    int sum = 0;
    for (int dy = 0; dy < size; ++dy) {
      sum += tmp[dy * outW + x];
    }
    dst[0 * outW + x] = static_cast<uint8_t>(sum * inv_area);

    for (int y = r + 1; y < height - r; ++y) {
      sum += tmp[(y + r) * outW + x] - tmp[(y - r - 1) * outW + x];
      dst[(y - r) * outW + x] = static_cast<uint8_t>(sum * inv_area);
    }
  }
}

void boxblur_rolling_omp(const std::vector<uint8_t> &src,
                         std::vector<uint8_t> &dst, int width, int height,
                         int r) {
  int outW = width - 2 * r;
  std::vector<int> tmp(outW * height);
  boxblur_horizontal_rolling_omp(src, tmp, width, height, r);
  boxblur_vertical_rolling_omp(tmp, dst, width, height, r);
}

