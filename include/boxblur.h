#pragma once

#include <cstdint>
#include <vector>

void boxblur_naive(const std::vector<uint8_t> &src, std::vector<uint8_t> &dst,
                   int width, int height, int r);

void boxblur_separable(const std::vector<uint8_t> &src,
                       std::vector<uint8_t> &dst, int width, int height, int r);

void boxblur_rolling(const std::vector<uint8_t> &src, std::vector<uint8_t> &dst,
                     int width, int height, int r);

void boxblur_rolling_omp(const std::vector<uint8_t> &src,
                         std::vector<uint8_t> &dst, int width, int height,
                         int r);
