// Lane formulas of the SSE and AVX single-column routines (both group the taps alike) for the column batches.
#pragma once

#include <xmmintrin.h>

#include "colbatch.hpp"

namespace {

struct FormulaX86 {
  static __m128 at(const float* buf, int row, int v) { return _mm_loadu_ps(buf + static_cast<size_t>(row) * kBatch + 4 * v); }

  // ((p0 L0 + p1 L1) + (p2 L2 + p3 L3)) + p4 L4 with the symmetric taps added first
  static void low(EngineParams& ep, const float* in, int m, float* out) {
    const __m128 l0 = _mm_set1_ps(ep.analysisLow[0]), l1 = _mm_set1_ps(ep.analysisLow[1]), l2 = _mm_set1_ps(ep.analysisLow[2]);
    const __m128 l3 = _mm_set1_ps(ep.analysisLow[3]), l4 = _mm_set1_ps(ep.analysisLow[4]);
    for (int v = 0; v < kBatch / 4; v++) {
      const __m128 p0 = _mm_add_ps(at(in, 2 * m - 14, v), at(in, 2 * m - 6, v));
      const __m128 p1 = _mm_add_ps(at(in, 2 * m - 13, v), at(in, 2 * m - 7, v));
      const __m128 p2 = _mm_add_ps(at(in, 2 * m - 12, v), at(in, 2 * m - 8, v));
      const __m128 p3 = _mm_add_ps(at(in, 2 * m - 11, v), at(in, 2 * m - 9, v));
      const __m128 p4 = at(in, 2 * m - 10, v);
      const __m128 a = _mm_add_ps(_mm_mul_ps(p0, l0), _mm_mul_ps(p1, l1));
      const __m128 b = _mm_add_ps(_mm_mul_ps(p2, l2), _mm_mul_ps(p3, l3));
      _mm_storeu_ps(out + 4 * v, _mm_add_ps(_mm_add_ps(a, b), _mm_mul_ps(p4, l4)));
    }
  }

  // ((q0 H0 + q1 H1) + q2 H2) + q3 H3
  static void high(EngineParams& ep, const float* in, int m, float* out) {
    const __m128 h0 = _mm_set1_ps(ep.analysisHigh[0]), h1 = _mm_set1_ps(ep.analysisHigh[1]);
    const __m128 h2 = _mm_set1_ps(ep.analysisHigh[2]), h3 = _mm_set1_ps(ep.analysisHigh[3]);
    for (int v = 0; v < kBatch / 4; v++) {
      const __m128 q0 = _mm_add_ps(at(in, 2 * m - 12, v), at(in, 2 * m - 6, v));
      const __m128 q1 = _mm_add_ps(at(in, 2 * m - 11, v), at(in, 2 * m - 7, v));
      const __m128 q2 = _mm_add_ps(at(in, 2 * m - 10, v), at(in, 2 * m - 8, v));
      const __m128 q3 = at(in, 2 * m - 9, v);
      __m128 r = _mm_add_ps(_mm_mul_ps(q0, h0), _mm_mul_ps(q1, h1));
      r = _mm_add_ps(r, _mm_mul_ps(q2, h2));
      _mm_storeu_ps(out + 4 * v, _mm_add_ps(r, _mm_mul_ps(q3, h3)));
    }
  }

  // output j = (0 + low pass part) + high pass part, as the single-column routine accumulates into a zeroed row
  static void inverse(EngineParams& ep, const float* t, const float* u, int j, float* out) {
    const __m128 zero = _mm_setzero_ps();
    if (j % 2 == 0) {
      const int k = (j + 8) / 2;
      const __m128 sl1 = _mm_set1_ps(ep.synthesisLow[1]), sl3 = _mm_set1_ps(ep.synthesisLow[3]);
      const __m128 sh1 = _mm_set1_ps(ep.synthesisHigh[1]), sh3 = _mm_set1_ps(ep.synthesisHigh[3]);
      for (int v = 0; v < kBatch / 4; v++) {
        const __m128 lo = _mm_add_ps(_mm_mul_ps(_mm_add_ps(at(t, k, v), at(t, k + 2, v)), sl1), _mm_mul_ps(at(t, k + 1, v), sl3));
        const __m128 hi = _mm_add_ps(_mm_mul_ps(_mm_add_ps(at(u, k - 1, v), at(u, k + 2, v)), sh1),
                                     _mm_mul_ps(_mm_add_ps(at(u, k, v), at(u, k + 1, v)), sh3));
        _mm_storeu_ps(out + 4 * v, _mm_add_ps(_mm_add_ps(zero, lo), hi));
      }
    } else {
      const int k = (j + 7) / 2;
      const __m128 sl0 = _mm_set1_ps(ep.synthesisLow[0]), sl2 = _mm_set1_ps(ep.synthesisLow[2]);
      const __m128 sh0 = _mm_set1_ps(ep.synthesisHigh[0]), sh2 = _mm_set1_ps(ep.synthesisHigh[2]);
      const __m128 sh4 = _mm_set1_ps(ep.synthesisHigh[4]);
      for (int v = 0; v < kBatch / 4; v++) {
        const __m128 lo = _mm_add_ps(_mm_mul_ps(_mm_add_ps(at(t, k, v), at(t, k + 3, v)), sl0),
                                     _mm_mul_ps(_mm_add_ps(at(t, k + 1, v), at(t, k + 2, v)), sl2));
        __m128 hi = _mm_add_ps(_mm_mul_ps(_mm_add_ps(at(u, k - 1, v), at(u, k + 3, v)), sh0),
                               _mm_mul_ps(_mm_add_ps(at(u, k, v), at(u, k + 2, v)), sh2));
        hi = _mm_add_ps(hi, _mm_mul_ps(at(u, k + 1, v), sh4));
        _mm_storeu_ps(out + 4 * v, _mm_add_ps(_mm_add_ps(zero, lo), hi));
      }
    }
  }
};

}  // namespace
