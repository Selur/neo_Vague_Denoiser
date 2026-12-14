// Lane formulas of the NEON single-column routines (operation order of core.cpp) for the column batches.
#pragma once

#include <arm_neon.h>

#include "colbatch.hpp"

namespace {

struct FormulaNeon {
  static float32x4_t at(const float* buf, int row, int v) { return vld1q_f32(buf + static_cast<size_t>(row) * kBatch + 4 * v); }

  // a + b + c + d + e + f + g + h + k from the left, taps 2m-14 .. 2m-6
  static void low(EngineParams& ep, const float* in, int m, float* out) {
    const float* c = ep.analysisLow;
    const float coef[9] = {c[0], c[1], c[2], c[3], c[4], c[3], c[2], c[1], c[0]};
    for (int v = 0; v < kBatch / 4; v++) {
      float32x4_t r = vaddq_f32(vmulq_f32(at(in, 2 * m - 14, v), vdupq_n_f32(coef[0])), vmulq_f32(at(in, 2 * m - 13, v), vdupq_n_f32(coef[1])));
      for (int t = 2; t < 9; t++) r = vaddq_f32(r, vmulq_f32(at(in, 2 * m - 14 + t, v), vdupq_n_f32(coef[t])));
      vst1q_f32(out + 4 * v, r);
    }
  }

  // taps 2m-12 .. 2m-6 from the left
  static void high(EngineParams& ep, const float* in, int m, float* out) {
    const float* c = ep.analysisHigh;
    const float coef[7] = {c[0], c[1], c[2], c[3], c[2], c[1], c[0]};
    for (int v = 0; v < kBatch / 4; v++) {
      float32x4_t r = vaddq_f32(vmulq_f32(at(in, 2 * m - 12, v), vdupq_n_f32(coef[0])), vmulq_f32(at(in, 2 * m - 11, v), vdupq_n_f32(coef[1])));
      for (int t = 2; t < 7; t++) r = vaddq_f32(r, vmulq_f32(at(in, 2 * m - 12 + t, v), vdupq_n_f32(coef[t])));
      vst1q_f32(out + 4 * v, r);
    }
  }

  // output j from 0: low pass terms by ascending source index, then the high pass terms (as core.cpp scatters them)
  static void inverse(EngineParams& ep, const float* lo, const float* hi, int j, float* out) {
    const float* sl = ep.synthesisLow;
    const float* sh = ep.synthesisHigh;
    const float32x4_t zero = vdupq_n_f32(0.f);
    if (j % 2 == 0) {
      const int k = (j - NPADDING) / 2;
      for (int v = 0; v < kBatch / 4; v++) {
        float32x4_t r = vaddq_f32(zero, vmulq_f32(at(lo, 9 + k, v), vdupq_n_f32(sl[1])));
        r = vaddq_f32(r, vmulq_f32(at(lo, 10 + k, v), vdupq_n_f32(sl[3])));
        r = vaddq_f32(r, vmulq_f32(at(lo, 11 + k, v), vdupq_n_f32(sl[1])));
        r = vaddq_f32(r, vmulq_f32(at(hi, 8 + k, v), vdupq_n_f32(sh[1])));
        r = vaddq_f32(r, vmulq_f32(at(hi, 9 + k, v), vdupq_n_f32(sh[3])));
        r = vaddq_f32(r, vmulq_f32(at(hi, 10 + k, v), vdupq_n_f32(sh[3])));
        r = vaddq_f32(r, vmulq_f32(at(hi, 11 + k, v), vdupq_n_f32(sh[1])));
        vst1q_f32(out + 4 * v, r);
      }
    } else {
      const int k = (j - NPADDING - 1) / 2;
      for (int v = 0; v < kBatch / 4; v++) {
        float32x4_t r = vaddq_f32(zero, vmulq_f32(at(lo, 9 + k, v), vdupq_n_f32(sl[0])));
        r = vaddq_f32(r, vmulq_f32(at(lo, 10 + k, v), vdupq_n_f32(sl[2])));
        r = vaddq_f32(r, vmulq_f32(at(lo, 11 + k, v), vdupq_n_f32(sl[2])));
        r = vaddq_f32(r, vmulq_f32(at(lo, 12 + k, v), vdupq_n_f32(sl[0])));
        r = vaddq_f32(r, vmulq_f32(at(hi, 8 + k, v), vdupq_n_f32(sh[0])));
        r = vaddq_f32(r, vmulq_f32(at(hi, 9 + k, v), vdupq_n_f32(sh[2])));
        r = vaddq_f32(r, vmulq_f32(at(hi, 10 + k, v), vdupq_n_f32(sh[4])));
        r = vaddq_f32(r, vmulq_f32(at(hi, 11 + k, v), vdupq_n_f32(sh[2])));
        r = vaddq_f32(r, vmulq_f32(at(hi, 12 + k, v), vdupq_n_f32(sh[0])));
        vst1q_f32(out + 4 * v, r);
      }
    }
  }
};

}  // namespace
