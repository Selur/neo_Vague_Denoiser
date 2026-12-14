// NEON (AArch64) routines with the operation order of the C routines in core.cpp, so both give the same bytes.
#include "core.h"

// CMake globs every source file: only AArch64 builds compile this one.
#ifdef NEO_VD_NEON
#include <arm_neon.h>
#include <cmath>
#include "colbatch_neon.hpp"

static inline void copy(const float * p1, float * p2, const int length) {
    memcpy(p2, p1, length * sizeof(float));
}

static inline void copy(const float * p1, const int stride1, float * p2, const int length) {
    for (int i = 0; i < length; i++) {
        p2[i] = *p1;
        p1 += stride1;
    }
}

static inline void copy(const float * p1, float * p2, const int stride2, const int length) {
    for (int i = 0; i < length; i++) {
        *p2 = p1[i];
        p2 += stride2;
    }
}

// Symmetric extension as in core.cpp.
static void symmetricExtension(float * output, const int size, const int leftExt, const int rightExt) {
    int first = NPADDING;
    int last = NPADDING - 1 + size;

    const int originalLast = last;

    if (leftExt == 2)
        output[--first] = output[NPADDING];
    if (rightExt == 2)
        output[++last] = output[originalLast];

    int nextend = first;
    for (int i = 0; i < nextend; i++)
        output[--first] = output[NPADDING + 1 + i];

    const int idx = NPADDING + NPADDING - 1 + size;

    nextend = idx - last;
    for (int i = 0; i < nextend; i++)
        output[++last] = output[originalLast - 1 - i];
}

// Four outputs per step; vld2q splits the stride 2 taps into even and odd ones. Sums left to right as in core.cpp.
static void transformStep(float * input, float * output, const int size, const int lowSize, EngineParams& ep) {
    symmetricExtension(input, size, 1, 1);

    const float32x4_t l0 = vdupq_n_f32(ep.analysisLow[0]), l1 = vdupq_n_f32(ep.analysisLow[1]);
    const float32x4_t l2 = vdupq_n_f32(ep.analysisLow[2]), l3 = vdupq_n_f32(ep.analysisLow[3]);
    const float32x4_t l4 = vdupq_n_f32(ep.analysisLow[4]);
    for (int i = NPADDING; i < NPADDING + lowSize; i += 4) {
        const float * p = input + 2 * i - 14;
        const float32x4x2_t s01 = vld2q_f32(p), s23 = vld2q_f32(p + 2), s45 = vld2q_f32(p + 4), s67 = vld2q_f32(p + 6);
        const float32x4x2_t s8 = vld2q_f32(p + 8);
        float32x4_t r = vaddq_f32(vmulq_f32(s01.val[0], l0), vmulq_f32(s01.val[1], l1));
        r = vaddq_f32(r, vmulq_f32(s23.val[0], l2));
        r = vaddq_f32(r, vmulq_f32(s23.val[1], l3));
        r = vaddq_f32(r, vmulq_f32(s45.val[0], l4));
        r = vaddq_f32(r, vmulq_f32(s45.val[1], l3));
        r = vaddq_f32(r, vmulq_f32(s67.val[0], l2));
        r = vaddq_f32(r, vmulq_f32(s67.val[1], l1));
        r = vaddq_f32(r, vmulq_f32(s8.val[0], l0));
        vst1q_f32(output + i, r);
    }

    const float32x4_t h0 = vdupq_n_f32(ep.analysisHigh[0]), h1 = vdupq_n_f32(ep.analysisHigh[1]);
    const float32x4_t h2 = vdupq_n_f32(ep.analysisHigh[2]), h3 = vdupq_n_f32(ep.analysisHigh[3]);
    for (int i = NPADDING; i < NPADDING + lowSize; i += 4) {
        const float * p = input + 2 * i - 12;
        const float32x4x2_t s01 = vld2q_f32(p), s23 = vld2q_f32(p + 2), s45 = vld2q_f32(p + 4), s6 = vld2q_f32(p + 6);
        float32x4_t r = vaddq_f32(vmulq_f32(s01.val[0], h0), vmulq_f32(s01.val[1], h1));
        r = vaddq_f32(r, vmulq_f32(s23.val[0], h2));
        r = vaddq_f32(r, vmulq_f32(s23.val[1], h3));
        r = vaddq_f32(r, vmulq_f32(s45.val[0], h2));
        r = vaddq_f32(r, vmulq_f32(s45.val[1], h1));
        r = vaddq_f32(r, vmulq_f32(s6.val[0], h0));
        vst1q_f32(output + i + lowSize, r);
    }
}

// core.cpp scatters temp[i] * coefficient into output[2i - 13 ..]; here every output gathers the same terms in the
// same order: first the low pass terms by ascending i, then the high pass terms, starting from 0.
// Output pairs (10 + 2k, 11 + 2k) for k = 0, 1, ... read low pass L[9 + k ..] and high pass H[8 + k ..].
static void invertStep(float * input, float * output, float * temp, const int size, EngineParams& ep) {
    const int lowSize = (size + 1) >> 1;
    const int highSize = size >> 1;

    float * low = temp;
    float * high = input;
    memcpy(low + NPADDING, input + NPADDING, lowSize * sizeof(float));
    symmetricExtension(low, lowSize, 1, (size % 2 == 0) ? 2 : 1);
    memmove(high + NPADDING, input + NPADDING + lowSize, highSize * sizeof(float));
    symmetricExtension(high, highSize, 2, (size % 2 == 0) ? 1 : 2);

    const float32x4_t sl0 = vdupq_n_f32(ep.synthesisLow[0]), sl1 = vdupq_n_f32(ep.synthesisLow[1]);
    const float32x4_t sl2 = vdupq_n_f32(ep.synthesisLow[2]), sl3 = vdupq_n_f32(ep.synthesisLow[3]);
    const float32x4_t sh0 = vdupq_n_f32(ep.synthesisHigh[0]), sh1 = vdupq_n_f32(ep.synthesisHigh[1]);
    const float32x4_t sh2 = vdupq_n_f32(ep.synthesisHigh[2]), sh3 = vdupq_n_f32(ep.synthesisHigh[3]);
    const float32x4_t sh4 = vdupq_n_f32(ep.synthesisHigh[4]);
    const float32x4_t zero = vdupq_n_f32(0.f);

    const int pairs = (size + 1) >> 1;
    for (int k = 0; k < pairs; k += 4) {
        const float32x4_t L9 = vld1q_f32(low + 9 + k), L10 = vld1q_f32(low + 10 + k);
        const float32x4_t L11 = vld1q_f32(low + 11 + k), L12 = vld1q_f32(low + 12 + k);
        const float32x4_t H8 = vld1q_f32(high + 8 + k), H9 = vld1q_f32(high + 9 + k), H10 = vld1q_f32(high + 10 + k);
        const float32x4_t H11 = vld1q_f32(high + 11 + k), H12 = vld1q_f32(high + 12 + k);

        // even output 10 + 2k
        float32x4_t e = vaddq_f32(zero, vmulq_f32(L9, sl1));
        e = vaddq_f32(e, vmulq_f32(L10, sl3));
        e = vaddq_f32(e, vmulq_f32(L11, sl1));
        e = vaddq_f32(e, vmulq_f32(H8, sh1));
        e = vaddq_f32(e, vmulq_f32(H9, sh3));
        e = vaddq_f32(e, vmulq_f32(H10, sh3));
        e = vaddq_f32(e, vmulq_f32(H11, sh1));

        // odd output 11 + 2k
        float32x4_t o = vaddq_f32(zero, vmulq_f32(L9, sl0));
        o = vaddq_f32(o, vmulq_f32(L10, sl2));
        o = vaddq_f32(o, vmulq_f32(L11, sl2));
        o = vaddq_f32(o, vmulq_f32(L12, sl0));
        o = vaddq_f32(o, vmulq_f32(H8, sh0));
        o = vaddq_f32(o, vmulq_f32(H9, sh2));
        o = vaddq_f32(o, vmulq_f32(H10, sh4));
        o = vaddq_f32(o, vmulq_f32(H11, sh2));
        o = vaddq_f32(o, vmulq_f32(H12, sh0));

        float32x4x2_t eo;
        eo.val[0] = e;
        eo.val[1] = o;
        vst2q_f32(output + NPADDING + 2 * k, eo);
    }
}

static void hardThresholding(float * block, const int width, const int height, const int stride, const float threshold, const float percent) {
    const float frac = 1.f - percent * 0.01f;
    const float32x4_t vfrac = vdupq_n_f32(frac), vthr = vdupq_n_f32(threshold);
    for (int y = 0; y < height; y++) {
        int x = 0;
        for (; x + 4 <= width; x += 4) {
            const float32x4_t v = vld1q_f32(block + x);
            vst1q_f32(block + x, vbslq_f32(vcleq_f32(vabsq_f32(v), vthr), vmulq_f32(v, vfrac), v));
        }
        for (; x < width; x++)
            if (std::abs(block[x]) <= threshold)
                block[x] *= frac;
        block += stride;
    }
}

static void softThresholding(float * block, const int width, const int height, const int stride, const float threshold, const float percent, const int nsteps) {
    const float frac = 1.f - percent * 0.01f;
    const float shift = threshold * 0.01f * percent;
    const float32x4_t vfrac = vdupq_n_f32(frac), vthr = vdupq_n_f32(threshold), vshift = vdupq_n_f32(shift);
    const float32x4_t zero = vdupq_n_f32(0.f), one = vdupq_n_f32(1.f), minus = vdupq_n_f32(-1.f);

    int w = width;
    int h = height;
    for (int l = 0; l < nsteps; l++) {
        w = (w + 1) >> 1;
        h = (h + 1) >> 1;
    }

    for (int y = 0; y < height; y++) {
        int x = (y < h) ? w : 0;
        for (; x + 4 <= width; x += 4) {
            const float32x4_t v = vld1q_f32(block + x);
            const float32x4_t t = vabsq_f32(v);
            // -1, 1 or 0 like the C routine
            const float32x4_t sign = vbslq_f32(vcltq_f32(v, zero), minus, vbslq_f32(vcgtq_f32(v, zero), one, zero));
            const float32x4_t shrunk = vmulq_f32(sign, vsubq_f32(t, vshift));
            vst1q_f32(block + x, vbslq_f32(vcleq_f32(t, vthr), vmulq_f32(v, vfrac), shrunk));
        }
        for (; x < width; x++) {
            const float temp = std::abs(block[x]);
            if (temp <= threshold)
                block[x] *= frac;
            else
                block[x] = (block[x] < 0.f ? -1.f : (block[x] > 0.f ? 1.f : 0.f)) * (temp - shift);
        }
        block += stride;
    }
}

static void qianThresholding(float * block, const int width, const int height, const int stride, const float threshold, const float percent) {
    const float percent01 = percent * 0.01f;
    const float tr2 = threshold * threshold * percent01;
    const float frac = 1.f - percent01;
    const float32x4_t vfrac = vdupq_n_f32(frac), vthr = vdupq_n_f32(threshold), vtr2 = vdupq_n_f32(tr2);

    for (int y = 0; y < height; y++) {
        int x = 0;
        for (; x + 4 <= width; x += 4) {
            const float32x4_t v = vld1q_f32(block + x);
            const float32x4_t t = vabsq_f32(v);
            const float32x4_t tp2 = vmulq_f32(t, t);
            const float32x4_t factor = vbslq_f32(vcleq_f32(t, vthr), vfrac, vdivq_f32(vsubq_f32(tp2, vtr2), tp2));
            vst1q_f32(block + x, vmulq_f32(v, factor));
        }
        for (; x < width; x++) {
            const float temp = std::abs(block[x]);
            if (temp <= threshold) {
                block[x] *= frac;
            } else {
                const float tp2 = temp * temp;
                block[x] *= (tp2 - tr2) / tp2;
            }
        }
        block += stride;
    }
}

void filter_NEON(EngineParams& ep, unsigned int thread_id, int plane, float * src, int src_stride_elements, int width, int height)
{
  float* tempIn = ep.tmpBuffer[plane][0][thread_id];
  float* tempOut = ep.tmpBuffer[plane][1][thread_id];
  float* temp2 = ep.tmpBuffer[plane][2][thread_id];

  int* hLowSize = ep.hvBuffer[plane][0][thread_id].data();
  int* hHighSize = ep.hvBuffer[plane][1][thread_id].data();
  int* vLowSize = ep.hvBuffer[plane][2][thread_id].data();
  int* vHighSize = ep.hvBuffer[plane][3][thread_id].data();

  int hLowSize0 = width;
  int vLowSize0 = height;
  int nstepsTransform = ep.nsteps;
  while (nstepsTransform--) {
    int lowSize = (hLowSize0 + 1) >> 1;
    float * input = src;
    for (int j = 0; j < vLowSize0; j++) {
      copy(input, tempIn + NPADDING, hLowSize0);
      transformStep(tempIn, tempOut, hLowSize0, lowSize, ep);
      copy(tempOut + NPADDING, input, hLowSize0);
      input += src_stride_elements;
    }

    lowSize = (vLowSize0 + 1) >> 1;
    verticalForward<FormulaNeon>(ep, src, src_stride_elements, hLowSize0, vLowSize0, lowSize, [&](float* column) {
      copy(column, src_stride_elements, tempIn + NPADDING, vLowSize0);
      transformStep(tempIn, tempOut, vLowSize0, lowSize, ep);
      copy(tempOut + NPADDING, column, src_stride_elements, vLowSize0);
    });

    hLowSize0 = (hLowSize0 + 1) >> 1;
    vLowSize0 = (vLowSize0 + 1) >> 1;
  }

  if (ep.method == 0)
    hardThresholding(src, width, height, src_stride_elements, ep.threshold, ep.percent);
  else if (ep.method == 1)
    softThresholding(src, width, height, src_stride_elements, ep.threshold, ep.percent, ep.nsteps);
  else
    qianThresholding(src, width, height, src_stride_elements, ep.threshold, ep.percent);

  hLowSize[0] = (width + 1) >> 1;
  hHighSize[0] = width >> 1;
  vLowSize[0] = (height + 1) >> 1;
  vHighSize[0] = height >> 1;
  for (int i = 1; i < ep.nsteps; i++) {
    hLowSize[i] = (hLowSize[i - 1] + 1) >> 1;
    hHighSize[i] = hLowSize[i - 1] >> 1;
    vLowSize[i] = (vLowSize[i - 1] + 1) >> 1;
    vHighSize[i] = vLowSize[i - 1] >> 1;
  }
  int nstepsInvert = ep.nsteps;
  while (nstepsInvert--) {
    const int idx = vLowSize[nstepsInvert] + vHighSize[nstepsInvert];
    const int idx2 = hLowSize[nstepsInvert] + hHighSize[nstepsInvert];
    verticalInverse<FormulaNeon>(ep, src, src_stride_elements, idx2, idx, [&](float* column) {
      copy(column, src_stride_elements, tempIn + NPADDING, idx);
      invertStep(tempIn, tempOut, temp2, idx, ep);
      copy(tempOut + NPADDING, column, src_stride_elements, idx);
    });

    float * idx3 = src;
    for (int i = 0; i < idx; i++) {
      copy(idx3, tempIn + NPADDING, idx2);
      invertStep(tempIn, tempOut, temp2, idx2, ep);
      copy(tempOut + NPADDING, idx3, idx2);
      idx3 += src_stride_elements;
    }
  }
}

template <>
void cast_to_pad_NEON<uint8_t>(EngineParams& ep, unsigned int thread_id, int plane, const uint8_t* ptr, int depth, int stride, int width, int height)
{
  auto pad = ep.padBuffer[plane][thread_id];
  for (int y = 0; y < height; y++) {
    int x = 0;
    for (; x + 8 <= width; x += 8) {
      const uint16x8_t v = vmovl_u8(vld1_u8(ptr + x));
      vst1q_f32(pad + x, vcvtq_f32_u32(vmovl_u16(vget_low_u16(v))));
      vst1q_f32(pad + x + 4, vcvtq_f32_u32(vmovl_u16(vget_high_u16(v))));
    }
    for (; x < width; x++)
      pad[x] = ptr[x];
    ptr += stride;
    pad += ep.padStrideElements[plane];
  }
}

template <>
void cast_to_pad_NEON<uint16_t>(EngineParams& ep, unsigned int thread_id, int plane, const uint8_t* ptr0, int depth, int stride, int width, int height)
{
  const uint16_t* ptr = reinterpret_cast<const uint16_t*>(ptr0);
  stride >>= 1;
  auto pad = ep.padBuffer[plane][thread_id];
  for (int y = 0; y < height; y++) {
    int x = 0;
    for (; x + 8 <= width; x += 8) {
      const uint16x8_t v = vld1q_u16(ptr + x);
      vst1q_f32(pad + x, vcvtq_f32_u32(vmovl_u16(vget_low_u16(v))));
      vst1q_f32(pad + x + 4, vcvtq_f32_u32(vmovl_u16(vget_high_u16(v))));
    }
    for (; x < width; x++)
      pad[x] = ptr[x];
    ptr += stride;
    pad += ep.padStrideElements[plane];
  }
}

// (int)(v + 0.5f) truncates like vcvtq_s32_f32, then the clamp to 0..peak of the C routine.
static inline uint32x4_t roundClamp(float32x4_t v, int32x4_t peak) {
  const int32x4_t i = vcvtq_s32_f32(vaddq_f32(v, vdupq_n_f32(0.5f)));
  return vreinterpretq_u32_s32(vminq_s32(vmaxq_s32(i, vdupq_n_s32(0)), peak));
}

template <>
void cast_from_pad_NEON<uint8_t>(EngineParams& ep, unsigned int thread_id, int plane, uint8_t* ptr, int depth, int stride, int width, int height)
{
  auto pad = ep.padBuffer[plane][thread_id];
  const int32x4_t peak = vdupq_n_s32(ep.peak);
  for (int y = 0; y < height; y++) {
    int x = 0;
    for (; x + 8 <= width; x += 8) {
      const uint16x8_t w = vcombine_u16(vmovn_u32(roundClamp(vld1q_f32(pad + x), peak)), vmovn_u32(roundClamp(vld1q_f32(pad + x + 4), peak)));
      vst1_u8(ptr + x, vmovn_u16(w));
    }
    for (; x < width; x++)
      ptr[x] = std::min(std::max(static_cast<int>(pad[x] + 0.5f), 0), ep.peak);
    ptr += stride;
    pad += ep.padStrideElements[plane];
  }
}

template <>
void cast_from_pad_NEON<uint16_t>(EngineParams& ep, unsigned int thread_id, int plane, uint8_t* ptr0, int depth, int stride, int width, int height)
{
  uint16_t* ptr = reinterpret_cast<uint16_t*>(ptr0);
  stride >>= 1;
  auto pad = ep.padBuffer[plane][thread_id];
  const int32x4_t peak = vdupq_n_s32(ep.peak);
  for (int y = 0; y < height; y++) {
    int x = 0;
    for (; x + 8 <= width; x += 8)
      vst1q_u16(ptr + x, vcombine_u16(vmovn_u32(roundClamp(vld1q_f32(pad + x), peak)), vmovn_u32(roundClamp(vld1q_f32(pad + x + 4), peak))));
    for (; x < width; x++)
      ptr[x] = std::min(std::max(static_cast<int>(pad[x] + 0.5f), 0), ep.peak);
    ptr += stride;
    pad += ep.padStrideElements[plane];
  }
}

#endif
