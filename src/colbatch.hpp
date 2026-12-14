// Vertical passes on 16 neighbouring columns at once: every row of the batch is copied as one contiguous block, every
// lane computes its column with the formula F of the including file (the one of its single-column routines).
// Batches are only used where the symmetric extension reads no data left over from an earlier call.
#pragma once

#include "core.h"

namespace {

constexpr int kBatch = 16;

// Same index logic as symmetricExtension, each element being a row of kBatch values.
inline void extendRows(float* buf, const int size, const int leftExt, const int rightExt) {
  auto row = [buf](int i) { return buf + static_cast<size_t>(i) * kBatch; };
  int first = NPADDING;
  int last = NPADDING - 1 + size;
  const int originalLast = last;
  if (leftExt == 2) memcpy(row(--first), row(NPADDING), kBatch * sizeof(float));
  if (rightExt == 2) memcpy(row(++last), row(originalLast), kBatch * sizeof(float));
  int nextend = first;
  for (int i = 0; i < nextend; i++) memcpy(row(--first), row(NPADDING + 1 + i), kBatch * sizeof(float));
  const int idx = NPADDING + NPADDING - 1 + size;
  nextend = idx - last;
  for (int i = 0; i < nextend; i++) memcpy(row(++last), row(originalLast - 1 - i), kBatch * sizeof(float));
}

inline float* batchBuffer(std::vector<float>& v, int rows) {
  const size_t need = static_cast<size_t>(rows) * kBatch + 16;
  if (v.size() < need) v.resize(need);
  return v.data();
}

// Forward step of the columns src[0 .. kBatch-1] (height size): gather, extend, transform with F, scatter.
template <class F>
void batchForward(EngineParams& ep, float* src, const int stride, const int size, const int lowSize) {
  thread_local std::vector<float> bufIn, bufOut;
  const int rows = 2 * NPADDING + size + 16;
  float* in = batchBuffer(bufIn, rows);
  float* out = batchBuffer(bufOut, rows);
  for (int r = 0; r < size; r++) memcpy(in + static_cast<size_t>(NPADDING + r) * kBatch, src + static_cast<ptrdiff_t>(r) * stride, kBatch * sizeof(float));
  extendRows(in, size, 1, 1);
  for (int m = NPADDING; m < NPADDING + lowSize; m++) {
    F::low(ep, in, m, out + static_cast<size_t>(m) * kBatch);
    F::high(ep, in, m, out + static_cast<size_t>(m + lowSize) * kBatch);
  }
  for (int r = 0; r < size; r++) memcpy(src + static_cast<ptrdiff_t>(r) * stride, out + static_cast<size_t>(NPADDING + r) * kBatch, kBatch * sizeof(float));
}

// Inverse step of the columns src[0 .. kBatch-1] (height size): low and high halves extended apart, outputs gathered.
template <class F>
void batchInverse(EngineParams& ep, float* src, const int stride, const int size) {
  thread_local std::vector<float> bufLow, bufHigh, bufOut;
  const int lowSize = (size + 1) >> 1;
  const int highSize = size >> 1;
  const int rows = 2 * NPADDING + size + 16;
  float* low = batchBuffer(bufLow, rows);
  float* high = batchBuffer(bufHigh, rows);
  float* out = batchBuffer(bufOut, rows);
  for (int r = 0; r < lowSize; r++) memcpy(low + static_cast<size_t>(NPADDING + r) * kBatch, src + static_cast<ptrdiff_t>(r) * stride, kBatch * sizeof(float));
  for (int r = 0; r < highSize; r++) memcpy(high + static_cast<size_t>(NPADDING + r) * kBatch, src + static_cast<ptrdiff_t>(lowSize + r) * stride, kBatch * sizeof(float));
  extendRows(low, lowSize, 1, (size % 2 == 0) ? 2 : 1);
  extendRows(high, highSize, 2, (size % 2 == 0) ? 1 : 2);
  for (int j = NPADDING; j < NPADDING + size; j++) F::inverse(ep, low, high, j, out + static_cast<size_t>(j) * kBatch);
  for (int r = 0; r < size; r++) memcpy(src + static_cast<ptrdiff_t>(r) * stride, out + static_cast<size_t>(NPADDING + r) * kBatch, kBatch * sizeof(float));
}

// Forward vertical pass: batches where no extension reads leftovers (height 11 and more); the last column always
// takes the single-column routine so the shared temp buffers end as they would without batches.
template <class F, class Single>
void verticalForward(EngineParams& ep, float* src, const int stride, const int width, const int height, const int lowSize, Single single) {
  int j = 0;
  if (height >= 11)
    for (; j + kBatch < width; j += kBatch) batchForward<F>(ep, src + j, stride, height, lowSize);
  for (; j < width; j++) single(src + j);
}

// Inverse vertical pass: both halves need 11 values or more (height 22 and more).
template <class F, class Single>
void verticalInverse(EngineParams& ep, float* src, const int stride, const int width, const int height, Single single) {
  int j = 0;
  if (height >= 22)
    for (; j + kBatch < width; j += kBatch) batchInverse<F>(ep, src + j, stride, height);
  for (; j < width; j++) single(src + j);
}

}  // namespace
