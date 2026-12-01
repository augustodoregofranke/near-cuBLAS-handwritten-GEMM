#pragma once

// Lightweight CUDA IntelliSense stubs for macOS / machines without local CUDA Toolkit.
// Only loaded by VS Code's IntelliSense via .vscode/c_cpp_properties.json (forcedInclude).
// Never included by nvcc during real GPU builds.

#ifdef __INTELLISENSE__

#include <cstddef>
#include <cstdint>

#ifndef __global__
#define __global__
#endif
#ifndef __device__
#define __device__
#endif
#ifndef __host__
#define __host__
#endif
#ifndef __shared__
#define __shared__
#endif
#ifndef __constant__
#define __constant__
#endif
#ifndef __managed__
#define __managed__
#endif
#ifndef __forceinline__
#define __forceinline__ inline
#endif
#ifndef __noinline__
#define __noinline__
#endif
#ifndef __launch_bounds__
#define __launch_bounds__(...)
#endif
#ifndef __align__
#define __align__(n) alignas(n)
#endif

struct uint3 {
  unsigned int x, y, z;
};

struct int3 {
  int x, y, z;
};

struct dim3 {
  unsigned int x, y, z;
  constexpr dim3(unsigned int vx = 1, unsigned int vy = 1, unsigned int vz = 1)
      : x(vx), y(vy), z(vz) {}
  constexpr dim3(uint3 v) : x(v.x), y(v.y), z(v.z) {}
};

struct alignas(8) float2 {
  float x, y;
};

struct alignas(16) float4 {
  float x, y, z, w;
};

struct alignas(16) double2 {
  double x, y;
};

inline float2 make_float2(float x, float y) { return {x, y}; }
inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }

extern const uint3 threadIdx;
extern const uint3 blockIdx;
extern const dim3 blockDim;
extern const dim3 gridDim;
extern const int warpSize;

void __syncthreads();
void __syncwarp(unsigned int mask = 0xffffffffu);
int __syncthreads_count(int predicate);
int __syncthreads_and(int predicate);
int __syncthreads_or(int predicate);

template <typename T>
T __ldg(const T* ptr);

template <typename T>
T __shfl_sync(unsigned int mask, T var, int srcLane, int width = 32);
template <typename T>
T __shfl_down_sync(unsigned int mask, T var, unsigned int delta, int width = 32);
template <typename T>
T __shfl_xor_sync(unsigned int mask, T var, int laneMask, int width = 32);

float atomicAdd(float* address, float val);
int atomicAdd(int* address, int val);
unsigned int atomicAdd(unsigned int* address, unsigned int val);

#endif  // __INTELLISENSE__
