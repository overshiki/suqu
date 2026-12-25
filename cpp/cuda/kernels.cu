#include "kernels.cuh"

#include <cuda_runtime.h>
#include <cuComplex.h>
#include <cusolverDn.h>

#include <algorithm>
#include <cstring>
#include <map>
#include <mutex>
#include <numeric>
#include <sstream>

namespace suqu::cuda {
namespace {

using Cpx = cuDoubleComplex;

static_assert(sizeof(Complex) == sizeof(Cpx), "complex size mismatch");
// cuDoubleComplex is 16-byte aligned whereas std::complex<double> is 8-byte
// aligned. Host buffers are only passed to cudaMemcpy (void*); only cudaMalloc
// pointers (>=256-byte aligned) are dereferenced as Cpx.

constexpr int kRkSteps = 200;
constexpr int kMaxDensityDim = 64;
constexpr int kMaxWarpDim = 16;
constexpr std::size_t kPoolMaxCachedBytes = 512ULL * 1024 * 1024;
constexpr std::size_t kPoolMaxPerBucket = 16;

struct PoolState {
  std::map<std::size_t, std::vector<void*>> buckets;
  std::size_t cached_bytes = 0;
};

thread_local PoolState g_pool;

std::size_t round_bytes(std::size_t bytes) {
  if (bytes == 0) bytes = 1;
  return (bytes + 255) & ~static_cast<std::size_t>(255);
}

void* pool_acquire(std::size_t bytes) {
  const std::size_t rounded = round_bytes(bytes);
  auto it = g_pool.buckets.find(rounded);
  if (it != g_pool.buckets.end() && !it->second.empty()) {
    void* ptr = it->second.back();
    it->second.pop_back();
    g_pool.cached_bytes -= rounded;
    return ptr;
  }
  void* ptr = nullptr;
  cudaError_t err = cudaMalloc(&ptr, rounded);
  if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
  return ptr;
}

void pool_release(void* ptr, std::size_t bytes) {
  if (ptr == nullptr) return;
  const std::size_t rounded = round_bytes(bytes);
  auto& bucket = g_pool.buckets[rounded];
  if (bucket.size() < kPoolMaxPerBucket && g_pool.cached_bytes + rounded <= kPoolMaxCachedBytes) {
    bucket.push_back(ptr);
    g_pool.cached_bytes += rounded;
  } else {
    cudaFree(ptr);
  }
}

template <typename T>
class DeviceBuffer {
 public:
  DeviceBuffer() = default;
  explicit DeviceBuffer(std::size_t count) { allocate(count); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  ~DeviceBuffer() { reset(); }

  void allocate(std::size_t count) {
    reset();
    if (count == 0) count = 1;
    bytes_ = count * sizeof(T);
    ptr_ = static_cast<T*>(pool_acquire(bytes_));
  }

  void reset() {
    if (ptr_ != nullptr) {
      pool_release(ptr_, bytes_);
      ptr_ = nullptr;
      bytes_ = 0;
    }
  }

  T* get() const { return ptr_; }

 private:
  T* ptr_ = nullptr;
  std::size_t bytes_ = 0;
};

std::string cuda_error(const char* prefix, cudaError_t err) {
  std::ostringstream os;
  os << prefix << ": " << cudaGetErrorString(err);
  return os.str();
}

__device__ __forceinline__ Cpx cpx(double re, double im) { return make_cuDoubleComplex(re, im); }
__device__ __forceinline__ Cpx cadd(Cpx a, Cpx b) { return make_cuDoubleComplex(a.x + b.x, a.y + b.y); }
__device__ __forceinline__ Cpx csub(Cpx a, Cpx b) { return make_cuDoubleComplex(a.x - b.x, a.y - b.y); }
__device__ __forceinline__ Cpx cmul(Cpx a, Cpx b) {
  return make_cuDoubleComplex(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}
__device__ __forceinline__ Cpx cscale(Cpx a, double s) { return make_cuDoubleComplex(a.x * s, a.y * s); }
__device__ __forceinline__ Cpx cconj(Cpx a) { return make_cuDoubleComplex(a.x, -a.y); }
__device__ __forceinline__ Cpx cneg_i(Cpx a) { return make_cuDoubleComplex(a.y, -a.x); }
__device__ __forceinline__ double cnorm(Cpx a) { return a.x * a.x + a.y * a.y; }
__device__ __forceinline__ bool cis_zero(Cpx a) { return a.x == 0.0 && a.y == 0.0; }

__device__ __forceinline__ Cpx shfl(Cpx v, int lane) {
  return make_cuDoubleComplex(__shfl_sync(0xffffffffu, v.x, lane),
                              __shfl_sync(0xffffffffu, v.y, lane));
}

// During RK4 output interval `interval` (1 <= interval < T), every stage time
// lies in [tp[interval - 1], tp[interval]], so the bracketing sample segment is
// always `interval - 1`. Loading its endpoints once per interval removes all
// binary searches and global sample traffic from the 200-step inner loop.
__device__ __forceinline__ Cpx interp_segment(Cpx s0, Cpx ds, double t0, double t1,
                                              double inv_span, double t) {
  if (t <= t0) return s0;
  if (t >= t1) return cadd(s0, ds);
  return cadd(s0, cscale(ds, (t - t0) * inv_span));
}

// ---------------------------------------------------------------------------
// Closed-system RK4: one warp per case, matrix rows held in registers.
// ---------------------------------------------------------------------------

template <int D, int K>
__device__ __forceinline__ Cpx warp_matvec(int lane, Cpx x, const Cpx* h0_row,
                                           const Cpx* d0_row, const Cpx* d1_row,
                                           const Cpx* coeff) {
  Cpx acc = cpx(0.0, 0.0);
  const bool has0 = (K >= 1) && !cis_zero(coeff[0]);
  const bool has1 = (K >= 2) && !cis_zero(coeff[1]);
  #pragma unroll
  for (int c = 0; c < D; ++c) {
    Cpx xc = shfl(x, c);
    if (lane < D) {
      Cpx h = h0_row[c];
      if constexpr (K >= 1) {
        if (has0) h = cadd(h, cmul(coeff[0], d0_row[c]));
      }
      if constexpr (K >= 2) {
        if (has1) h = cadd(h, cmul(coeff[1], d1_row[c]));
      }
      acc = cadd(acc, cmul(h, xc));
    }
  }
  return cneg_i(acc);
}

template <int D, int K>
__global__ void ket_warp_kernel(
    int B, int max_T, const Cpx* __restrict__ h0_all, const Cpx* __restrict__ drives_all,
    const Cpx* __restrict__ samples_all, const double* __restrict__ tp_all,
    const Cpx* __restrict__ init_all, const int* __restrict__ num_times,
    int renormalize, int store_all_times, int* __restrict__ work_counter,
    Cpx* __restrict__ out_all) {
  const int lane = threadIdx.x & 31;
  for (;;) {
    const int next = (lane == 0) ? atomicAdd(work_counter, 1) : 0;
    const int b = __shfl_sync(0xffffffffu, next, 0);
    if (b >= B) break;
    const int T = num_times[b];
    const double* tp = tp_all + b * max_T;
    const Cpx* samp = samples_all + b * K * max_T;
    const Cpx* h0 = h0_all + b * D * D;
    const Cpx* drv = drives_all + b * K * D * D;

    Cpx h0_row[D];
    Cpx d0_row[D];
    Cpx d1_row[D];
    if (lane < D) {
      #pragma unroll
      for (int c = 0; c < D; ++c) {
        h0_row[c] = h0[c * D + lane];
        if constexpr (K >= 1) d0_row[c] = drv[c * D + lane];
        if constexpr (K >= 2) d1_row[c] = drv[D * D + c * D + lane];
      }
    }

    Cpx state = (lane < D) ? init_all[b * D + lane] : cpx(0.0, 0.0);
    if (store_all_times && lane < D) out_all[(b * max_T) * D + lane] = state;

    for (int interval = 1; interval < T; ++interval) {
      const double t_start = tp[interval - 1];
      const double t_end = tp[interval];
      const double dt = (t_end - t_start) / kRkSteps;
      const double inv_span = 1.0 / (t_end - t_start);
      Cpx s0_0 = cpx(0.0, 0.0), ds_0 = cpx(0.0, 0.0);
      Cpx s0_1 = cpx(0.0, 0.0), ds_1 = cpx(0.0, 0.0);
      if constexpr (K >= 1) {
        s0_0 = samp[interval - 1];
        ds_0 = csub(samp[interval], s0_0);
      }
      if constexpr (K >= 2) {
        s0_1 = samp[max_T + interval - 1];
        ds_1 = csub(samp[max_T + interval], s0_1);
      }
      for (int step = 0; step < kRkSteps; ++step) {
        const double t = t_start + step * dt;
        const double t_mid = t + 0.5 * dt;
        const double t_next = t + dt;
        Cpx c_t[2] = {cpx(0.0, 0.0), cpx(0.0, 0.0)};
        Cpx c_mid[2] = {cpx(0.0, 0.0), cpx(0.0, 0.0)};
        Cpx c_end[2] = {cpx(0.0, 0.0), cpx(0.0, 0.0)};
        if constexpr (K >= 1) {
          c_t[0] = interp_segment(s0_0, ds_0, t_start, t_end, inv_span, t);
          c_mid[0] = interp_segment(s0_0, ds_0, t_start, t_end, inv_span, t_mid);
          c_end[0] = interp_segment(s0_0, ds_0, t_start, t_end, inv_span, t_next);
        }
        if constexpr (K >= 2) {
          c_t[1] = interp_segment(s0_1, ds_1, t_start, t_end, inv_span, t);
          c_mid[1] = interp_segment(s0_1, ds_1, t_start, t_end, inv_span, t_mid);
          c_end[1] = interp_segment(s0_1, ds_1, t_start, t_end, inv_span, t_next);
        }
        Cpx x = state;
        Cpx k1 = warp_matvec<D, K>(lane, x, h0_row, d0_row, d1_row, c_t);
        x = cadd(state, cscale(k1, 0.5 * dt));
        Cpx k2 = warp_matvec<D, K>(lane, x, h0_row, d0_row, d1_row, c_mid);
        x = cadd(state, cscale(k2, 0.5 * dt));
        Cpx k3 = warp_matvec<D, K>(lane, x, h0_row, d0_row, d1_row, c_mid);
        x = cadd(state, cscale(k3, dt));
        Cpx k4 = warp_matvec<D, K>(lane, x, h0_row, d0_row, d1_row, c_end);
        state = cadd(state, cscale(cadd(cadd(cadd(k1, cscale(k2, 2.0)), cscale(k3, 2.0)), k4), dt / 6.0));
      }
      if (renormalize) {
        double nrm2 = (lane < D) ? cnorm(state) : 0.0;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) nrm2 += __shfl_xor_sync(0xffffffffu, nrm2, off);
        state = cscale(state, 1.0 / sqrt(nrm2));
      }
      if (store_all_times && lane < D) out_all[(b * max_T + interval) * D + lane] = state;
    }
    if (!store_all_times && lane < D) out_all[(b * max_T) * D + lane] = state;
  }
}

template <int D>
bool dispatch_warp_k(int K, int B, int max_T, const Cpx* h0, const Cpx* drv,
                     const Cpx* samp, const double* tp, const Cpx* init, const int* nt,
                     int renorm, int store_all, int* work_counter, Cpx* out, std::string& error) {
  // One warp per block: each active case gets its own SM so FP64 units are not
  // shared across cases on GeForce GPUs (which have few FP64 lanes per SM).
  const int threads = 32;
  const int blocks = std::max(1, std::min(B, 2 * sm_count()));
  switch (K) {
    case 0:
      ket_warp_kernel<D, 0><<<blocks, threads>>>(B, max_T, h0, drv, samp, tp, init, nt, renorm, store_all, work_counter, out);
      break;
    case 1:
      ket_warp_kernel<D, 1><<<blocks, threads>>>(B, max_T, h0, drv, samp, tp, init, nt, renorm, store_all, work_counter, out);
      break;
    case 2:
      ket_warp_kernel<D, 2><<<blocks, threads>>>(B, max_T, h0, drv, samp, tp, init, nt, renorm, store_all, work_counter, out);
      break;
    default:
      return false;
  }
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    error = cuda_error("ket_warp_kernel launch failed", err);
    return false;
  }
  return true;
}

template <typename F>
bool dispatch_warp_d(int d, int K, F&& fn, std::string& error) {
  switch (d) {
    case 2: return fn.template operator()<2>(K, error);
    case 3: return fn.template operator()<3>(K, error);
    case 4: return fn.template operator()<4>(K, error);
    case 8: return fn.template operator()<8>(K, error);
    case 16: return fn.template operator()<16>(K, error);
    default: return false;
  }
}

// ---------------------------------------------------------------------------
// Closed-system RK4: one 256-thread block per case, state in shared memory.
// ---------------------------------------------------------------------------

__device__ __forceinline__ Cpx block_h_matvec(int r, int d, int K,
                                              const Cpx* h0, const Cpx* drv,
                                              const Cpx* coeff, const Cpx* sh_x) {
  Cpx acc = cpx(0.0, 0.0);
  for (int c = 0; c < d; ++c) {
    Cpx h = h0[r + c * d];
    for (int k = 0; k < K; ++k) {
      Cpx ck = coeff[k];
      if (!cis_zero(ck)) h = cadd(h, cmul(ck, drv[(k * d + c) * d + r]));
    }
    acc = cadd(acc, cmul(h, sh_x[c]));
  }
  return cneg_i(acc);
}

__global__ void ket_block_kernel(
    int B, int d, int K, int max_T, const Cpx* __restrict__ h0_all,
    const Cpx* __restrict__ drives_all, const Cpx* __restrict__ samples_all,
    const double* __restrict__ tp_all, const Cpx* __restrict__ init_all,
    const int* __restrict__ num_times, int renormalize, int store_all_times,
    int* __restrict__ work_counter, Cpx* __restrict__ out_all) {
  extern __shared__ Cpx sh[];
  Cpx* sh_psi = sh;
  Cpx* sh_x = sh_psi + d;
  Cpx* sh_k[4] = {sh_x + d, sh_x + 2 * d, sh_x + 3 * d, sh_x + 4 * d};
  Cpx* sh_coeff = sh_x + 5 * d;
  __shared__ double sh_reduce[32];
  __shared__ double sh_norm;
  __shared__ int sh_case;

  const int tid = threadIdx.x;
  for (;;) {
    if (tid == 0) sh_case = atomicAdd(work_counter, 1);
    __syncthreads();
    const int b = sh_case;
    if (b >= B) break;

    const int T = num_times[b];
    const double* tp = tp_all + b * max_T;
    const Cpx* samp = samples_all + b * K * max_T;
    const Cpx* h0 = h0_all + b * d * d;
    const Cpx* drv = drives_all + b * K * d * d;

    for (int i = tid; i < d; i += blockDim.x) {
      sh_psi[i] = init_all[b * d + i];
      if (store_all_times) out_all[(b * max_T) * d + i] = sh_psi[i];
    }
    __syncthreads();

    for (int interval = 1; interval < T; ++interval) {
      const double t_start = tp[interval - 1];
      const double t_end = tp[interval];
      const double dt = (t_end - t_start) / kRkSteps;
      const double inv_span = 1.0 / (t_end - t_start);
      for (int step = 0; step < kRkSteps; ++step) {
        const double t = t_start + step * dt;
        if (tid == 0) {
          for (int k = 0; k < K; ++k) {
            const Cpx* sk = samp + k * max_T;
            Cpx s0 = sk[interval - 1];
            Cpx ds = csub(sk[interval], s0);
            sh_coeff[k] = interp_segment(s0, ds, t_start, t_end, inv_span, t);
            sh_coeff[K + k] = interp_segment(s0, ds, t_start, t_end, inv_span, t + 0.5 * dt);
            sh_coeff[2 * K + k] = interp_segment(s0, ds, t_start, t_end, inv_span, t + dt);
          }
        }
        __syncthreads();
        for (int stage = 0; stage < 4; ++stage) {
          const Cpx* coeff = (stage == 0) ? sh_coeff : (stage == 3 ? sh_coeff + 2 * K : sh_coeff + K);
          const double scale = (stage == 0) ? 0.0 : (stage == 3 ? dt : 0.5 * dt);
          const Cpx* prev = (stage == 0) ? nullptr : sh_k[stage - 1];
          for (int i = tid; i < d; i += blockDim.x)
            sh_x[i] = (prev == nullptr) ? sh_psi[i] : cadd(sh_psi[i], cscale(prev[i], scale));
          __syncthreads();
          for (int i = tid; i < d; i += blockDim.x)
            sh_k[stage][i] = block_h_matvec(i, d, K, h0, drv, coeff, sh_x);
          __syncthreads();
        }
        for (int i = tid; i < d; i += blockDim.x)
          sh_psi[i] = cadd(sh_psi[i], cscale(cadd(cadd(cadd(sh_k[0][i], cscale(sh_k[1][i], 2.0)),
                                                      cscale(sh_k[2][i], 2.0)), sh_k[3][i]), dt / 6.0));
        __syncthreads();
      }
      if (renormalize) {
        double local = 0.0;
        for (int i = tid; i < d; i += blockDim.x) local += cnorm(sh_psi[i]);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) local += __shfl_xor_sync(0xffffffffu, local, off);
        if ((tid & 31) == 0) sh_reduce[tid >> 5] = local;
        __syncthreads();
        if (tid == 0) {
          double sum = 0.0;
          for (int w = 0; w < (blockDim.x + 31) / 32; ++w) sum += sh_reduce[w];
          sh_norm = sum;
        }
        __syncthreads();
        const double inv = 1.0 / sqrt(sh_norm);
        for (int i = tid; i < d; i += blockDim.x) sh_psi[i] = cscale(sh_psi[i], inv);
        __syncthreads();
      }
      if (store_all_times) {
        for (int i = tid; i < d; i += blockDim.x) out_all[(b * max_T + interval) * d + i] = sh_psi[i];
      }
    }
    if (!store_all_times) {
      for (int i = tid; i < d; i += blockDim.x) out_all[(b * max_T) * d + i] = sh_psi[i];
    }
    __syncthreads();
  }
}

// ---------------------------------------------------------------------------
// Open-system Lindblad RK4: register warp kernel for small D (D*D <= 32).
// ---------------------------------------------------------------------------

enum class Trans { None, ConjTrans };

template <int D>
__device__ __forceinline__ Cpx gemm_warp(int lane, Cpx a, Cpx b, Trans ta, Trans tb) {
  const int r = lane % D;
  const int c = lane / D;
  Cpx acc = cpx(0.0, 0.0);
  #pragma unroll
  for (int m = 0; m < D; ++m) {
    const int a_lane = (ta == Trans::None) ? (r + m * D) : (m + r * D);
    const int b_lane = (tb == Trans::None) ? (m + c * D) : (c + m * D);
    Cpx av = shfl(a, a_lane & 31);
    Cpx bv = shfl(b, b_lane & 31);
    if (lane < D * D) {
      if (ta == Trans::ConjTrans) av = cconj(av);
      if (tb == Trans::ConjTrans) bv = cconj(bv);
      acc = cadd(acc, cmul(av, bv));
    }
  }
  return acc;
}

template <int D, int K, int C>
__global__ void lindblad_warp_kernel(
    int B, int max_T, const Cpx* __restrict__ h0_all, const Cpx* __restrict__ drives_all,
    const Cpx* __restrict__ samples_all, const double* __restrict__ tp_all,
    const Cpx* __restrict__ init_all, const Cpx* __restrict__ collapse_all,
    const Cpx* __restrict__ ldl_all, const int* __restrict__ num_times,
    const int* __restrict__ h0_diag_all, const int* __restrict__ drv_diag_all,
    const int* __restrict__ col_kind_all, const int* __restrict__ col_p_all,
    const int* __restrict__ col_q_all, const double* __restrict__ col_w_all,
    const Cpx* __restrict__ diag_coeff_all,
    int* __restrict__ work_counter, Cpx* __restrict__ out_all) {
  const int lane = threadIdx.x;
  const int r = lane % D;
  const int c = lane / D;
  const bool active = (lane < D * D);

  for (;;) {
    const int next = (lane == 0) ? atomicAdd(work_counter, 1) : 0;
    const int b = __shfl_sync(0xffffffffu, next, 0);
    if (b >= B) break;

    const int T = num_times[b];
    const double* tp = tp_all + b * max_T;
    const Cpx* samp = samples_all + b * K * max_T;
    const Cpx* h0 = h0_all + b * D * D;
    const Cpx* drv = drives_all + b * K * D * D;
    const Cpx* col = collapse_all + b * C * D * D;
    const Cpx* ldl = ldl_all + b * C * D * D;

    const int h0_is_diag = h0_diag_all[b];
    const Cpx h0_diag = (lane < D) ? h0[lane + lane * D] : cpx(0.0, 0.0);
    Cpx h0_r = active ? h0[lane] : cpx(0.0, 0.0);
    Cpx drv_r[K > 0 ? K : 1];
    Cpx drv_diag[K > 0 ? K : 1];
    int drv_is_diag[K > 0 ? K : 1];
    Cpx col_r[C > 0 ? C : 1];
    Cpx ldl_r[C > 0 ? C : 1];
    int col_kind[C > 0 ? C : 1];
    int col_p[C > 0 ? C : 1];
    int col_q[C > 0 ? C : 1];
    double col_w[C > 0 ? C : 1];
    Cpx diag_c[C > 0 ? C : 1];
    #pragma unroll
    for (int k = 0; k < K; ++k) {
      drv_is_diag[k] = drv_diag_all[b * K + k];
      drv_diag[k] = (lane < D) ? drv[k * D * D + lane + lane * D] : cpx(0.0, 0.0);
      drv_r[k] = active ? drv[k * D * D + lane] : cpx(0.0, 0.0);
    }
    #pragma unroll
    for (int k = 0; k < C; ++k) {
      col_kind[k] = col_kind_all[b * C + k];
      col_p[k] = col_p_all[b * C + k];
      col_q[k] = col_q_all[b * C + k];
      col_w[k] = col_w_all[b * C + k];
      diag_c[k] = active ? diag_coeff_all[(b * C + k) * D * D + lane] : cpx(0.0, 0.0);
      col_r[k] = active ? col[k * D * D + lane] : cpx(0.0, 0.0);
      ldl_r[k] = active ? ldl[k * D * D + lane] : cpx(0.0, 0.0);
    }

    Cpx init_lane = (lane < D) ? init_all[b * D + lane] : cpx(0.0, 0.0);
    Cpx init_r = shfl(init_lane, r);
    Cpx init_c = shfl(init_lane, c);
    Cpx cur = active ? cmul(init_r, cconj(init_c)) : cpx(0.0, 0.0);
    if (active) out_all[(b * max_T) * D * D + lane] = cur;

    for (int interval = 1; interval < T; ++interval) {
      const double t_start = tp[interval - 1];
      const double t_end = tp[interval];
      const double dt = (t_end - t_start) / kRkSteps;
      const double inv_span = 1.0 / (t_end - t_start);
      Cpx s0[K > 0 ? K : 1];
      Cpx ds[K > 0 ? K : 1];
      #pragma unroll
      for (int k = 0; k < K; ++k) {
        s0[k] = samp[k * max_T + interval - 1];
        ds[k] = csub(samp[k * max_T + interval], s0[k]);
      }

      for (int step = 0; step < kRkSteps; ++step) {
        const double t = t_start + step * dt;
        Cpx ks[4];
        #pragma unroll
        for (int stage = 0; stage < 4; ++stage) {
          const double tq = (stage == 0) ? t : (stage == 3 ? t + dt : t + 0.5 * dt);
          const double sc = (stage == 0) ? 0.0 : (stage == 3 ? dt : 0.5 * dt);
          Cpx rho_in = (stage == 0) ? cur : cadd(cur, cscale(ks[stage - 1], sc));
          Cpx ck_arr[K > 0 ? K : 1];
          bool h_is_diag = (h0_is_diag != 0);
          #pragma unroll
          for (int k = 0; k < K; ++k) {
            ck_arr[k] = interp_segment(s0[k], ds[k], t_start, t_end, inv_span, tq);
            if (!cis_zero(ck_arr[k]) && !drv_is_diag[k]) h_is_diag = false;
          }
          Cpx h = h0_r;
          Cpx h_diag = h0_diag;
          if (h_is_diag) {
            #pragma unroll
            for (int k = 0; k < K; ++k)
              if (!cis_zero(ck_arr[k])) h_diag = cadd(h_diag, cmul(ck_arr[k], drv_diag[k]));
          } else {
            #pragma unroll
            for (int k = 0; k < K; ++k)
              if (!cis_zero(ck_arr[k])) h = cadd(h, cmul(ck_arr[k], drv_r[k]));
          }
          Cpx dr;
          if (h_is_diag) {
            Cpx hr_eig = shfl(h_diag, r);
            Cpx hc_eig = shfl(h_diag, c);
            dr = cneg_i(cmul(rho_in, csub(hr_eig, hc_eig)));
          } else {
            Cpx hr = gemm_warp<D>(lane, h, rho_in, Trans::None, Trans::None);
            Cpx rh = gemm_warp<D>(lane, rho_in, h, Trans::None, Trans::None);
            dr = cneg_i(csub(hr, rh));
          }
          #pragma unroll
          for (int k = 0; k < C; ++k) {
            if (col_kind[k] == static_cast<int>(CollapseKind::SingleEntry)) {
              const int p = col_p[k];
              const int q = col_q[k];
              const double w = col_w[k];
              Cpx rqq = shfl(rho_in, (q + q * D) & 31);
              if (active) {
                if (r == p && c == p) dr = cadd(dr, cscale(rqq, w));
                if (r == q) dr = csub(dr, cscale(rho_in, 0.5 * w));
                if (c == q) dr = csub(dr, cscale(rho_in, 0.5 * w));
              }
            } else if (col_kind[k] == static_cast<int>(CollapseKind::Diagonal)) {
              if (active) dr = cadd(dr, cmul(diag_c[k], rho_in));
            } else {
              Cpx lr = gemm_warp<D>(lane, col_r[k], rho_in, Trans::None, Trans::None);
              Cpx lrl = gemm_warp<D>(lane, lr, col_r[k], Trans::None, Trans::ConjTrans);
              Cpx p1 = gemm_warp<D>(lane, ldl_r[k], rho_in, Trans::None, Trans::None);
              Cpx p2 = gemm_warp<D>(lane, rho_in, ldl_r[k], Trans::None, Trans::None);
              dr = cadd(dr, csub(lrl, cscale(cadd(p1, p2), 0.5)));
            }
          }
          ks[stage] = dr;
        }
        cur = cadd(cur, cscale(cadd(cadd(cadd(ks[0], cscale(ks[1], 2.0)), cscale(ks[2], 2.0)), ks[3]), dt / 6.0));
      }

      Cpx cur_tc = shfl(cur, (c + r * D) & 31);
      Cpx rho = active ? cscale(cadd(cur, cconj(cur_tc)), 0.5) : cpx(0.0, 0.0);
      double tr = (active && r == c) ? rho.x : 0.0;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) tr += __shfl_xor_sync(0xffffffffu, tr, off);
      if (active && tr != 0.0) rho = cscale(rho, 1.0 / tr);
      cur = rho;
      if (active) out_all[(b * max_T + interval) * D * D + lane] = rho;
    }
  }
}

template <int D>
bool dispatch_lindblad_warp_kc(int K, int C, int B, int max_T, const Cpx* h0, const Cpx* drv,
                               const Cpx* samp, const double* tp, const Cpx* init,
                               const Cpx* col, const Cpx* ldl, const int* nt,
                               const int* h0_diag, const int* drv_diag,
                               const int* col_kind, const int* col_p, const int* col_q,
                               const double* col_w, const Cpx* diag_coeff,
                               int* work_counter, Cpx* out) {
  const int blocks = std::max(1, std::min(B, 2 * sm_count()));
  #define SUQU_LAUNCH_LIND_WARP(KV, CV) \
    lindblad_warp_kernel<D, KV, CV><<<blocks, 32>>>(B, max_T, h0, drv, samp, tp, init, col, ldl, nt, \
                                                    h0_diag, drv_diag, col_kind, col_p, col_q, col_w, diag_coeff, \
                                                    work_counter, out)
  #define SUQU_LIND_WARP_C(KV) \
    case KV: \
      switch (C) { \
        case 0: SUQU_LAUNCH_LIND_WARP(KV, 0); break; \
        case 1: SUQU_LAUNCH_LIND_WARP(KV, 1); break; \
        case 2: SUQU_LAUNCH_LIND_WARP(KV, 2); break; \
        case 3: SUQU_LAUNCH_LIND_WARP(KV, 3); break; \
        default: return false; \
      } \
      break
  switch (K) {
    SUQU_LIND_WARP_C(0);
    SUQU_LIND_WARP_C(1);
    SUQU_LIND_WARP_C(2);
    default: return false;
  }
  #undef SUQU_LIND_WARP_C
  #undef SUQU_LAUNCH_LIND_WARP
  return true;
}

template <typename F>
bool dispatch_lindblad_warp_d(int d, F&& fn) {
  switch (d) {
    case 2: return fn.template operator()<2>();
    case 3: return fn.template operator()<3>();
    case 4: return fn.template operator()<4>();
    default: return false;
  }
}

// ---------------------------------------------------------------------------
// Open-system Lindblad RK4: one 256-thread block per case, tiled GEMM.
// ---------------------------------------------------------------------------

__device__ __forceinline__ Cpx load_op(const Cpx* A, int ld, int r, int c, Trans op) {
  if (op == Trans::None) return A[r + c * ld];
  return cconj(A[c + r * ld]);
}

__device__ void gemm_shared(Cpx* C, const Cpx* A, const Cpx* B, int d,
                            Trans ta, Trans tb, Cpx alpha, Cpx beta,
                            Cpx (&As)[16][17], Cpx (&Bs)[16][17]) {
  const int tx = threadIdx.x & 15;
  const int ty = threadIdx.x >> 4;
  const int tiles = (d + 15) >> 4;
  const bool beta_zero = cis_zero(beta);
  for (int tr = 0; tr < tiles; ++tr) {
    for (int tc = 0; tc < tiles; ++tc) {
      const int row = tr * 16 + ty;
      const int col = tc * 16 + tx;
      Cpx acc = cpx(0.0, 0.0);
      for (int k0 = 0; k0 < d; k0 += 16) {
        const int ar = tr * 16 + ty;
        const int ac = k0 + tx;
        const int br = k0 + ty;
        const int bc = tc * 16 + tx;
        As[ty][tx] = (ar < d && ac < d) ? load_op(A, d, ar, ac, ta) : cpx(0.0, 0.0);
        Bs[ty][tx] = (br < d && bc < d) ? load_op(B, d, br, bc, tb) : cpx(0.0, 0.0);
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) acc = cadd(acc, cmul(As[ty][kk], Bs[kk][tx]));
        __syncthreads();
      }
      if (row < d && col < d) {
        Cpx prev = beta_zero ? cpx(0.0, 0.0) : C[row + col * d];
        C[row + col * d] = cadd(cmul(alpha, acc), cmul(beta, prev));
      }
      __syncthreads();
    }
  }
}

__device__ void lindblad_rhs(
    int d, int K, int C_count, const Cpx* h0, const Cpx* drives,
    const Cpx* samples, const double* tp, int interval, int max_T,
    const Cpx* collapse, const Cpx* ldl, const Cpx* sh_rho, double t,
    int h0_is_diag, const int* drv_diag, const int* col_kind,
    const int* col_p, const int* col_q, const double* col_w,
    const Cpx* diag_coeff,
    Cpx* sh_h, Cpx* sh_hdiag, int* sh_h_is_diag, Cpx* sh_dr,
    Cpx* tmp1, Cpx* tmp2, Cpx (&As)[16][17], Cpx (&Bs)[16][17]) {
  const int n2 = d * d;
  for (int idx = threadIdx.x; idx < n2; idx += blockDim.x) sh_h[idx] = h0[idx];
  if (threadIdx.x == 0) sh_h_is_diag[0] = h0_is_diag;
  __syncthreads();
  const double t0 = tp[interval - 1];
  const double t1 = tp[interval];
  const double inv_span = 1.0 / (t1 - t0);
  for (int k = 0; k < K; ++k) {
    const Cpx* sk = samples + k * max_T;
    Cpx s0 = sk[interval - 1];
    Cpx ds = csub(sk[interval], s0);
    Cpx ck = interp_segment(s0, ds, t0, t1, inv_span, t);
    if (!cis_zero(ck)) {
      if (threadIdx.x == 0 && !drv_diag[k]) sh_h_is_diag[0] = 0;
      const Cpx* dk = drives + k * n2;
      for (int idx = threadIdx.x; idx < n2; idx += blockDim.x)
        sh_h[idx] = cadd(sh_h[idx], cmul(ck, dk[idx]));
    }
    __syncthreads();
  }
  if (threadIdx.x < d) sh_hdiag[threadIdx.x] = sh_h[threadIdx.x + threadIdx.x * d];
  __syncthreads();

  if (sh_h_is_diag[0]) {
    for (int idx = threadIdx.x; idx < n2; idx += blockDim.x) {
      const int r = idx % d;
      const int c = idx / d;
      sh_dr[idx] = cneg_i(cmul(sh_rho[idx], csub(sh_hdiag[r], sh_hdiag[c])));
    }
    __syncthreads();
  } else {
    gemm_shared(sh_dr, sh_h, sh_rho, d, Trans::None, Trans::None, cpx(1.0, 0.0), cpx(0.0, 0.0), As, Bs);
    gemm_shared(sh_dr, sh_rho, sh_h, d, Trans::None, Trans::None, cpx(-1.0, 0.0), cpx(1.0, 0.0), As, Bs);
    for (int idx = threadIdx.x; idx < n2; idx += blockDim.x) sh_dr[idx] = cneg_i(sh_dr[idx]);
    __syncthreads();
  }

  for (int k = 0; k < C_count; ++k) {
    const int kind = col_kind[k];
    if (kind == static_cast<int>(CollapseKind::SingleEntry)) {
      const int p = col_p[k];
      const int q = col_q[k];
      const double w = col_w[k];
      const Cpx rqq = sh_rho[q + q * d];
      for (int idx = threadIdx.x; idx < n2; idx += blockDim.x) {
        const int r = idx % d;
        const int c = idx / d;
        Cpx term = cpx(0.0, 0.0);
        if (r == p && c == p) term = cadd(term, cscale(rqq, w));
        if (r == q) term = csub(term, cscale(sh_rho[idx], 0.5 * w));
        if (c == q) term = csub(term, cscale(sh_rho[idx], 0.5 * w));
        sh_dr[idx] = cadd(sh_dr[idx], term);
      }
      __syncthreads();
    } else if (kind == static_cast<int>(CollapseKind::Diagonal)) {
      const Cpx* dc = diag_coeff + k * n2;
      for (int idx = threadIdx.x; idx < n2; idx += blockDim.x)
        sh_dr[idx] = cadd(sh_dr[idx], cmul(dc[idx], sh_rho[idx]));
      __syncthreads();
    } else {
      const Cpx* L = collapse + k * n2;
      const Cpx* Ldl = ldl + k * n2;
      gemm_shared(tmp1, L, sh_rho, d, Trans::None, Trans::None, cpx(1.0, 0.0), cpx(0.0, 0.0), As, Bs);
      gemm_shared(tmp2, tmp1, L, d, Trans::None, Trans::ConjTrans, cpx(1.0, 0.0), cpx(0.0, 0.0), As, Bs);
      gemm_shared(tmp1, Ldl, sh_rho, d, Trans::None, Trans::None, cpx(1.0, 0.0), cpx(0.0, 0.0), As, Bs);
      gemm_shared(tmp1, sh_rho, Ldl, d, Trans::None, Trans::None, cpx(1.0, 0.0), cpx(1.0, 0.0), As, Bs);
      for (int idx = threadIdx.x; idx < n2; idx += blockDim.x)
        sh_dr[idx] = cadd(sh_dr[idx], csub(tmp2[idx], cscale(tmp1[idx], 0.5)));
      __syncthreads();
    }
  }
}

__global__ void lindblad_block_kernel(
    int B, int d, int K, int C_count, int max_T,
    const Cpx* __restrict__ h0_all, const Cpx* __restrict__ drives_all,
    const Cpx* __restrict__ samples_all, const double* __restrict__ tp_all,
    const Cpx* __restrict__ init_all, const Cpx* __restrict__ collapse_all,
    const Cpx* __restrict__ ldl_all, const int* __restrict__ num_times,
    const int* __restrict__ h0_diag_all, const int* __restrict__ drv_diag_all,
    const int* __restrict__ col_kind_all, const int* __restrict__ col_p_all,
    const int* __restrict__ col_q_all, const double* __restrict__ col_w_all,
    const Cpx* __restrict__ diag_coeff_all,
    int* __restrict__ work_counter, Cpx* __restrict__ scratch_all,
    Cpx* __restrict__ out_all) {
  const int n2 = d * d;
  extern __shared__ Cpx sh[];
  Cpx* sh_rho = sh;
  Cpx* sh_h = sh_rho + n2;
  Cpx* sh_dr = sh_h + n2;
  Cpx* sh_hdiag = sh_dr + n2;
  __shared__ Cpx As[16][17];
  __shared__ Cpx Bs[16][17];
  __shared__ double sh_reduce[32];
  __shared__ double sh_trace;
  __shared__ int sh_case;
  __shared__ int sh_h_is_diag;

  const int tid = threadIdx.x;
  for (;;) {
    if (tid == 0) sh_case = atomicAdd(work_counter, 1);
    __syncthreads();
    const int b = sh_case;
    if (b >= B) break;

    const int T = num_times[b];
    const double* tp = tp_all + b * max_T;
    const Cpx* samp = samples_all + b * K * max_T;
    const Cpx* h0 = h0_all + b * n2;
    const Cpx* drv = drives_all + b * K * n2;
    const Cpx* collapse = collapse_all + b * C_count * n2;
    const Cpx* ldl = ldl_all + b * C_count * n2;
    const Cpx* init = init_all + b * d;
    const int h0_is_diag = h0_diag_all[b];
    const int* drv_diag = drv_diag_all + b * K;
    const int* col_kind = col_kind_all + b * C_count;
    const int* col_p = col_p_all + b * C_count;
    const int* col_q = col_q_all + b * C_count;
    const double* col_w = col_w_all + b * C_count;
    const Cpx* diag_coeff = diag_coeff_all + b * C_count * n2;
    Cpx* cur = scratch_all + b * 7 * n2;
    Cpx* ks[4] = {cur + n2, cur + 2 * n2, cur + 3 * n2, cur + 4 * n2};
    Cpx* tmp1 = cur + 5 * n2;
    Cpx* tmp2 = cur + 6 * n2;

    for (int idx = tid; idx < n2; idx += blockDim.x) {
      const int r = idx % d;
      const int c = idx / d;
      Cpx v = cmul(init[r], cconj(init[c]));
      sh_rho[idx] = v;
      cur[idx] = v;
      out_all[(b * max_T) * n2 + idx] = v;
    }
    __syncthreads();

    for (int interval = 1; interval < T; ++interval) {
      const double t_start = tp[interval - 1];
      const double dt = (tp[interval] - t_start) / kRkSteps;
      for (int step = 0; step < kRkSteps; ++step) {
        const double t = t_start + step * dt;
        lindblad_rhs(d, K, C_count, h0, drv, samp, tp, interval, max_T, collapse, ldl,
                     sh_rho, t, h0_is_diag, drv_diag, col_kind, col_p, col_q, col_w, diag_coeff,
                     sh_h, sh_hdiag, &sh_h_is_diag, sh_dr, tmp1, tmp2, As, Bs);
        for (int idx = tid; idx < n2; idx += blockDim.x) {
          ks[0][idx] = sh_dr[idx];
          sh_rho[idx] = cadd(cur[idx], cscale(ks[0][idx], 0.5 * dt));
        }
        __syncthreads();
        lindblad_rhs(d, K, C_count, h0, drv, samp, tp, interval, max_T, collapse, ldl,
                     sh_rho, t + 0.5 * dt, h0_is_diag, drv_diag, col_kind, col_p, col_q, col_w, diag_coeff,
                     sh_h, sh_hdiag, &sh_h_is_diag, sh_dr, tmp1, tmp2, As, Bs);
        for (int idx = tid; idx < n2; idx += blockDim.x) {
          ks[1][idx] = sh_dr[idx];
          sh_rho[idx] = cadd(cur[idx], cscale(ks[1][idx], 0.5 * dt));
        }
        __syncthreads();
        lindblad_rhs(d, K, C_count, h0, drv, samp, tp, interval, max_T, collapse, ldl,
                     sh_rho, t + 0.5 * dt, h0_is_diag, drv_diag, col_kind, col_p, col_q, col_w, diag_coeff,
                     sh_h, sh_hdiag, &sh_h_is_diag, sh_dr, tmp1, tmp2, As, Bs);
        for (int idx = tid; idx < n2; idx += blockDim.x) {
          ks[2][idx] = sh_dr[idx];
          sh_rho[idx] = cadd(cur[idx], cscale(ks[2][idx], dt));
        }
        __syncthreads();
        lindblad_rhs(d, K, C_count, h0, drv, samp, tp, interval, max_T, collapse, ldl,
                     sh_rho, t + dt, h0_is_diag, drv_diag, col_kind, col_p, col_q, col_w, diag_coeff,
                     sh_h, sh_hdiag, &sh_h_is_diag, sh_dr, tmp1, tmp2, As, Bs);
        for (int idx = tid; idx < n2; idx += blockDim.x) {
          ks[3][idx] = sh_dr[idx];
          sh_rho[idx] = cadd(cur[idx], cscale(cadd(cadd(cadd(ks[0][idx], cscale(ks[1][idx], 2.0)),
                                                        cscale(ks[2][idx], 2.0)), ks[3][idx]), dt / 6.0));
          cur[idx] = sh_rho[idx];
        }
        __syncthreads();
      }

      for (int idx = tid; idx < n2; idx += blockDim.x) {
        const int r = idx % d;
        const int c = idx / d;
        sh_rho[idx] = cscale(cadd(sh_rho[idx], cconj(sh_rho[c + r * d])), 0.5);
      }
      __syncthreads();
      double local_tr = 0.0;
      for (int r = tid; r < d; r += blockDim.x) local_tr += sh_rho[r + r * d].x;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) local_tr += __shfl_xor_sync(0xffffffffu, local_tr, off);
      if ((tid & 31) == 0) sh_reduce[tid >> 5] = local_tr;
      __syncthreads();
      if (tid == 0) {
        double sum = 0.0;
        for (int w = 0; w < (blockDim.x + 31) / 32; ++w) sum += sh_reduce[w];
        sh_trace = sum;
      }
      __syncthreads();
      const double tr = sh_trace;
      for (int idx = tid; idx < n2; idx += blockDim.x) {
        if (tr != 0.0) sh_rho[idx] = cscale(sh_rho[idx], 1.0 / tr);
        cur[idx] = sh_rho[idx];
        out_all[(b * max_T + interval) * n2 + idx] = sh_rho[idx];
      }
      __syncthreads();
    }
    __syncthreads();
  }
}

template <typename T>
bool copy_to_device(DeviceBuffer<T>& dst, const std::vector<T>& src, std::string& error) {
  dst.allocate(src.empty() ? 1 : src.size());
  if (src.empty()) return true;
  cudaError_t err = cudaMemcpy(dst.get(), src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice);
  if (err != cudaSuccess) {
    error = cuda_error("H2D copy failed", err);
    return false;
  }
  return true;
}

bool copy_to_device(DeviceBuffer<Cpx>& dst, const std::vector<Complex>& src, std::string& error) {
  dst.allocate(src.empty() ? 1 : src.size());
  if (src.empty()) return true;
  cudaError_t err = cudaMemcpy(dst.get(), src.data(), src.size() * sizeof(Complex), cudaMemcpyHostToDevice);
  if (err != cudaSuccess) {
    error = cuda_error("H2D copy failed", err);
    return false;
  }
  return true;
}

std::once_flag g_shared_mem_once;
int g_max_shared_optin = 48 * 1024;
int g_sm_count = 1;

int configure_block_shared_mem(const void* kernel, int device_limit) {
  cudaFuncAttributes attr{};
  if (cudaFuncGetAttributes(&attr, kernel) != cudaSuccess) {
    (void)cudaGetLastError();
    return 48 * 1024;
  }
  const int limit = device_limit - static_cast<int>(attr.sharedSizeBytes);
  if (limit <= 48 * 1024) {
    (void)cudaGetLastError();
    return 48 * 1024;
  }
  if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, limit) != cudaSuccess) {
    (void)cudaGetLastError();
    return 48 * 1024;
  }
  return limit;
}

void init_shared_mem_limit() {
  int dev = 0;
  cudaDeviceProp prop{};
  int device_limit = 48 * 1024;
  if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
    device_limit = static_cast<int>(prop.sharedMemPerBlockOptin);
    g_sm_count = std::max(1, prop.multiProcessorCount);
  }
  int ket_limit = configure_block_shared_mem(reinterpret_cast<const void*>(ket_block_kernel), device_limit);
  int lindblad_limit = configure_block_shared_mem(reinterpret_cast<const void*>(lindblad_block_kernel), device_limit);
  g_max_shared_optin = std::min(ket_limit, lindblad_limit);
  (void)cudaGetLastError();
}

} // namespace

DeviceInfo query_device_info() {
  DeviceInfo info;
  if (device_count() <= 0) return info;
  int dev = 0;
  cudaDeviceProp prop{};
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) dev = 0;
  if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
    info.available = true;
    info.name = prop.name;
    info.sm_count = prop.multiProcessorCount;
    info.total_memory_bytes = static_cast<std::size_t>(prop.totalGlobalMem);
    const std::size_t three_quarters = info.total_memory_bytes / 4 * 3;
    info.memory_budget_bytes = std::min<std::size_t>(three_quarters, 24ULL * 1000 * 1000 * 1000);
  }
  (void)cudaGetLastError();
  return info;
}

void clear_device_pool() {
  for (auto& [size, bucket] : g_pool.buckets) {
    for (void* ptr : bucket) cudaFree(ptr);
  }
  g_pool.buckets.clear();
  g_pool.cached_bytes = 0;
}

int device_count() {
  int count = 0;
  cudaError_t err = cudaGetDeviceCount(&count);
  if (err != cudaSuccess) return 0;
  return count;
}

bool select_device(int ordinal, std::string& error) {
  int count = device_count();
  if (count <= 0) {
    error = "no CUDA devices found";
    return false;
  }
  if (ordinal < 0 || ordinal >= count) {
    std::ostringstream os;
    os << "CUDA device ordinal " << ordinal << " out of range (found " << count << ")";
    error = os.str();
    return false;
  }
  cudaError_t err = cudaSetDevice(ordinal);
  if (err != cudaSuccess) {
    error = cuda_error("cudaSetDevice failed", err);
    return false;
  }
  std::call_once(g_shared_mem_once, init_shared_mem_limit);
  return true;
}

int max_density_dimension() { return kMaxDensityDim; }

int sm_count() {
  std::call_once(g_shared_mem_once, init_shared_mem_limit);
  return g_sm_count;
}

namespace {

} // namespace

// Case indices sorted by descending trajectory length; the multi-GPU driver
// in engine_cuda.cpp round-robins this order across devices (LPT scheduling).
std::vector<int> descending_work_order(const std::vector<int>& num_times) {
  std::vector<int> order(num_times.size());
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
    return num_times[a] > num_times[b];
  });
  return order;
}

bool launch_ket_batch(int d, const std::vector<KetCaseInput>& cases,
                      bool renormalize, bool store_all_times,
                      std::vector<Complex>& output, std::string& error) {
  const int B = static_cast<int>(cases.size());
  if (B == 0) return true;
  int max_T = 1;
  int K = static_cast<int>(cases[0].drives.size());
  std::vector<int> lengths(B);
  for (int b = 0; b < B; ++b) {
    const auto& c = cases[b];
    lengths[b] = c.num_times;
    max_T = std::max(max_T, c.num_times);
    if (static_cast<int>(c.drives.size()) != K || static_cast<int>(c.samples.size()) != K) {
      error = "inconsistent drive count in ket batch";
      return false;
    }
  }
  const std::vector<int> order = descending_work_order(lengths);

  const std::size_t mat_n = static_cast<std::size_t>(B) * d * d;
  std::vector<Complex> h0_host(mat_n);
  std::vector<Complex> drv_host(static_cast<std::size_t>(B) * K * d * d);
  std::vector<Complex> samp_host(static_cast<std::size_t>(B) * std::max(K, 1) * max_T, Complex(0.0, 0.0));
  std::vector<double> tp_host(static_cast<std::size_t>(B) * max_T, 0.0);
  std::vector<Complex> init_host(static_cast<std::size_t>(B) * d);
  std::vector<int> nt_host(B);

  for (int slot = 0; slot < B; ++slot) {
    const int b = order[slot];
    const auto& c = cases[b];
    const int T = c.num_times;
    nt_host[slot] = T;
    std::memcpy(h0_host.data() + static_cast<std::size_t>(slot) * d * d, c.h0,
                static_cast<std::size_t>(d) * d * sizeof(Complex));
    for (int k = 0; k < K; ++k) {
      std::memcpy(drv_host.data() + (static_cast<std::size_t>(slot) * K + k) * d * d, c.drives[k],
                  static_cast<std::size_t>(d) * d * sizeof(Complex));
      std::memcpy(samp_host.data() + (static_cast<std::size_t>(slot) * K + k) * max_T, c.samples[k],
                  static_cast<std::size_t>(T) * sizeof(Complex));
    }
    std::memcpy(tp_host.data() + static_cast<std::size_t>(slot) * max_T, c.time_points,
                static_cast<std::size_t>(T) * sizeof(double));
    std::memcpy(init_host.data() + static_cast<std::size_t>(slot) * d, c.initial_state,
                static_cast<std::size_t>(d) * sizeof(Complex));
  }

  try {
    DeviceBuffer<Cpx> d_h0, d_drv, d_samp, d_init, d_out;
    DeviceBuffer<double> d_tp;
    DeviceBuffer<int> d_nt, d_counter(1);
    cudaMemset(d_counter.get(), 0, sizeof(int));
    if (!copy_to_device(d_h0, h0_host, error) ||
        !copy_to_device(d_drv, drv_host, error) ||
        !copy_to_device(d_samp, samp_host, error) ||
        !copy_to_device(d_tp, tp_host, error) ||
        !copy_to_device(d_init, init_host, error) ||
        !copy_to_device(d_nt, nt_host, error)) {
      return false;
    }
    d_out.allocate(static_cast<std::size_t>(B) * max_T * d);

    const auto* h0 = reinterpret_cast<const Cpx*>(d_h0.get());
    const auto* drv = reinterpret_cast<const Cpx*>(d_drv.get());
    const auto* samp = reinterpret_cast<const Cpx*>(d_samp.get());
    const auto* tp = d_tp.get();
    const auto* init = reinterpret_cast<const Cpx*>(d_init.get());
    const auto* nt = d_nt.get();
    auto* counter = d_counter.get();
    auto* out = reinterpret_cast<Cpx*>(d_out.get());
    const int renorm = renormalize ? 1 : 0;
    const int store_all = store_all_times ? 1 : 0;

    bool launched = false;
    if (d <= kMaxWarpDim && K <= 2) {
      launched = dispatch_warp_d(d, K,
          [&]<int D>(int k_val, std::string& err) -> bool {
            return dispatch_warp_k<D>(k_val, B, max_T, h0, drv, samp, tp, init, nt,
                                      renorm, store_all, counter, out, err);
          }, error);
      if (!launched && !error.empty()) return false;
    }
    if (!launched) {
      const std::size_t sh_bytes = static_cast<std::size_t>(6 * d + 3 * K) * sizeof(Cpx);
      if (sh_bytes > static_cast<std::size_t>(g_max_shared_optin)) {
        error = "ket dimension exceeds GPU shared-memory budget";
        return false;
      }
      const int blocks = std::max(1, std::min(B, 2 * sm_count()));
      ket_block_kernel<<<blocks, 256, sh_bytes>>>(B, d, K, max_T, h0, drv, samp, tp, init, nt,
                                                  renorm, store_all, counter, out);
      cudaError_t err = cudaGetLastError();
      if (err != cudaSuccess) {
        error = cuda_error("ket_block_kernel launch failed", err);
        return false;
      }
    }

    cudaError_t sync_err = cudaDeviceSynchronize();
    if (sync_err != cudaSuccess) {
      error = cuda_error("ket batch execution failed", sync_err);
      return false;
    }
    std::vector<Complex> sorted_output(static_cast<std::size_t>(B) * max_T * d);
    cudaError_t copy_err = cudaMemcpy(sorted_output.data(), d_out.get(),
                                      sorted_output.size() * sizeof(Complex), cudaMemcpyDeviceToHost);
    if (copy_err != cudaSuccess) {
      error = cuda_error("D2H copy failed", copy_err);
      return false;
    }
    output.resize(sorted_output.size());
    const std::size_t case_stride = static_cast<std::size_t>(max_T) * d;
    for (int slot = 0; slot < B; ++slot) {
      std::memcpy(output.data() + static_cast<std::size_t>(order[slot]) * case_stride,
                  sorted_output.data() + static_cast<std::size_t>(slot) * case_stride,
                  case_stride * sizeof(Complex));
    }
    return true;
  } catch (const std::exception& ex) {
    error = ex.what();
    return false;
  }
}

bool launch_density_batch(int d, const std::vector<DensityCaseInput>& cases,
                          std::vector<Complex>& output, std::string& error,
                          int* structured_cases) {
  const int B = static_cast<int>(cases.size());
  if (structured_cases != nullptr) *structured_cases = 0;
  if (B == 0) return true;
  if (d > kMaxDensityDim) {
    error = "density dimension exceeds GPU Lindblad limit";
    return false;
  }
  int max_T = 1;
  int K = static_cast<int>(cases[0].drives.size());
  int C_count = static_cast<int>(cases[0].collapse.size());
  std::vector<int> lengths(B);
  for (int b = 0; b < B; ++b) {
    const auto& c = cases[b];
    lengths[b] = c.num_times;
    max_T = std::max(max_T, c.num_times);
    if (static_cast<int>(c.drives.size()) != K || static_cast<int>(c.samples.size()) != K ||
        static_cast<int>(c.collapse.size()) != C_count ||
        static_cast<int>(c.collapse_ldl.size()) != C_count ||
        static_cast<int>(c.structure.drive_diagonal.size()) != K ||
        static_cast<int>(c.structure.collapse_kind.size()) != C_count) {
      error = "inconsistent operator count in density batch";
      return false;
    }
  }
  const std::vector<int> order = descending_work_order(lengths);

  const std::size_t n2 = static_cast<std::size_t>(d) * d;
  std::vector<Complex> h0_host(B * n2);
  std::vector<Complex> drv_host(static_cast<std::size_t>(B) * K * n2);
  std::vector<Complex> samp_host(static_cast<std::size_t>(B) * std::max(K, 1) * max_T, Complex(0.0, 0.0));
  std::vector<double> tp_host(static_cast<std::size_t>(B) * max_T, 0.0);
  std::vector<Complex> init_host(static_cast<std::size_t>(B) * d);
  std::vector<Complex> col_host(static_cast<std::size_t>(B) * C_count * n2);
  std::vector<Complex> ldl_host(static_cast<std::size_t>(B) * C_count * n2);
  std::vector<int> nt_host(B);
  std::vector<int> h0_diag_host(B);
  std::vector<int> drv_diag_host(static_cast<std::size_t>(B) * K);
  std::vector<int> col_kind_host(static_cast<std::size_t>(B) * C_count);
  std::vector<int> col_p_host(static_cast<std::size_t>(B) * C_count);
  std::vector<int> col_q_host(static_cast<std::size_t>(B) * C_count);
  std::vector<double> col_w_host(static_cast<std::size_t>(B) * C_count);
  std::vector<Complex> diag_coeff_host(static_cast<std::size_t>(B) * C_count * n2);
  int structured_count = 0;

  for (int slot = 0; slot < B; ++slot) {
    const int b = order[slot];
    const auto& c = cases[b];
    const int T = c.num_times;
    nt_host[slot] = T;
    std::memcpy(h0_host.data() + slot * n2, c.h0, n2 * sizeof(Complex));
    for (int k = 0; k < K; ++k) {
      std::memcpy(drv_host.data() + (static_cast<std::size_t>(slot) * K + k) * n2, c.drives[k], n2 * sizeof(Complex));
      std::memcpy(samp_host.data() + (static_cast<std::size_t>(slot) * K + k) * max_T, c.samples[k],
                  static_cast<std::size_t>(T) * sizeof(Complex));
      drv_diag_host[slot * K + k] = c.structure.drive_diagonal[k];
    }
    bool all_sparse = (c.structure.h0_diagonal != 0);
    for (int k = 0; k < C_count; ++k) {
      std::memcpy(col_host.data() + (static_cast<std::size_t>(slot) * C_count + k) * n2, c.collapse[k], n2 * sizeof(Complex));
      std::memcpy(ldl_host.data() + (static_cast<std::size_t>(slot) * C_count + k) * n2, c.collapse_ldl[k], n2 * sizeof(Complex));
      const int kind = c.structure.collapse_kind[k];
      col_kind_host[slot * C_count + k] = kind;
      col_p_host[slot * C_count + k] = c.structure.collapse_p[k];
      col_q_host[slot * C_count + k] = c.structure.collapse_q[k];
      col_w_host[slot * C_count + k] = c.structure.collapse_w[k];
      if (kind != 0) {
        std::memcpy(diag_coeff_host.data() + (static_cast<std::size_t>(slot) * C_count + k) * n2,
                    c.structure.diag_coeff.data() + static_cast<std::size_t>(k) * n2, n2 * sizeof(Complex));
      } else {
        all_sparse = false;
      }
    }
    if (all_sparse) ++structured_count;
    std::memcpy(tp_host.data() + static_cast<std::size_t>(slot) * max_T, c.time_points, T * sizeof(double));
    std::memcpy(init_host.data() + static_cast<std::size_t>(slot) * d, c.initial_state, d * sizeof(Complex));
    h0_diag_host[slot] = c.structure.h0_diagonal;
  }
  if (structured_cases != nullptr) *structured_cases = structured_count;

  try {
    DeviceBuffer<Cpx> d_h0, d_drv, d_samp, d_init, d_col, d_ldl, d_diag_coeff, d_scratch, d_out;
    DeviceBuffer<double> d_tp, d_col_w;
    DeviceBuffer<int> d_nt, d_h0_diag, d_drv_diag, d_col_kind, d_col_p, d_col_q, d_counter(1);
    cudaMemset(d_counter.get(), 0, sizeof(int));
    if (!copy_to_device(d_h0, h0_host, error) ||
        !copy_to_device(d_drv, drv_host, error) ||
        !copy_to_device(d_samp, samp_host, error) ||
        !copy_to_device(d_tp, tp_host, error) ||
        !copy_to_device(d_init, init_host, error) ||
        !copy_to_device(d_col, col_host, error) ||
        !copy_to_device(d_ldl, ldl_host, error) ||
        !copy_to_device(d_diag_coeff, diag_coeff_host, error) ||
        !copy_to_device(d_col_w, col_w_host, error) ||
        !copy_to_device(d_nt, nt_host, error) ||
        !copy_to_device(d_h0_diag, h0_diag_host, error) ||
        !copy_to_device(d_drv_diag, drv_diag_host, error) ||
        !copy_to_device(d_col_kind, col_kind_host, error) ||
        !copy_to_device(d_col_p, col_p_host, error) ||
        !copy_to_device(d_col_q, col_q_host, error)) {
      return false;
    }
    d_scratch.allocate(static_cast<std::size_t>(B) * 7 * n2);
    d_out.allocate(static_cast<std::size_t>(B) * max_T * n2);

    const auto* h0 = reinterpret_cast<const Cpx*>(d_h0.get());
    const auto* drv = reinterpret_cast<const Cpx*>(d_drv.get());
    const auto* samp = reinterpret_cast<const Cpx*>(d_samp.get());
    const auto* tp = d_tp.get();
    const auto* init = reinterpret_cast<const Cpx*>(d_init.get());
    const auto* col = reinterpret_cast<const Cpx*>(d_col.get());
    const auto* ldl = reinterpret_cast<const Cpx*>(d_ldl.get());
    const auto* diag_coeff = reinterpret_cast<const Cpx*>(d_diag_coeff.get());
    const auto* nt = d_nt.get();
    const auto* h0_diag = d_h0_diag.get();
    const auto* drv_diag = d_drv_diag.get();
    const auto* col_kind = d_col_kind.get();
    const auto* col_p = d_col_p.get();
    const auto* col_q = d_col_q.get();
    const auto* col_w = d_col_w.get();
    auto* counter = d_counter.get();
    auto* out = reinterpret_cast<Cpx*>(d_out.get());

    bool launched = false;
    if (d <= 4 && K <= 2 && C_count <= 3) {
      launched = dispatch_lindblad_warp_d(d, [&]<int D>() -> bool {
        return dispatch_lindblad_warp_kc<D>(K, C_count, B, max_T, h0, drv, samp, tp,
                                            init, col, ldl, nt, h0_diag, drv_diag,
                                            col_kind, col_p, col_q, col_w, diag_coeff, counter, out);
      });
    }
    if (!launched) {
      const std::size_t sh_bytes = (3 * n2 + d) * sizeof(Cpx);
      if (sh_bytes > static_cast<std::size_t>(g_max_shared_optin)) {
        error = "density dimension exceeds GPU shared-memory budget";
        return false;
      }
      const int blocks = std::max(1, std::min(B, 2 * sm_count()));
      lindblad_block_kernel<<<blocks, 256, sh_bytes>>>(
          B, d, K, C_count, max_T, h0, drv, samp, tp, init, col, ldl, nt,
          h0_diag, drv_diag, col_kind, col_p, col_q, col_w, diag_coeff, counter,
          reinterpret_cast<Cpx*>(d_scratch.get()), out);
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
      error = cuda_error("lindblad kernel launch failed", err);
      return false;
    }
    cudaError_t sync_err = cudaDeviceSynchronize();
    if (sync_err != cudaSuccess) {
      error = cuda_error("density batch execution failed", sync_err);
      return false;
    }
    std::vector<Complex> sorted_output(static_cast<std::size_t>(B) * max_T * n2);
    cudaError_t copy_err = cudaMemcpy(sorted_output.data(), d_out.get(),
                                      sorted_output.size() * sizeof(Complex), cudaMemcpyDeviceToHost);
    if (copy_err != cudaSuccess) {
      error = cuda_error("D2H copy failed", copy_err);
      return false;
    }
    output.resize(sorted_output.size());
    const std::size_t case_stride = static_cast<std::size_t>(max_T) * n2;
    for (int slot = 0; slot < B; ++slot) {
      std::memcpy(output.data() + static_cast<std::size_t>(order[slot]) * case_stride,
                  sorted_output.data() + static_cast<std::size_t>(slot) * case_stride,
                  case_stride * sizeof(Complex));
    }
    return true;
  } catch (const std::exception& ex) {
    error = ex.what();
    return false;
  }
}

bool launch_diagonalize(int d, const Complex* matrix, double* eigenvalues,
                        Complex* eigenvectors, std::string& error) {
  cusolverDnHandle_t handle = nullptr;
  cusolverStatus_t cstatus = cusolverDnCreate(&handle);
  if (cstatus != CUSOLVER_STATUS_SUCCESS) {
    error = "cusolverDnCreate failed";
    return false;
  }
  try {
    DeviceBuffer<Cpx> d_A(static_cast<std::size_t>(d) * d);
    DeviceBuffer<double> d_W(d);
    DeviceBuffer<int> d_info(1);
    cudaMemset(d_info.get(), 0, sizeof(int));

    auto* A = d_A.get();
    cudaError_t err = cudaMemcpy(A, matrix, static_cast<std::size_t>(d) * d * sizeof(Complex),
                                 cudaMemcpyHostToDevice);
    if (err != cudaSuccess) throw std::runtime_error(cuda_error("eigensolver H2D failed", err));

    int lwork = 0;
    cstatus = cusolverDnZheevd_bufferSize(
        handle, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, d, A, d, d_W.get(), &lwork);
    if (cstatus != CUSOLVER_STATUS_SUCCESS) throw std::runtime_error("cusolverDnZheevd_bufferSize failed");

    DeviceBuffer<Cpx> d_work(static_cast<std::size_t>(lwork));
    cstatus = cusolverDnZheevd(handle, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, d, A, d,
                               d_W.get(), d_work.get(), lwork, d_info.get());
    if (cstatus != CUSOLVER_STATUS_SUCCESS) throw std::runtime_error("cusolverDnZheevd failed");

    int info = -1;
    err = cudaMemcpy(&info, d_info.get(), sizeof(int), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) throw std::runtime_error(cuda_error("eigensolver info copy failed", err));
    if (info != 0) {
      std::ostringstream os;
      os << "cusolverDnZheevd did not converge (info=" << info << ")";
      throw std::runtime_error(os.str());
    }
    err = cudaMemcpy(eigenvalues, d_W.get(), static_cast<std::size_t>(d) * sizeof(double),
                     cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) throw std::runtime_error(cuda_error("eigenvalue copy failed", err));
    err = cudaMemcpy(eigenvectors, A, static_cast<std::size_t>(d) * d * sizeof(Complex),
                     cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) throw std::runtime_error(cuda_error("eigenvector copy failed", err));
    cusolverDnDestroy(handle);
    return true;
  } catch (const std::exception& ex) {
    error = ex.what();
    cusolverDnDestroy(handle);
    return false;
  }
}

namespace {

constexpr int kJacobiMaxDim = 32;
constexpr int kJacobiStride = kJacobiMaxDim + 1;
constexpr int kJacobiMaxSweeps = 30;

// One block per complex Hermitian matrix; cyclic Jacobi rotations in shared
// memory with eigenvector accumulation V <- V * J.
__global__ void jacobi_eig_kernel(
    int B, int d, const Cpx* __restrict__ in_all,
    double* __restrict__ evals_all, Cpx* __restrict__ evecs_all,
    int* __restrict__ converged_all) {
  const int b = blockIdx.x;
  if (b >= B) return;
  extern __shared__ Cpx sh_mem[];
  Cpx* sh_A = sh_mem;
  Cpx* sh_V = sh_mem + kJacobiMaxDim * kJacobiStride;
  __shared__ double sh_eval[kJacobiMaxDim];
  __shared__ int sh_order[kJacobiMaxDim];
  __shared__ double sh_reduce[32];
  __shared__ double sh_tol;
  __shared__ double sh_apq_abs;
  __shared__ double sh_app;
  __shared__ double sh_aqq;
  __shared__ double sh_t;
  __shared__ Cpx sh_rot[2];
  __shared__ int sh_active;

  const int tid = threadIdx.x;
  const Cpx* in = in_all + b * d * d;
  const int n2 = d * d;

  double local_frob2 = 0.0;
  for (int idx = tid; idx < n2; idx += blockDim.x) {
    const int r = idx % d;
    const int c = idx / d;
    Cpx v = in[idx];
    sh_A[r + c * kJacobiStride] = v;
    sh_V[r + c * kJacobiStride] = (r == c) ? cpx(1.0, 0.0) : cpx(0.0, 0.0);
    local_frob2 += cnorm(v);
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) local_frob2 += __shfl_xor_sync(0xffffffffu, local_frob2, off);
  if ((tid & 31) == 0) sh_reduce[tid >> 5] = local_frob2;
  __syncthreads();
  if (tid == 0) {
    double sum = 0.0;
    for (int w = 0; w < (blockDim.x + 31) / 32; ++w) sum += sh_reduce[w];
    sh_tol = 1e-14 * sqrt(sum);
  }
  __syncthreads();
  const double tol = sh_tol;
  int converged = 1;

  for (int sweep = 0; sweep < kJacobiMaxSweeps; ++sweep) {
    double local_off2 = 0.0;
    for (int c = 0; c < d; ++c) {
      for (int r = tid; r < c; r += blockDim.x) {
        local_off2 += cnorm(sh_A[r + c * kJacobiStride]);
      }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_off2 += __shfl_xor_sync(0xffffffffu, local_off2, off);
    if ((tid & 31) == 0) sh_reduce[tid >> 5] = local_off2;
    __syncthreads();
    if (tid == 0) {
      double sum = 0.0;
      for (int w = 0; w < (blockDim.x + 31) / 32; ++w) sum += sh_reduce[w];
      sh_reduce[0] = sum;
    }
    __syncthreads();
    const double off2 = sh_reduce[0];
    if (off2 <= tol * tol || off2 == 0.0) break;
    if (sweep == kJacobiMaxSweeps - 1) converged = 0;

    for (int p = 0; p < d - 1; ++p) {
      for (int q = p + 1; q < d; ++q) {
        if (tid == 0) {
          const Cpx apq = sh_A[p + q * kJacobiStride];
          const double apq_abs = sqrt(cnorm(apq));
          const double app = sh_A[p + p * kJacobiStride].x;
          const double aqq = sh_A[q + q * kJacobiStride].x;
          sh_apq_abs = apq_abs;
          sh_app = app;
          sh_aqq = aqq;
          sh_t = 0.0;
          sh_active = 0;
          if (apq_abs > 0.0 && apq_abs > 1e-16 * (fabs(app) + fabs(aqq))) {
            const double tau = (app - aqq) / (2.0 * apq_abs);
            const double t = (tau >= 0.0 ? 1.0 : -1.0) / (fabs(tau) + sqrt(1.0 + tau * tau));
            const double c = 1.0 / sqrt(1.0 + t * t);
            const double s = t * c;
            const Cpx phase = cscale(apq, 1.0 / apq_abs);
            sh_rot[0] = cpx(c, 0.0);
            sh_rot[1] = cscale(phase, s);
            sh_t = t;
            sh_active = 1;
          }
        }
        __syncthreads();
        if (sh_active) {
          const double c = sh_rot[0].x;
          const Cpx s_phase = sh_rot[1];
          const Cpx conj_s_phase = cconj(s_phase);
          for (int k = tid; k < d; k += blockDim.x) {
            if (k != p && k != q) {
              const Cpx akp = sh_A[k + p * kJacobiStride];
              const Cpx akq = sh_A[k + q * kJacobiStride];
              const Cpx new_kp = cadd(cscale(akp, c), cmul(conj_s_phase, akq));
              const Cpx new_kq = cadd(cmul(cscale(s_phase, -1.0), akp), cscale(akq, c));
              sh_A[k + p * kJacobiStride] = new_kp;
              sh_A[p + k * kJacobiStride] = cconj(new_kp);
              sh_A[k + q * kJacobiStride] = new_kq;
              sh_A[q + k * kJacobiStride] = cconj(new_kq);
            }
            const Cpx vkp = sh_V[k + p * kJacobiStride];
            const Cpx vkq = sh_V[k + q * kJacobiStride];
            sh_V[k + p * kJacobiStride] = cadd(cscale(vkp, c), cmul(conj_s_phase, vkq));
            sh_V[k + q * kJacobiStride] = cadd(cmul(cscale(s_phase, -1.0), vkp), cscale(vkq, c));
          }
          if (tid == 0) {
            sh_A[p + p * kJacobiStride] = cpx(sh_app + sh_t * sh_apq_abs, 0.0);
            sh_A[q + q * kJacobiStride] = cpx(sh_aqq - sh_t * sh_apq_abs, 0.0);
            sh_A[p + q * kJacobiStride] = cpx(0.0, 0.0);
            sh_A[q + p * kJacobiStride] = cpx(0.0, 0.0);
          }
          __syncthreads();
        }
      }
    }
  }

  if (tid == 0) {
    for (int i = 0; i < d; ++i) {
      sh_eval[i] = sh_A[i + i * kJacobiStride].x;
      sh_order[i] = i;
    }
    for (int i = 1; i < d; ++i) {
      const int key = sh_order[i];
      const double val = sh_eval[key];
      int j = i - 1;
      while (j >= 0 && sh_eval[sh_order[j]] > val) {
        sh_order[j + 1] = sh_order[j];
        --j;
      }
      sh_order[j + 1] = key;
    }
  }
  __syncthreads();
  for (int i = tid; i < d; i += blockDim.x) {
    const int col = sh_order[i];
    evals_all[b * d + i] = sh_eval[col];
    for (int k = 0; k < d; ++k) {
      evecs_all[b * d * d + k + i * d] = sh_V[k + col * kJacobiStride];
    }
  }
  if (tid == 0) converged_all[b] = converged;
}

} // namespace

bool launch_jacobi_batch(int d, int B, const Complex* matrices,
                         double* eigenvalues, Complex* eigenvectors,
                         std::vector<int>& converged, std::string& error) {
  if (B <= 0) return true;
  if (d < 1 || d > kJacobiMaxDim) {
    error = "jacobi batch dimension exceeds 32";
    return false;
  }
  try {
    const std::size_t mat_elems = static_cast<std::size_t>(B) * d * d;
    DeviceBuffer<Cpx> d_in(mat_elems);
    DeviceBuffer<double> d_evals(static_cast<std::size_t>(B) * d);
    DeviceBuffer<Cpx> d_evecs(mat_elems);
    DeviceBuffer<int> d_conv(B);
    cudaError_t err = cudaMemcpy(d_in.get(), matrices, mat_elems * sizeof(Complex),
                                 cudaMemcpyHostToDevice);
    if (err != cudaSuccess) throw std::runtime_error(cuda_error("jacobi H2D failed", err));

    const int threads = (d <= 8) ? 32 : 128;
    const std::size_t sh_bytes = 2 * kJacobiMaxDim * kJacobiStride * sizeof(Cpx);
    jacobi_eig_kernel<<<B, threads, sh_bytes>>>(
        B, d, d_in.get(), d_evals.get(), d_evecs.get(), d_conv.get());
    err = cudaGetLastError();
    if (err != cudaSuccess) throw std::runtime_error(cuda_error("jacobi launch failed", err));
    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) throw std::runtime_error(cuda_error("jacobi execution failed", err));

    err = cudaMemcpy(eigenvalues, d_evals.get(), static_cast<std::size_t>(B) * d * sizeof(double),
                     cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) throw std::runtime_error(cuda_error("jacobi eigenvalue copy failed", err));
    err = cudaMemcpy(eigenvectors, d_evecs.get(), mat_elems * sizeof(Complex),
                     cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) throw std::runtime_error(cuda_error("jacobi eigenvector copy failed", err));
    converged.resize(B);
    err = cudaMemcpy(converged.data(), d_conv.get(), static_cast<std::size_t>(B) * sizeof(int),
                     cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) throw std::runtime_error(cuda_error("jacobi status copy failed", err));
    return true;
  } catch (const std::exception& ex) {
    error = ex.what();
    return false;
  }
}

} // namespace suqu::cuda
