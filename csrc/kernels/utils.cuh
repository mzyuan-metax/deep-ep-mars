#pragma once

#include "exception.cuh"

// ============================================================================
// Mars HTHPCC adaptation notes (vs upstream NVIDIA/CUDA version)
//
// 1. Warp width is 64 lanes on Mars GPUs (32 on the CUDA reference). Every
//    shuffle mask, lane modulus and copy stride in this file uses 64.
//
// 2. The htcc inline-asm frontend only accepts 32-bit integer register
//    constraints ("r"). The 64-bit pointer constraint ("l"), the float
//    constraint ("f"/"d") and the 16-bit constraint ("h") are rejected, and
//    `%laneid`-style special-register reads are not available. The upstream
//    PTX memory-ordering / cache-hint primitives are therefore re-expressed
//    with CUDA builtins that compile under htcc:
//
//      ld.volatile.global.*          -> __ldcv        (volatile, no caching)
//      ld.acquire.[sys|gpu|cta].*    -> __ldcv + __threadfence{,_system,_block}
//      st.relaxed.sys.global.s32     -> __stcg        (L2-cached, no L1 alloc)
//      st.release.sys.global.s32     -> __threadfence_system + __stcg
//      st.release.[gpu|cta]          -> __threadfence{,_block} + store
//      ld.global.nc.*  (read-only)   -> __ldcg        (L2-only reads; keeps the
//                                       upstream "no stale L1 line inside one
//                                       kernel" property the ring buffers rely on)
//      st.global.L1::no_allocate     -> __stcg        (L2-only stores)
//      atom.add.release.[sys]        -> __threadfence{,_system} + atomicAdd{,_system}
//      get_lane_id()                 -> threadIdx.x % 64
//
//    Ordering semantics are preserved with the classic fence+flag protocol:
//    a release store fences all prior payload writes before the flag becomes
//    visible, and an acquire load fences all later payload reads after the
//    flag is observed. This is the same pattern used by NCCL-style flag
//    synchronization and is sufficient for the queue head/tail protocol below.
//
// 3. `trap`, `fence.acq_rel.*` (operand-less PTX) compile as-is under htcc
//    and are kept unchanged.
// ============================================================================

#define UNROLLED_WARP_COPY(UNROLL_FACTOR, LANE_ID, N, DST, SRC, LD_FUNC, ST_FUNC) \
{ \
    constexpr int kLoopStride = 64 * (UNROLL_FACTOR); \
    typename std::remove_reference<decltype(LD_FUNC((SRC) + 0))>::type unrolled_values[(UNROLL_FACTOR)]; \
    auto __src = (SRC); \
    auto __dst = (DST); \
    for (int __i = (LANE_ID); __i < ((N) / kLoopStride) * kLoopStride; __i += kLoopStride) { \
        _Pragma("unroll") \
        for (int __j = 0; __j < (UNROLL_FACTOR); ++ __j) \
            unrolled_values[__j] = LD_FUNC(__src + __i + __j * 64); \
        _Pragma("unroll") \
        for (int __j = 0; __j < (UNROLL_FACTOR); ++ __j) \
            ST_FUNC(__dst + __i + __j * 64, unrolled_values[__j]); \
    } \
    for (int __i = ((N) / kLoopStride) * kLoopStride + (LANE_ID); __i < (N); __i += 64) \
        ST_FUNC(__dst + __i, LD_FUNC(__src + __i)); \
}

namespace deep_ep {

template <int kBytes>
struct VecInt {};
template<> struct VecInt<1> { using vec_t = int8_t; };
template<> struct VecInt<2> { using vec_t = int16_t; };
template<> struct VecInt<4> { using vec_t = int; };
template<> struct VecInt<8> { using vec_t = int64_t; };
template<> struct VecInt<16> { using vec_t = int4; };

// Mars adaptation: inline PTX (`trap` / `fence.acq_rel.*`) is rejected inside
// code reachable from `__global__` kernels on this toolchain, so the
// equivalents use builtins: `__trap()` and the `__threadfence*` family
// (which compile to the same system/gpu/cta-scope fences).
__device__ __forceinline__ void trap() {
    __trap();
}

__device__ __forceinline__ void memory_fence() {
    __threadfence_system();
}

__device__ __forceinline__ void memory_fence_gpu() {
    __threadfence();
}

__device__ __forceinline__ void memory_fence_cta() {
    __threadfence_block();
}

// ============================================================================
// Mars HTHPCC IPC read-semantics constraint (probe-verified, see AGENTS.md):
// memory written by a PEER GPU through an IPC mapping is NOT observable via
// non-atomic reads on the owner side — volatile dereferences and plain
// dereferences (htcc `__ldcv` is a plain dereference) can hit a stale cache
// line indefinitely. `atomicAdd(ptr, 0)` reads DO observe peer writes.
// Therefore every polling read of cross-GPU queue state below uses an atomic
// read (add-zero), which is never hoisted and probes the coherence point.
// ============================================================================

__device__  __forceinline__ void st_relaxed_sys_global(const int *ptr, int val) {
    // Relaxed system-scope store: L2-cached store without L1 allocation.
    // NOTE: `__stcg` takes a non-const pointer on this toolchain.
    __stcg(const_cast<int*>(ptr), val);
}

__device__  __forceinline__ void st_release_sys_global(const int *ptr, int val) {
    // Release: order all prior writes (payload) before the flag store.
    __threadfence_system();
    __stcg(const_cast<int*>(ptr), val);
}

__device__  __forceinline__ void st_release_cta(const int *ptr, int val) {
    __threadfence_block();
    const_cast<int&>(*ptr) = val;
}

__device__ __forceinline__ int ld_acquire_sys_global(const int *ptr) {
    // Acquire: atomic read (peer-write observable), then order later payload
    // reads after it.
    int ret = atomicAdd_system(const_cast<int*>(ptr), 0);
    __threadfence_system();
    return ret;
}

__device__ __forceinline__ uint64_t ld_acquire_sys_global(const uint64_t *ptr) {
    uint64_t ret = atomicAdd_system(reinterpret_cast<unsigned long long*>(const_cast<uint64_t*>(ptr)), 0);
    __threadfence_system();
    return ret;
}

__device__ __forceinline__ int ld_acquire_global(const int *ptr) {
    int ret = atomicAdd_system(const_cast<int*>(ptr), 0);
    __threadfence();
    return ret;
}

__device__ __forceinline__ int atomic_add_release_sys_global(const int* ptr, int value) {
    __threadfence_system();
    return atomicAdd_system(const_cast<int*>(ptr), value);
}

__device__ __forceinline__ int atomic_add_release_global(const int* ptr, int value) {
    __threadfence();
    return atomicAdd(const_cast<int*>(ptr), value);
}

__device__ __forceinline__ int ld_acquire_cta(const int *ptr) {
    int ret = atomicAdd_system(const_cast<int*>(ptr), 0);
    __threadfence_block();
    return ret;
}

__device__ __forceinline__ uint16_t ld_na_relaxed(const uint16_t *ptr) {
    // Atomic read (see IPC read-semantics constraint above).
    return static_cast<uint16_t>(atomicAdd_system(reinterpret_cast<unsigned int*>(const_cast<uint16_t*>(ptr)), 0));
}

__device__ __forceinline__ uint8_t ld_na_relaxed(const uint8_t *ptr) {
    // NOTE: 8-bit loads are avoided on this platform; read as 16-bit instead.
    return static_cast<uint8_t>(ld_na_relaxed(reinterpret_cast<const uint16_t*>(ptr)));
}

__device__ __forceinline__ uint32_t ld_na_relaxed(const uint32_t *ptr) {
    return atomicAdd_system(const_cast<unsigned int*>(ptr), 0);
}

__device__ __forceinline__ uint64_t ld_na_relaxed(const uint64_t *ptr) {
    return atomicAdd_system(reinterpret_cast<unsigned long long*>(const_cast<uint64_t*>(ptr)), 0);
}

__device__  __forceinline__ int ld_volatile_global(const int *ptr) {
    // Polling read of (possibly peer-written) state: atomic add-zero read.
    return atomicAdd_system(const_cast<int*>(ptr), 0);
}

__device__  __forceinline__ float ld_volatile_global(const float *ptr) {
    return atomicAdd_system(const_cast<float*>(ptr), 0.0f);
}

__device__  __forceinline__ int64_t ld_volatile_global(const int64_t *ptr) {
    return static_cast<int64_t>(atomicAdd_system(reinterpret_cast<unsigned long long*>(const_cast<int64_t*>(ptr)), 0));
}

__device__  __forceinline__ int64_t ld_volatile_global(const uint64_t *ptr) {
    return static_cast<int64_t>(atomicAdd_system(reinterpret_cast<unsigned long long*>(const_cast<uint64_t*>(ptr)), 0));
}

// Non-coherent ("read-only path") loads. Upstream used
// `ld.global.nc.L1::no_allocate.L2::256B` so that ring-buffer reads never hit
// a stale L1 line inside one kernel launch; `__ldcg` (ld.global.cg, L2-only)
// provides the same coherence property on this platform.
template <typename dtype_t>
__device__  __forceinline__ dtype_t ld_nc_global(const dtype_t *ptr) {
    auto ret = ld_nc_global(reinterpret_cast<const typename VecInt<sizeof(dtype_t)>::vec_t*>(ptr));
    return *reinterpret_cast<dtype_t*>(&ret);
}

template <>
__device__  __forceinline__ uint8_t ld_nc_global(const uint8_t *ptr) {
    return ld_na_relaxed(ptr);
}

template <>
__device__  __forceinline__ int ld_nc_global(const int *ptr) {
    return __ldcg(ptr);
}

template <>
__device__  __forceinline__ int64_t ld_nc_global(const int64_t *ptr) {
    return __ldcg(ptr);
}

template <>
__device__  __forceinline__ float ld_nc_global(const float *ptr) {
    return __ldcg(ptr);
}

template <>
__device__  __forceinline__ int2 ld_nc_global(const int2 *ptr) {
    // Direct 64-bit L2-only vector load.
    return __ldcg(ptr);
}

template <>
__device__  __forceinline__ int4 ld_nc_global(const int4 *ptr) {
    // Direct 128-bit L2-only vector load.
    return __ldcg(ptr);
}

__device__ __forceinline__ void st_na_relaxed(const uint8_t *ptr, uint8_t val) {
    // NOTE: keep the store 8-bit wide (do not widen to 16-bit: would clobber
    // the neighbour byte). Unused by the intranode path.
    *reinterpret_cast<volatile uint8_t*>(const_cast<uint8_t*>(ptr)) = val;
}

__device__ __forceinline__ void st_na_relaxed(const uint16_t *ptr, uint16_t val) {
    __stcg(const_cast<uint16_t*>(ptr), val);
}

__device__ __forceinline__ void st_na_relaxed(const uint32_t *ptr, uint32_t val) {
    __stcg(const_cast<uint32_t*>(ptr), val);
}

__device__ __forceinline__ void st_na_relaxed(const int *ptr, int val) {
    __stcg(const_cast<int*>(ptr), val);
}

__device__ __forceinline__ void st_na_relaxed(const int4 *ptr, int4 val) {
    // Direct 128-bit L2-only vector store.
    __stcg(const_cast<int4*>(ptr), val);
}

__device__ __forceinline__ void st_na_release(const int *ptr, int val) {
    __threadfence();
    __stcg(const_cast<int*>(ptr), val);
}

__device__ __forceinline__ void st_na_release(const uint32_t *ptr, uint32_t val) {
    __threadfence();
    __stcg(const_cast<uint32_t*>(ptr), val);
}

__device__ __forceinline__ void st_na_release(const uint64_t *ptr, uint64_t val) {
    __threadfence();
    __stcg(const_cast<uint64_t*>(ptr), val);
}

// Stores that do not allocate in L1 (upstream `st.global.L1::no_allocate`).
template <typename dtype_t>
__device__  __forceinline__ void st_na_global(const dtype_t *ptr, const dtype_t& value) {
    st_na_global(reinterpret_cast<const typename VecInt<sizeof(dtype_t)>::vec_t*>(ptr),
                 *reinterpret_cast<const typename VecInt<sizeof(dtype_t)>::vec_t*>(&value));
}

template <>
__device__  __forceinline__ void st_na_global(const int *ptr, const int& value) {
    __stcg(const_cast<int*>(ptr), value);
}

template <>
__device__  __forceinline__ void st_na_global(const int64_t *ptr, const int64_t& value) {
    __stcg(const_cast<int64_t*>(ptr), value);
}

template <>
__device__  __forceinline__ void st_na_global(const float *ptr, const float& value) {
    __stcg(const_cast<float*>(ptr), value);
}

template <>
__device__  __forceinline__ void st_na_global(const int4 *ptr, const int4& value) {
    // Direct 128-bit L2-only vector store.
    __stcg(const_cast<int4*>(ptr), value);
}

template <typename dtype_t>
__host__ __device__ dtype_t cell_div(dtype_t a, dtype_t b) {
    return (a + b - 1) / b;
}

template <typename dtype_t>
__host__ __device__ dtype_t align(dtype_t a, dtype_t b) {
    return cell_div<dtype_t>(a, b) * b;
}

__forceinline__ __device__ void get_channel_task_range(int num_tokens, int num_sms, int sm_id,
                                                       int& token_start_idx, int& token_end_idx) {
    int num_tokens_per_sm = cell_div(num_tokens, num_sms);
    token_start_idx = min(num_tokens_per_sm * sm_id, num_tokens);
    token_end_idx = min(token_start_idx + num_tokens_per_sm, num_tokens);
}

template <typename dtype_a_t, typename dtype_b_t>
__device__ __forceinline__ dtype_b_t pack2(const dtype_a_t& x, const dtype_a_t& y) {
    EP_STATIC_ASSERT(sizeof(dtype_a_t) * 2 == sizeof(dtype_b_t), "Invalid dtypes");
    dtype_b_t packed;
    auto unpacked_ptr = reinterpret_cast<dtype_a_t*>(&packed);
    unpacked_ptr[0] = x, unpacked_ptr[1] = y;
    return packed;
}

template <typename dtype_a_t, typename dtype_b_t>
__device__ __forceinline__ void unpack2(const dtype_b_t& packed, dtype_a_t& x, dtype_a_t& y) {
    EP_STATIC_ASSERT(sizeof(dtype_a_t) * 2 == sizeof(dtype_b_t), "Invalid dtypes");
    auto unpacked_ptr = reinterpret_cast<const dtype_a_t*>(&packed);
    x = unpacked_ptr[0], y = unpacked_ptr[1];
}

template <typename dtype_t>
__device__ __forceinline__ dtype_t broadcast(dtype_t& ptr, int src_lane_idx) {
    EP_STATIC_ASSERT(sizeof(dtype_t) % sizeof(int) == 0, "");
    auto send_int_values = reinterpret_cast<int*>(&ptr);
    int recv_int_values[sizeof(dtype_t) / sizeof(int)];
    #pragma unroll
    for (int i = 0; i < sizeof(dtype_t) / sizeof(int); ++ i)
        recv_int_values[i] = __shfl_sync(0xffffffffffffffffULL, send_int_values[i], src_lane_idx, 64);
    return *reinterpret_cast<dtype_t*>(recv_int_values);
}

// Full 64-lane warp reduction (6 steps: 32 -> 1).
__forceinline__ __device__ int warp_reduce_sum(int value) {
    value += __shfl_xor_sync(0xffffffffffffffffULL, value, 32, 64);
    value += __shfl_xor_sync(0xffffffffffffffffULL, value, 16, 64);
    value += __shfl_xor_sync(0xffffffffffffffffULL, value, 8, 64);
    value += __shfl_xor_sync(0xffffffffffffffffULL, value, 4, 64);
    value += __shfl_xor_sync(0xffffffffffffffffULL, value, 2, 64);
    value += __shfl_xor_sync(0xffffffffffffffffULL, value, 1, 64);
    return value;
}

// "Half-warp" max reduction: 32-lane segments of the 64-lane warp.
// NOTE: the width-32 sub-warp shuffle form is not regression-tested on this
// platform; this helper is unused by the intranode kernels.
__forceinline__ __device__ float half_warp_reduce_max(float value) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        value = max(value, __shfl_xor_sync(0xffffffffffffffffULL, value, off, 32));
    return value;
}

__forceinline__ __device__ int get_lane_id() {
    // Mars adaptation: `%laneid` special-register reads are unavailable;
    // lanes are contiguous within a 64-lane warp, so lane == tid % 64.
    return threadIdx.x % 64;
}

template <int kNumRanks>
__forceinline__ __device__ void move_fifo_slots(int &head) {
    head = (head + kNumRanks) % NUM_MAX_FIFO_SLOTS;
}

template <int kNumRanks>
__device__ __forceinline__ bool not_finished(int *task, int expected) {
    auto result = false;
    auto lane_id = threadIdx.x % 64;
    if (lane_id < kNumRanks)
        result = ld_volatile_global(task + lane_id) != expected;
    return __any_sync(0xffffffffffffffffULL, result);
}

template <int kNumRanks>
__forceinline__ __device__ void
timeout_check(int **task_fifo_ptrs, int head, int rank, int expected, int tag = 0) {
    auto start_time = clock64();
    while (not_finished<kNumRanks>(task_fifo_ptrs[rank] + head, expected)) {
        if (clock64() - start_time > NUM_TIMEOUT_CYCLES and threadIdx.x == 0) {
            printf("DeepEP timeout check failed: %d (rank = %d)\n", tag, rank);
            trap();
        }
    }
}

template <int kNumRanks>
__forceinline__ __device__ void
barrier_device(int **task_fifo_ptrs, int head, int rank, int tag = 0) {
    auto thread_id = static_cast<int>(threadIdx.x);
    EP_DEVICE_ASSERT(kNumRanks <= 64);

    if (thread_id < kNumRanks) {
        atomicAdd_system(task_fifo_ptrs[rank] + head + thread_id, FINISHED_SUM_TAG);
        memory_fence();
        atomicSub_system(task_fifo_ptrs[thread_id] + head + rank, FINISHED_SUM_TAG);
    }
    timeout_check<kNumRanks>(task_fifo_ptrs, head, rank, 0, tag);
}

} // namespace deep_ep