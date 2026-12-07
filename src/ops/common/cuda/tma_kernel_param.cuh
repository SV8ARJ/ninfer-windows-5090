#pragma once

#include <cstddef>
#include <cstring>
#include <type_traits>

namespace ninfer::ops {

#if defined(_WIN32)
// NVCC copies kernel parameters by size from the host stub. MSVC cannot pass
// over-aligned structs by value, but the device parameter still needs its
// native alignment for TMA. Keep the payload at offset zero in both passes.
template <class T>
struct TmaKernelParam {
    static_assert(std::is_trivially_copyable_v<T>);

#ifdef __CUDA_ARCH__
    T value;
    TmaKernelParam(const T& source) : value(source) {}
#else
    std::byte bytes[sizeof(T)];
    TmaKernelParam(const T& source) { std::memcpy(bytes, &source, sizeof(T)); }
#endif
};

template <class T>
__device__ __forceinline__ const T& tma_kernel_value(const TmaKernelParam<T>& parameter) {
    static_assert(sizeof(TmaKernelParam<T>) == sizeof(T));
#ifdef __CUDA_ARCH__
    return parameter.value;
#else
    return *reinterpret_cast<const T*>(parameter.bytes);
#endif
}
#else
template <class T>
using TmaKernelParam = T;

template <class T>
__device__ __forceinline__ const T& tma_kernel_value(const T& parameter) {
    return parameter;
}
#endif

} // namespace ninfer::ops
