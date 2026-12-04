// cuda_buffer.cuh - small RAII helpers for CUDA device memory and timing events.
#pragma once

#include <cstddef>
#include <utility>

#include <cuda_runtime.h>

#include "util/cuda_check.cuh"

namespace cubegpu {

// Owns `count` elements of device memory. Move-only; freed on destruction.
template <class T>
class DeviceBuffer {
public:
    DeviceBuffer() = default;
    explicit DeviceBuffer(size_t count) : count_(count) {
        if (count_ > 0) CUBEGPU_CUDA_CHECK(cudaMalloc(&ptr_, count_ * sizeof(T)));
    }
    ~DeviceBuffer() { if (ptr_) cudaFree(ptr_); }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& o) noexcept : ptr_(o.ptr_), count_(o.count_) {
        o.ptr_ = nullptr;
        o.count_ = 0;
    }
    DeviceBuffer& operator=(DeviceBuffer&& o) noexcept {
        if (this != &o) {
            if (ptr_) cudaFree(ptr_);
            ptr_ = std::exchange(o.ptr_, nullptr);
            count_ = std::exchange(o.count_, 0);
        }
        return *this;
    }

    T* data() const { return ptr_; }
    size_t size() const { return count_; }

    void zero() { CUBEGPU_CUDA_CHECK(cudaMemset(ptr_, 0, count_ * sizeof(T))); }
    void upload(const T* host, size_t count) {
        CUBEGPU_CUDA_CHECK(cudaMemcpy(ptr_, host, count * sizeof(T), cudaMemcpyHostToDevice));
    }
    void download(T* host, size_t count) const {
        CUBEGPU_CUDA_CHECK(cudaMemcpy(host, ptr_, count * sizeof(T), cudaMemcpyDeviceToHost));
    }

private:
    T* ptr_ = nullptr;
    size_t count_ = 0;
};

// A CUDA event on the default stream. elapsed_ms(a, b) is valid after b.synchronize().
class CudaEvent {
public:
    CudaEvent() { CUBEGPU_CUDA_CHECK(cudaEventCreate(&event_)); }
    ~CudaEvent() { cudaEventDestroy(event_); }
    CudaEvent(const CudaEvent&) = delete;
    CudaEvent& operator=(const CudaEvent&) = delete;

    void record() { CUBEGPU_CUDA_CHECK(cudaEventRecord(event_)); }
    void synchronize() { CUBEGPU_CUDA_CHECK(cudaEventSynchronize(event_)); }
    static double elapsed_ms(const CudaEvent& start, const CudaEvent& stop) {
        float ms = 0.0f;
        CUBEGPU_CUDA_CHECK(cudaEventElapsedTime(&ms, start.event_, stop.event_));
        return static_cast<double>(ms);
    }

private:
    cudaEvent_t event_;
};

}  // namespace cubegpu
