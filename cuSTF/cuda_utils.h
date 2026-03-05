// cuda_utils.h
#ifndef CUDA_UTILS_H
#define CUDA_UTILS_H

#include <string>
#include <stdexcept>
#include <chrono>
#include <vector> // Include vector here as CudaTimer might be used widely
#include <map>    // Include map here as CudaTimer might be used widely
#include <cuda_runtime.h>
#include <cstdio> // For snprintf

// Data type
using T = float;

// CUDA Error Checking Macro
#define CHECK_CUDA(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        char err_msg[512]; /* Increased buffer size */ \
        snprintf(err_msg, sizeof(err_msg), "CUDA Error in %s at line %d: %s (%d)", \
                 __FILE__, __LINE__, cudaGetErrorString(err), err); \
        /* Ensure null termination */ \
        err_msg[sizeof(err_msg) - 1] = '\0'; \
        throw std::runtime_error(err_msg); \
    } \
} while (0)

// Timer Class (Unchanged from before)
class CudaTimer {
    cudaEvent_t start_event, stop_event;
    std::chrono::high_resolution_clock::time_point cpu_start, cpu_stop;
    std::string name;
    bool gpu_mode;
    bool running = false;
public:
    CudaTimer(std::string timer_name, bool use_gpu) : name(timer_name), gpu_mode(use_gpu) {
        if (gpu_mode) { CHECK_CUDA(cudaEventCreate(&start_event)); CHECK_CUDA(cudaEventCreate(&stop_event)); }
    }
    ~CudaTimer() {
        if (gpu_mode) { cudaEventDestroy(start_event); cudaEventDestroy(stop_event); } // Ignore errors on destroy
    }
    CudaTimer(const CudaTimer&) = delete;
    CudaTimer& operator=(const CudaTimer&) = delete;
    void start() {
        if (gpu_mode) { CHECK_CUDA(cudaEventRecord(start_event)); }
        else { cpu_start = std::chrono::high_resolution_clock::now(); }
        running = true;
    }
    float stop() {
        if (!running) { return 0.0f; }
        float milliseconds = 0;
        if (gpu_mode) {
            CHECK_CUDA(cudaEventRecord(stop_event));
            CHECK_CUDA(cudaEventSynchronize(stop_event));
            CHECK_CUDA(cudaEventElapsedTime(&milliseconds, start_event, stop_event));
        } else {
            cpu_stop = std::chrono::high_resolution_clock::now();
            milliseconds = std::chrono::duration_cast<std::chrono::microseconds>(cpu_stop - cpu_start).count() / 1000.0f;
        }
        running = false;
        return milliseconds;
    }
};

#endif // CUDA_UTILS_H