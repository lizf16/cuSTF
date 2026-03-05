// estarfm_cuda_optimized.cu
#include <iostream>
#include <vector>
#include <string>
#include <cmath>
#include <chrono>
#include <numeric>
#include <stdexcept>
#include <limits> // Required for numeric_limits
#include <utility> // For std::pair

// CUDA includes
#include <cuda_runtime.h>
#include <device_launch_parameters.h>

// cnpy include (make sure cnpy.hpp and cnpy.cpp are accessible)
#include "cnpy.h" // Assuming cnpy.hpp is in the include path

// --- Configuration Constants (Match Python Script) ---
// #define WINDOW_SIZE 51 // Set via variable now for flexibility
// #define MID_IDX (WINDOW_SIZE / 2) // Derived
constexpr int NUMBER_CLASS = 4;
constexpr float DN_MIN = 0.0f;
constexpr float DN_MAX = 1.0f;
constexpr float IM_NODATA = -99.0f;
constexpr int MIN_PIXEL_THRESHOLD = 5; // min_pixel in Python
constexpr float REGRESS_BETA_MAX = 5.0f;
constexpr float COARSE_CHANGE_THRESHOLD_FACTOR = 0.02f;
// Use float for T
using T = float;

// --- CUDA Error Checking Macro ---
#define CHECK_CUDA(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA Error in %s at line %d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(EXIT_FAILURE); \
    } \
} while (0)

// --- Timer Class ---
class CudaTimer {
    cudaEvent_t start_event, stop_event;
    std::string name;
    bool running = false;

public:
    CudaTimer(std::string timer_name = "CUDA Timer") : name(timer_name) {
        CHECK_CUDA(cudaEventCreate(&start_event));
        CHECK_CUDA(cudaEventCreate(&stop_event));
    }

    ~CudaTimer() {
        CHECK_CUDA(cudaEventDestroy(start_event));
        CHECK_CUDA(cudaEventDestroy(stop_event));
    }

    void start() {
        CHECK_CUDA(cudaEventRecord(start_event));
        running = true;
    }

    float stop() {
        if (!running) {
             std::cerr << "Warning: Timer " << name << " stopped without being started." << std::endl;
             return 0.0f;
        }
        CHECK_CUDA(cudaEventRecord(stop_event));
        CHECK_CUDA(cudaEventSynchronize(stop_event));
        float milliseconds = 0;
        CHECK_CUDA(cudaEventElapsedTime(&milliseconds, start_event, stop_event));
        running = false;
        return milliseconds;
    }

    void stop_and_print(const std::string& prefix = "\t") {
         float ms = stop();
         std::cout << prefix << name << " use time: " << ms / 1000.0f << " seconds." << std::endl;
    }
};

// --- PTX Device Function: Check Similarity ---
// This function checks if a neighbor pixel is similar to the center pixel
// across all channels using inline PTX assembly.
// Returns 1 if similar, 0 otherwise.
__device__ inline int check_similarity_ptx(
    const T* __restrict__ matrix,           // Base pointer to flattened matrix
    const T* __restrict__ sim_thresh,       // Pointer to similarity thresholds [2*C]
    const T* __restrict__ f1_pixel_center,  // Pointer to center pixel F_t1 values [C]
    const T* __restrict__ f2_pixel_center,  // Pointer to center pixel F_t2 values [C]
    size_t neighbor_pixel_offset,            // Flattened index of the neighbor pixel (64-bit)
    int C,                                   // Number of channels (32-bit)
    unsigned int channel_plane_size,         // H_pad * W_pad (pass as 32-bit uint)
    unsigned int time_plane_size             // C * H_pad * W_pad (pass as 32-bit uint)
) {
    int is_similar_flag = 1; // Assume similar initially

    // PTX Assembly Block for Ampere (sm_80+)
    // Inputs:
    // %0: matrix base pointer (l)
    // %1: sim_thresh base pointer (l)
    // %2: f1_pixel_center base pointer (l)
    // %3: f2_pixel_center base pointer (l)
    // %4: neighbor_pixel_offset (l)
    // %5: C (r)
    // %6: channel_plane_size (r) <-- Changed constraint
    // %7: time_plane_size (r)    <-- Changed constraint
    // Output:
    // %8: is_similar_flag (r)

    asm volatile (
        "{\n\t"
        // Registers
        ".reg .pred %%p_sim_ok_t0, %%p_sim_ok_t2, %%p_sim_ok_chan, %%p_loop, %%p_is_overall_similar;\n\t"
        ".reg .u32 %%r_c, %%r_c_limit, %%r_temp;\n\t" // Declare %r_temp as u32
        ".reg .b64 %%rl_neighbor_chan_offset, %%rl_neighbor_f1_addr, %%rl_neighbor_f2_addr;\n\t"
        ".reg .b64 %%rl_f1_center_addr, %%rl_f2_center_addr, %%rl_thresh_t0_addr, %%rl_thresh_t2_addr;\n\t"
        ".reg .b64 %%rl_offset;\n\t" // Declare %rl_offset as b64
        ".reg .f32 %%f_f1_neighbor, %%f_f2_neighbor, %%f_f1_center, %%f_f2_center;\n\t"
        ".reg .f32 %%f_thresh_t0, %%f_thresh_t2, %%f_diff, %%f_abs_diff;\n\t"

        // Initialize loop counter and overall similarity predicate
        "mov.u32 %%r_c, 0;\n\t" // This mov should be fine
        "mov.u32 %%r_c_limit, %5;\n\t" // %5 = C (r -> u32)
        "mov.pred %%p_is_overall_similar, 1;\n\t" // Initialize assuming similar

        // Loop start
        "loop_start:\n\t"
        "setp.lt.u32 %%p_loop, %%r_c, %%r_c_limit;\n\t"
        "@!%%p_loop bra loop_end;\n\t"
        "@!%%p_is_overall_similar bra loop_end;\n\t"

        // Calculate neighbor channel offset: neighbor_pixel_offset + c * channel_plane_size
        // %6 (channel_plane_size) is now 'r' (.u32), matching mul.wide source requirement
        "mul.wide.u32 %%rl_neighbor_chan_offset, %%r_c, %6;\n\t" // OK: r_c(.u32) * %6(.u32) -> rl_neighbor_chan_offset(.u64)
        "add.u64 %%rl_neighbor_chan_offset, %%rl_neighbor_chan_offset, %4;\n\t" // OK: .u64 + %4(.u64)

        // Calculate addresses for neighbor's F_t1 and F_t2
        // %7 (time_plane_size) is now 'r' (.u32), matching mul.wide source requirement
        "mul.wide.u32 %%rl_neighbor_f1_addr, 3, %7;\n\t" // OK: 3 * %7(.u32) -> .u64 intermediate
        "add.u64 %%rl_neighbor_f1_addr, %%rl_neighbor_f1_addr, %0;\n\t" // OK: .u64 + %0(.u64)
        "add.u64 %%rl_neighbor_f1_addr, %%rl_neighbor_f1_addr, %%rl_neighbor_chan_offset;\n\t" // OK: .u64 + .u64

        "mul.wide.u32 %%rl_neighbor_f2_addr, 4, %7;\n\t" // OK: 4 * %7(.u32) -> .u64 intermediate
        "add.u64 %%rl_neighbor_f2_addr, %%rl_neighbor_f2_addr, %0;\n\t" // OK: .u64 + %0(.u64)
        "add.u64 %%rl_neighbor_f2_addr, %%rl_neighbor_f2_addr, %%rl_neighbor_chan_offset;\n\t" // OK: .u64 + .u64

        // Calculate addresses for center F_t1, F_t2 and thresholds
        "mad.wide.u32 %%rl_f1_center_addr, %%r_c, 4, %2;\n\t" // OK: r_c(.u32)*4 + %2(.u64 base) -> .u64 addr
        "mad.wide.u32 %%rl_f2_center_addr, %%r_c, 4, %3;\n\t" // OK: r_c(.u32)*4 + %3(.u64 base) -> .u64 addr
        "mad.wide.u32 %%rl_thresh_t0_addr, %%r_c, 4, %1;\n\t" // OK: r_c(.u32)*4 + %1(.u64 base) -> .u64 addr

        // Thresh t2 addr = sim_thresh + C * 4 + c * 4
        "mul.lo.u32 %%r_temp, %5, 4;\n\t" // OK: C(.u32) * 4 -> r_temp(.u32)
        "cvt.u64.u32 %%rl_offset, %%r_temp;\n\t" // *** Convert u32 offset to u64 ***
        "add.u64 %%rl_thresh_t2_addr, %1, %%rl_offset;\n\t" // *** Add u64 base + u64 offset ***
        "mad.wide.u32 %%rl_thresh_t2_addr, %%r_c, 4, %%rl_thresh_t2_addr;\n\t" // OK: r_c(.u32)*4 + base(.u64) -> .u64 addr


        // Load data from global memory
        "ld.global.f32 %%f_f1_neighbor, [%%rl_neighbor_f1_addr];\n\t"
        "ld.global.f32 %%f_f2_neighbor, [%%rl_neighbor_f2_addr];\n\t"
        "ld.global.f32 %%f_f1_center, [%%rl_f1_center_addr];\n\t"
        "ld.global.f32 %%f_f2_center, [%%rl_f2_center_addr];\n\t"
        "ld.global.f32 %%f_thresh_t0, [%%rl_thresh_t0_addr];\n\t"
        "ld.global.f32 %%f_thresh_t2, [%%rl_thresh_t2_addr];\n\t"

        // Check similarity for T0
        "sub.f32 %%f_diff, %%f_f1_neighbor, %%f_f1_center;\n\t"
        "abs.f32 %%f_abs_diff, %%f_diff;\n\t"
        "setp.le.f32 %%p_sim_ok_t0, %%f_abs_diff, %%f_thresh_t0;\n\t"

        // Check similarity for T2
        "sub.f32 %%f_diff, %%f_f2_neighbor, %%f_f2_center;\n\t"
        "abs.f32 %%f_abs_diff, %%f_diff;\n\t"
        "setp.le.f32 %%p_sim_ok_t2, %%f_abs_diff, %%f_thresh_t2;\n\t"

        // Combine channel checks: sim_ok_chan = sim_ok_t0 && sim_ok_t2
        "and.pred %%p_sim_ok_chan, %%p_sim_ok_t0, %%p_sim_ok_t2;\n\t"

        // Update overall similarity: p_is_overall_similar = p_is_overall_similar && p_sim_ok_chan
        "and.pred %%p_is_overall_similar, %%p_is_overall_similar, %%p_sim_ok_chan;\n\t"

        // Increment loop counter
        "add.u32 %%r_c, %%r_c, 1;\n\t"
        "bra loop_start;\n\t"

        // Loop end
        "loop_end:\n\t"
        // Move the final predicate result to the output integer flag
        // selp.u32 d, a, b, c; d,a,b must be .u32. Output %8 is r (.b32). Immediates 1, 0 are fine.
        "selp.u32 %8, 1, 0, %%p_is_overall_similar;\n\t" // Should be OK now.
        "}"
        : "=r"(is_similar_flag) // Output: %8 maps to is_similar_flag (int -> r)
        : "l"(matrix),           // %0: l (u64 ptr)
          "l"(sim_thresh),       // %1: l (u64 ptr)
          "l"(f1_pixel_center),  // %2: l (u64 ptr)
          "l"(f2_pixel_center),  // %3: l (u64 ptr)
          "l"(neighbor_pixel_offset), // %4: l (u64 size_t)
          "r"(C),                // %5: r (u32 int)
          "r"(channel_plane_size),// %6: r (u32 uint) <-- Changed constraint
          "r"(time_plane_size)    // %7: r (u32 uint) <-- Changed constraint
        : "memory" // Clobbers memory
          // Minimal clobber list for safety. Add specific registers if needed.
          // "f0","f1","f2", "f3", "f4", "f5", "f6", "p0", "p1", "p2", "p3", "r0", "r1", "r2", "rl0", "rl1", "rl2"
    );

    return is_similar_flag;
}

// --- Device Function: Regression and F-Test ---
// Matches regress_cu2_device logic
__device__ inline T regress_device(
    const T* __restrict__ matrix, // Pointer to the full padded matrix data
    int C, int H_pad, int W_pad,  // Matrix dimensions
    int row, int col,             // Top-left corner of the window in padded matrix
    int window_size, int mid_idx,
    const bool* __restrict__ mask_pad_valid, // Full validity mask
    const T* __restrict__ sim_thresh,      // Similarity thresholds (2, C)
    const T* __restrict__ f1_pixel_center, // Fine pixel @ t1 (center) [C elements]
    const T* __restrict__ f2_pixel_center, // Fine pixel @ t2 (center) [C elements]
    int num_similar_pixels,       // Number of similar pixels found
    int chan,                     // Current channel index
    const T* __restrict__ f_table,// Precomputed F-table on GPU
    int max_f_table_idx           // Max valid index for f_table (e.g., MAX_NUMx2)
    )
{
    if (num_similar_pixels <= 1) { // Need at least 2 points for regression (df_resid = n2-2)
        return T(1.0f);
    }

    int n2 = 2 * num_similar_pixels; // Total number of points (pairs) for regression

    // Calculate sums using only *similar* pixels within the window
    T sum_X = T(0.0f);
    T sum_Y = T(0.0f);
    T sum_XY = T(0.0f);
    T sum_X2 = T(0.0f);
    T sum_Y2 = T(0.0f);

    size_t channel_plane_size = (size_t)H_pad * W_pad;
    size_t time_plane_size = (size_t)C * channel_plane_size;

    // Pre-calculate base pointers for the current channel within relevant time slices
    const T* matrix_base_c1 = matrix + 1 * time_plane_size + chan * channel_plane_size; // C_t1
    const T* matrix_base_c2 = matrix + 2 * time_plane_size + chan * channel_plane_size; // C_t2
    const T* matrix_base_f1 = matrix + 3 * time_plane_size + chan * channel_plane_size; // F_t1
    const T* matrix_base_f2 = matrix + 4 * time_plane_size + chan * channel_plane_size; // F_t2

    for (int i = 0; i < window_size; ++i) {
        int current_row_padded = row + i;
        for (int j = 0; j < window_size; ++j) {
            int current_col_padded = col + j;
            size_t mask_idx = (size_t)current_row_padded * W_pad + current_col_padded;

            // 1. Check validity
            if (!mask_pad_valid[mask_idx]) {
                continue;
            }

            // 2. Recompute similarity for *this* neighbor (avoids storing large local mask)
            bool is_similar = true;
            for (int c_sim = 0; c_sim < C; ++c_sim) {
                 size_t neighbor_pixel_offset = (size_t)current_row_padded * W_pad + current_col_padded;
                 size_t neighbor_chan_plane_offset = (size_t)c_sim * channel_plane_size + neighbor_pixel_offset;

                 T f1_neighbor = matrix[3 * time_plane_size + neighbor_chan_plane_offset];
                 T f2_neighbor = matrix[4 * time_plane_size + neighbor_chan_plane_offset];

                 // Compare with pre-loaded central pixel values for this channel
                 bool sim_ok_t0 = fabsf(f1_neighbor - f1_pixel_center[c_sim]) <= sim_thresh[0 * C + c_sim];
                 bool sim_ok_t2 = fabsf(f2_neighbor - f2_pixel_center[c_sim]) <= sim_thresh[1 * C + c_sim];

                 if (!(sim_ok_t0 && sim_ok_t2)) {
                     is_similar = false;
                     break; // Early exit for this neighbor if one channel fails
                 }
            }

            // 3. If similar, accumulate sums for regression
            if (is_similar) {
                 size_t neighbor_pixel_idx = (size_t)current_row_padded * W_pad + current_col_padded;
                 T x1 = matrix_base_c1[neighbor_pixel_idx]; // C_t1[chan]
                 T x2 = matrix_base_c2[neighbor_pixel_idx]; // C_t2[chan]
                 T y1 = matrix_base_f1[neighbor_pixel_idx]; // F_t1[chan]
                 T y2 = matrix_base_f2[neighbor_pixel_idx]; // F_t2[chan]

                 sum_X += (x1 + x2);
                 sum_Y += (y1 + y2);
                 sum_XY += (x1 * y1 + x2 * y2);
                 sum_X2 += (x1 * x1 + x2 * x2);
                 sum_Y2 += (y1 * y1 + y2 * y2);
            }
        } // end loop j
    } // end loop i

    // Check if sums are valid (e.g., avoid division by zero if all similar pixels had same X value)
    if (fabsf(sum_X2 * n2 - sum_X * sum_X) < 1e-9f) { // Check if variance of X is near zero
         return T(1.0f);
    }


    // Calculate means
    T X_mean = sum_X / n2;
    T Y_mean = sum_Y / n2;

    // Calculate regression coefficient (Beta_1)
    T numerator = sum_XY - n2 * X_mean * Y_mean;
    T denominator = sum_X2 - n2 * X_mean * X_mean;

    // Added check for denominator close to zero
    if (fabsf(denominator) < 1e-9f) {
        return T(1.0f); // Cannot compute slope, return default
    }
    T Beta_1 = numerator / denominator;

    // Check Beta_1 range condition
    if (!(Beta_1 > T(0.0f) && Beta_1 <= REGRESS_BETA_MAX)) {
        return T(1.0f);
    }

    // Calculate Beta_0
    T Beta_0 = Y_mean - Beta_1 * X_mean;

    // Calculate SSE and SSR using sums (more numerically stable forms if possible)
    // SSE = sum( (Y - Y_hat)^2 ) = sum( (Y - (Beta_0 + Beta_1*X))^2 )
    // SSE = sum(Y^2) - 2*Beta_0*sum(Y) - 2*Beta_1*sum(XY) + n2*Beta_0^2 + 2*Beta_0*Beta_1*sum(X) + Beta_1^2*sum(X^2)
    T SSE = sum_Y2 - T(2.0f) * Beta_0 * sum_Y - T(2.0f) * Beta_1 * sum_XY
            + n2 * Beta_0 * Beta_0 + T(2.0f) * Beta_0 * Beta_1 * sum_X + Beta_1 * Beta_1 * sum_X2;

    SSE = fmaxf(T(0.0f), SSE); // Ensure non-negative

    // Check for zero SSE (perfect fit or no variation)
    if (SSE < 1e-9f) {
        return T(1.0f); // Return default if perfect fit or no residual error
    }

    // F-test calculation
    int df_model = 1;
    int df_resid = n2 - 2;
    if (df_resid <= 0) { // Not enough points for F-test
        return T(1.0f);
    }

    // SSR = sum( (Y_hat - Y_mean)^2 ) = sum( (Beta_0 + Beta_1*X - Y_mean)^2 )
    // SSR = Beta_1^2 * (sum(X^2) - n2*X_mean^2) = Beta_1 * (sum(XY) - n2*X_mean*Y_mean)
    T SSR = Beta_1 * numerator; // Use previously calculated numerator
    SSR = fmaxf(T(0.0f), SSR); // Ensure non-negative

    T F_value = (SSR * df_resid) / (SSE * df_model); // Assuming df_model=1

    // Check F-table bounds
    if (n2 >= max_f_table_idx) {
       // Handle case where n2 exceeds table size - maybe use last value or return default?
       // Returning default Beta_1=1 might be safer.
       return T(1.0f);
    }

    // Perform F-test
    if (F_value >= f_table[n2]) {
        return Beta_1;
    } else {
        return T(1.0f); // Return default if F-test fails
    }
}


// --- Main ESTARFM Kernel ---
__global__ void estarfm_kernel(
    const T* __restrict__ matrix,           // Input: 5D tensor (5, C, H_pad, W_pad), flattened
    const bool* __restrict__ mask_pad_valid,   // Input: 2D bool mask (H_pad, W_pad), flattened (true=valid)
    const T* __restrict__ sim_thresh,       // Input: 2D tensor (2, C), flattened [sim_t0_c0, sim_t0_c1, ..., sim_t2_c0, ...]
    const T* __restrict__ spat_dist,        // Input: 2D tensor (window_size, window_size), flattened
    const T* __restrict__ dF_Table,         // Input: F-table for regression, 1D array
    T* __restrict__ d_preds,              // Output: 3D tensor (C, H, W), flattened
    int H, int W, int C,                   // Output dimensions & channels
    int H_pad, int W_pad,                  // Padded input dimensions
    int window_size, int mid_idx,
    T num_channels_x2,                  // Precomputed 2.0f * C
    int min_pixel_threshold,
    int max_f_table_idx                 // Max index for F-table (e.g., window_size*window_size*2)
)
{
    // --- Thread Indexing ---
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    // --- Boundary Check ---
    if (row >= H || col >= W) {
        return;
    }

    // --- Central Pixel Validity Check ---
    int center_row_padded = row + mid_idx;
    int center_col_padded = col + mid_idx;
    size_t center_mask_idx = (size_t)center_row_padded * W_pad + center_col_padded;
    // Note: mask_pad_valid stores TRUE for VALID pixels.
    if (!mask_pad_valid[center_mask_idx]) {
        // Optional: Initialize output to NaN or 0 if center is invalid
        // for (int c_ = 0; c_ < C; ++c_) {
        //     size_t out_idx = (size_t)c_ * H * W + (size_t)row * W + col;
        //     d_preds[out_idx] = NAN; // Or 0.0f
        // }
        return;
    }

    // --- Local Variables (Registers) ---
    // Assuming C <= 16, adjust if necessary
    T d1[16];
    T d2[16];
    T T1[16];
    T T2[16];
    T f_planA[16];
    T f_planB[16];
    T coarse_change[16];
    T f1_pixel_center[16];
    T f2_pixel_center[16];

    // Initialize accumulators
    for (int c_ = 0; c_ < C; ++c_) {
        d1[c_] = T(0.0f);
        d2[c_] = T(0.0f);
        // T1, T2 initialized later
        f_planA[c_] = T(0.0f);
        f_planB[c_] = T(0.0f);
        coarse_change[c_] = T(0.0f);
    }

    int num_similar_pixels = 0;
    int n_valid_neighbors = 0;
    T sum_weight = T(0.0f); // Accumulated in Pass 2 if needed

    // Precompute sizes for indexing
    size_t channel_plane_size = (size_t)H_pad * W_pad;
    size_t time_plane_size = (size_t)C * channel_plane_size;
    size_t center_pixel_offset = (size_t)center_row_padded * W_pad + center_col_padded;

    // Precompute sizes for indexing
    // Ensure these are calculated and stored as unsigned int for passing to PTX
    unsigned int channel_plane_size_u32 = (unsigned int)((size_t)H_pad * W_pad);
    unsigned int time_plane_size_u32    = (unsigned int)((size_t)C * H_pad * W_pad);

    // Load central pixel fine data (F_t1, F_t2) into C++ array (used by PTX function and later steps)
    for (int c_ = 0; c_ < C; ++c_) {
        size_t center_chan_offset = (size_t)c_ * channel_plane_size + center_pixel_offset;
        f1_pixel_center[c_] = matrix[3 * time_plane_size + center_chan_offset]; // Fine @ t1
        f2_pixel_center[c_] = matrix[4 * time_plane_size + center_chan_offset]; // Fine @ t2
    }


    // --- Pass 1: Calculate d1, d2 (over valid), count similar pixels ---
    for (int i = 0; i < window_size; ++i) {
        int current_row_padded = row + i; // Window top-left is (row, col) in padded space
        for (int j = 0; j < window_size; ++j) {
            int current_col_padded = col + j;
            size_t neighbor_mask_idx = (size_t)current_row_padded * W_pad + current_col_padded;

            // 1. Check validity (mask_pad_valid is TRUE for valid pixels)
            if (!mask_pad_valid[neighbor_mask_idx]) {
                continue;
            }
            n_valid_neighbors++;
            size_t neighbor_pixel_offset = (size_t)current_row_padded * W_pad + current_col_padded;

            // 2. Accumulate d1, d2 (C++ part - needed for ALL valid neighbors)
            for (int c_ = 0; c_ < C; ++c_) {
                size_t neighbor_chan_plane_offset = (size_t)c_ * channel_plane_size + neighbor_pixel_offset;
                // Load coarse data for d1, d2 accumulation
                T c0_neighbor = matrix[0 * time_plane_size + neighbor_chan_plane_offset]; // C_t_pred (index 0)
                T c1_neighbor = matrix[1 * time_plane_size + neighbor_chan_plane_offset]; // C_t1 (index 1)
                T c2_neighbor = matrix[2 * time_plane_size + neighbor_chan_plane_offset]; // C_t2 (index 2)
                // Accumulate differences matching original Python logic
                d1[c_] += c0_neighbor - c1_neighbor;
                d2[c_] += c0_neighbor - c2_neighbor;
            }

            // Check similarity using PTX function - PASS UNSIGNED INTS
            int is_similar = check_similarity_ptx(
                matrix, sim_thresh,
                f1_pixel_center, f2_pixel_center,
                neighbor_pixel_offset, C,
                channel_plane_size_u32, // Pass uint
                time_plane_size_u32     // Pass uint
            );

            // 4. Increment similar pixel count if PTX check returned 1
            if (is_similar) num_similar_pixels++;
        } // End loop j
    } // End loop i (Pass 1)


    // --- Calculate Temporal Weights T1, T2 ---
    // Based on total d1, d2 accumulated over *all valid* neighbors
    for (int c_ = 0; c_ < C; ++c_) {
        T d1_abs = fabsf(d1[c_]);
        T d2_abs = fabsf(d2[c_]);
        T d_abs_sum = d1_abs + d2_abs;
        if (d_abs_sum > 1e-9f) { // Avoid division by zero
            T1[c_] = d2_abs / d_abs_sum; // Weight for time t1 (uses d2)
            T2[c_] = d1_abs / d_abs_sum; // Weight for time t2 (uses d1)
        } else {
            T1[c_] = T(0.5f);
            T2[c_] = T(0.5f);
        }
    }


    // --- Main Prediction Logic ---
    if (num_similar_pixels >= min_pixel_threshold) {
        // --- Pass 2: Calculate weights, f_planA, f_planB, coarse_change for *similar* pixels ---
        sum_weight = T(0.0f); // Reset/Initialize sum_weight for this pass
        // Reset coarse_change (accumulated only over similar pixels here)
        for (int c_ = 0; c_ < C; ++c_) coarse_change[c_] = T(0.0f);

        for (int i = 0; i < window_size; ++i) {
            int current_row_padded = row + i;
            for (int j = 0; j < window_size; ++j) {
                int current_col_padded = col + j;
                size_t neighbor_mask_idx = (size_t)current_row_padded * W_pad + current_col_padded;

                // 1. Check validity again (can skip if sure, but safe to keep)
                if (!mask_pad_valid[neighbor_mask_idx]) continue;
                size_t neighbor_pixel_offset = (size_t)current_row_padded * W_pad + current_col_padded;

                // Re-check similarity using PTX function - PASS UNSIGNED INTS
                int is_similar = check_similarity_ptx(
                     matrix, sim_thresh,
                     f1_pixel_center, f2_pixel_center,
                     neighbor_pixel_offset, C,
                     channel_plane_size_u32, // Pass uint
                     time_plane_size_u32     // Pass uint
                 );

                // 3. If similar, calculate weight and accumulate plans (C++ part)
                if (is_similar) {
                    // --- Calculate Weight (tmp_w) based on correlation (C++ part) ---
                    T x_sum_corr = T(0.0f);
                    T y_sum_corr = T(0.0f);
                    T xy_sum_corr = T(0.0f);
                    T x_sq_sum = T(0.0f);
                    T y_sq_sum = T(0.0f);

                    for (int c_ = 0; c_ < C; ++c_) {
                        size_t neighbor_chan_plane_offset = (size_t)c_ * channel_plane_size + neighbor_pixel_offset;
                        T c1_ij = matrix[1 * time_plane_size + neighbor_chan_plane_offset]; // C_t1
                        T c2_ij = matrix[2 * time_plane_size + neighbor_chan_plane_offset]; // C_t2
                        T f1_ij = matrix[3 * time_plane_size + neighbor_chan_plane_offset]; // F_t1
                        T f2_ij = matrix[4 * time_plane_size + neighbor_chan_plane_offset]; // F_t2

                        x_sum_corr += c1_ij + c2_ij;
                        y_sum_corr += f1_ij + f2_ij;
                        xy_sum_corr += c1_ij * f1_ij + c2_ij * f2_ij;
                        x_sq_sum += c1_ij * c1_ij + c2_ij * c2_ij;
                        y_sq_sum += f1_ij * f1_ij + f2_ij * f2_ij;

                        // Accumulate coarse change (only for similar pixels) - matches Python: C_t1 - C_t2
                        coarse_change[c_] += (c1_ij - c2_ij);
                    }

                    T x_mean = x_sum_corr / num_channels_x2;
                    T y_mean = y_sum_corr / num_channels_x2;
                    T cov_xy = xy_sum_corr - num_channels_x2 * x_mean * y_mean;
                    T var_x = fmaxf(0.0f, x_sq_sum - num_channels_x2 * x_mean * x_mean);
                    T var_y = fmaxf(0.0f, y_sq_sum - num_channels_x2 * y_mean * y_mean);

                    T correlation_term = T(1.0f);
                    T denom_sqrt_arg = var_x * var_y;
                    if (denom_sqrt_arg > 1e-12f) {
                        T denom_sqrt = sqrtf(denom_sqrt_arg);
                        if (denom_sqrt > 1e-12f) {
                            T R = cov_xy / denom_sqrt;
                            R = fmaxf(-1.0f, fminf(1.0f, R));
                            correlation_term = T(1.0f) - R;
                        }
                    }
                    correlation_term = fmaxf(0.0f, correlation_term);

                    size_t spat_dist_idx = (size_t)i * window_size + j;
                    T neighbor_spat_dist = spat_dist[spat_dist_idx];
                    T weight_denominator = correlation_term * neighbor_spat_dist;

                    T tmp_w = T(0.0f);
                    if (weight_denominator > 1e-12f) {
                        tmp_w = T(1.0f) / weight_denominator;
                    }

                    // --- Accumulate sum_weight, f_planA, f_planB ---
                    sum_weight += tmp_w;

                    for (int c_ = 0; c_ < C; ++c_) {
                         size_t neighbor_chan_plane_offset = (size_t)c_ * channel_plane_size + neighbor_pixel_offset;
                         T c0_ij = matrix[0 * time_plane_size + neighbor_chan_plane_offset]; // C_tpred
                         T c1_ij = matrix[1 * time_plane_size + neighbor_chan_plane_offset]; // C_t1
                         T c2_ij = matrix[2 * time_plane_size + neighbor_chan_plane_offset]; // C_t2
                         T f1_ij = matrix[3 * time_plane_size + neighbor_chan_plane_offset]; // F_t1
                         T f2_ij = matrix[4 * time_plane_size + neighbor_chan_plane_offset]; // F_t2

                         // Plan A: Weighted change prediction based on Coarse data diffs
                         T delta_f_term = (T1[c_] * (c0_ij - c1_ij) + T2[c_] * (c0_ij - c2_ij));
                         f_planA[c_] += delta_f_term * tmp_w;

                         // Plan B: Weighted average of Fine data neighbors
                         T f_fine_avg = (T1[c_] * f1_ij + T2[c_] * f2_ij);
                         f_planB[c_] += f_fine_avg * tmp_w;
                    }
                } // End if(is_similar)
            } // End loop j
        } // End loop i (Pass 2)


        // --- Final Prediction Calculation (Sufficient Similar Pixels) ---
        T inv_sum_weight = T(0.0f);
        if (sum_weight > 1e-9f) {
            inv_sum_weight = T(1.0f) / sum_weight;
        }

        for (int c_ = 0; c_ < C; ++c_) {
            // Part 3: Compute V (Regression Coefficient)
            T V_cand;
            if (fabsf(coarse_change[c_]) < (COARSE_CHANGE_THRESHOLD_FACTOR * num_similar_pixels)) {
                V_cand = T(1.0f);
            } else {
                // Call the C++ regression function. It recomputes similarity internally.
                // Pass central pixel data arrays required by regress_device.
                V_cand = regress_device(
                    matrix, C, H_pad, W_pad,
                    row, col, // Top-left corner of window (used internally by regress)
                    window_size, mid_idx,
                    mask_pad_valid, sim_thresh,
                    f1_pixel_center, f2_pixel_center, // Pass pointers to C++ arrays
                    num_similar_pixels, c_, dF_Table, max_f_table_idx
                );
            }

            // Part 4: Combine plans and central pixel info
            T predicted_value = (f_planA[c_] * V_cand * inv_sum_weight) +
                                (f1_pixel_center[c_] * T1[c_] + f2_pixel_center[c_] * T2[c_]);

            // Revise abnormal predictions (clamp or fallback to Plan B)
            T final_pred;
            if (predicted_value < DN_MIN || predicted_value > DN_MAX) {
                final_pred = f_planB[c_] * inv_sum_weight;
                final_pred = fmaxf(DN_MIN, fminf(DN_MAX, final_pred)); // Clamp Plan B result
            } else {
                final_pred = predicted_value;
            }

            // Write final prediction to output
            size_t out_idx = (size_t)c_ * H * W + (size_t)row * W + col;
            d_preds[out_idx] = final_pred;

        } // End channel loop for final prediction

    } else {
        // --- Fallback Prediction (Insufficient Similar Pixels) ---
        T inv_n_valid_neighbors = T(0.0f);
        if (n_valid_neighbors > 0) {
            inv_n_valid_neighbors = T(1.0f) / static_cast<T>(n_valid_neighbors);
        }

        for (int c_ = 0; c_ < C; ++c_) {
            // Calculate prediction based on central fine pixel + average coarse change over *valid* neighbors
            // using the logic from the original Python code
            T term1 = f1_pixel_center[c_] + d1[c_] * inv_n_valid_neighbors;
            T term2 = f2_pixel_center[c_] + d2[c_] * inv_n_valid_neighbors;
            T predicted_value = T1[c_] * term1 + T2[c_] * term2;

            // Revise abnormal predictions (clamp or fallback to weighted central pixel)
            T final_pred;
            if (predicted_value < DN_MIN || predicted_value > DN_MAX) {
                 final_pred = T1[c_] * f1_pixel_center[c_] + T2[c_] * f2_pixel_center[c_];
                 final_pred = fmaxf(DN_MIN, fminf(DN_MAX, final_pred)); // Clamp fallback
            } else {
                 final_pred = predicted_value;
            }

            // Write final prediction to output
            size_t out_idx = (size_t)c_ * H * W + (size_t)row * W + col;
            d_preds[out_idx] = final_pred;
        } // End channel loop for fallback
    } // End if/else (sufficient similar pixels)
}

// --- Host Function: Calculate Similarity Threshold ---
std::vector<T> similarity_threshold_cpu(const cnpy::NpyArray& arr, int C) {
    // Assumes arr contains data for one time slice (e.g., matrix[3])
    // Shape should be (C, H, W) or flattened equivalent
    size_t total_elements = arr.num_vals;
    if (total_elements == 0 || arr.shape.size() < 2) {
         throw std::runtime_error("Invalid shape for similarity threshold input");
    }
    size_t H = arr.shape[arr.shape.size() - 2];
    size_t W = arr.shape[arr.shape.size() - 1];
    size_t elements_per_channel = H * W;

    if (total_elements != C * elements_per_channel) {
         throw std::runtime_error("Data size mismatch in similarity_threshold_cpu");
    }

    const T* data = arr.data<T>();
    std::vector<T> thresholds(C);

    for (int c = 0; c < C; ++c) {
        double sum = 0.0;
        double sum_sq = 0.0;
        long long count = 0;
        const T* channel_data = data + c * elements_per_channel;

        for (size_t i = 0; i < elements_per_channel; ++i) {
            T val = channel_data[i];
            // Use DN_MIN as a proxy for invalid/background pixels? Python used < 0 -> NaN
            if (val >= DN_MIN && val != IM_NODATA) { // Check against nodata too
                sum += val;
                sum_sq += (double)val * val;
                count++;
            }
        }

        if (count > 1) {
            double mean = sum / count;
            double variance = (sum_sq / count) - (mean * mean);
            variance = std::max(0.0, variance); // Ensure non-negative
            double std_dev = std::sqrt(variance);
            thresholds[c] = static_cast<T>(std_dev * 2.0 / NUMBER_CLASS);
        } else {
            thresholds[c] = T(0.0f); // Or some default small value?
             std::cerr << "Warning: Channel " << c << " has insufficient valid data for std dev calculation." << std::endl;
        }
    }
    // std::cout << "CPU Computed Similarity Thresholds: ";
    // for(T t : thresholds) std::cout << t << " ";
    // std::cout << std::endl;
    return thresholds;
}

// --- Host Function: Calculate Spatial Distance ---
std::vector<T> spatial_distance_cpu(int window_size, int mid_idx) {
    std::vector<T> sd(window_size * window_size);
    T max_dist = static_cast<T>(mid_idx); // Max distance from center within window half
     if (max_dist <= 0.0f) max_dist = 1.0f; // Avoid division by zero if mid_idx is 0

    for (int i = 0; i < window_size; ++i) {
        for (int j = 0; j < window_size; ++j) {
            T dx = static_cast<T>(i - mid_idx);
            T dy = static_cast<T>(j - mid_idx);
            T dist = std::sqrt(dx * dx + dy * dy);
            // Relative spatial distance: sd / mid_idx + 1
            sd[i * window_size + j] = dist / max_dist + T(1.0f);
        }
    }
    return sd;
}

// --- Host Function: Load Data and Prepare ---
// MODIFIED: Returns a pair of vectors: {matrix data vector, MASK DATA VECTOR (unsigned char)}
std::pair<std::vector<T>, std::vector<unsigned char>> // Changed mask vector type
read_data_cpu(const std::string& t1_path, const std::string& t2_path, const std::string& t3_path,
              const std::string& LR, const std::string& HR,
              int& C, int& H, int& W, int& H_pad, int& W_pad, int window_size, int mid_idx)
{
    std::cout << "\tReading data..." << std::endl;
    // Load arrays using cnpy
    cnpy::NpyArray t1_lr_arr = cnpy::npy_load(t1_path + "/" + LR + ".npy");
    cnpy::NpyArray t1_hr_arr = cnpy::npy_load(t1_path + "/" + HR + ".npy");
    cnpy::NpyArray t2_lr_arr = cnpy::npy_load(t2_path + "/" + LR + ".npy");
    cnpy::NpyArray t2_hr_arr = cnpy::npy_load(t2_path + "/" + HR + ".npy");
    cnpy::NpyArray t3_lr_arr = cnpy::npy_load(t3_path + "/" + LR + ".npy");

    // Load masks - assuming they are stored as bool or byte-compatible type
    cnpy::NpyArray mask1_arr = cnpy::npy_load(t1_path + "/mask.npy");
    cnpy::NpyArray mask2_arr = cnpy::npy_load(t2_path + "/mask.npy");
    cnpy::NpyArray mask3_arr = cnpy::npy_load(t3_path + "/mask.npy");

    // --- Get Dimensions and Validate ---
    // ... (Dimension checking remains the same) ...
    C = t1_lr_arr.shape[0];
    H = t1_lr_arr.shape[1];
    W = t1_lr_arr.shape[2];
     if(t1_hr_arr.shape[0] != C || t1_hr_arr.shape[1] != H || t1_hr_arr.shape[2] != W ||
       t2_lr_arr.shape[0] != C || t2_lr_arr.shape[1] != H || t2_lr_arr.shape[2] != W ||
       t2_hr_arr.shape[0] != C || t2_hr_arr.shape[1] != H || t2_hr_arr.shape[2] != W ||
       t3_lr_arr.shape[0] != C || t3_lr_arr.shape[1] != H || t3_lr_arr.shape[2] != W ||
       mask1_arr.shape[0] != H || mask1_arr.shape[1] != W ||
       mask2_arr.shape[0] != H || mask2_arr.shape[1] != W ||
       mask3_arr.shape[0] != H || mask3_arr.shape[1] != W) {
        throw std::runtime_error("Input array shape mismatch.");
    }
    std::cout << "\tInput Dimensions: C=" << C << ", H=" << H << ", W=" << W << std::endl;


    // --- Create Combined Mask ---
    size_t num_pixels = (size_t)H * W;
    // Use std::vector<unsigned char> for combined mask logic as well
    std::vector<unsigned char> mask_combined(num_pixels);
    // Safely get data pointers (handle potential type mismatch if masks aren't bool)
    // Assuming masks are loaded as bool or byte-compatible (like uint8)
    const bool* m1 = mask1_arr.data<bool>(); // Or appropriate type if not bool
    const bool* m2 = mask2_arr.data<bool>();
    const bool* m3 = mask3_arr.data<bool>();
    for (size_t i = 0; i < num_pixels; ++i) {
        // combined mask is 1 (TRUE/INVALID) where ANY input mask is 0 (FALSE/INVALID)
        mask_combined[i] = !(m1[i] && m2[i] && m3[i]) ? 1 : 0;
    }

    // --- Assemble Input Matrix Vector ---
    // ... (Matrix assembly remains the same) ...
    H_pad = H + 2 * mid_idx;
    W_pad = W + 2 * mid_idx;
    size_t padded_pixels_per_channel = (size_t)H_pad * W_pad;
    size_t total_padded_elements = 5 * C * padded_pixels_per_channel;
    std::vector<T> matrix_padded_vec(total_padded_elements, IM_NODATA);
    const T* data_ptrs[] = {
        t3_lr_arr.data<T>(), t1_lr_arr.data<T>(), t2_lr_arr.data<T>(),
        t1_hr_arr.data<T>(), t2_hr_arr.data<T>()
    };
    for (int t = 0; t < 5; ++t) {
        for (int c = 0; c < C; ++c) {
            const T* src_channel_data = data_ptrs[t] + (size_t)c * H * W;
            T* dst_channel_base = matrix_padded_vec.data() + (size_t)t * C * padded_pixels_per_channel + (size_t)c * padded_pixels_per_channel;
            for (int r = 0; r < H; ++r) {
                for (int w = 0; w < W; ++w) {
                    size_t src_idx = (size_t)r * W + w;
                    size_t dst_idx = (size_t)(r + mid_idx) * W_pad + (w + mid_idx);
                    if (mask_combined[src_idx] == 0) { // If pixel is VALID (0) in combined mask
                        dst_channel_base[dst_idx] = src_channel_data[src_idx];
                    }
                }
            }
        }
    }


    // --- Create Padded Validity Mask Vector (unsigned char) ---
    // mask_pad_valid is 1 (TRUE) for VALID pixels, 0 (FALSE) for invalid/padding
    std::vector<unsigned char> mask_pad_valid_vec(padded_pixels_per_channel, 0); // Initialize to invalid (0)
    for (int r = 0; r < H; ++r) {
        for (int w = 0; w < W; ++w) {
             size_t src_idx = (size_t)r * W + w;
             if (mask_combined[src_idx] == 0) { // If pixel is VALID (0) in combined mask
                 size_t dst_idx = (size_t)(r + mid_idx) * W_pad + (w + mid_idx);
                 mask_pad_valid_vec[dst_idx] = 1; // Mark as VALID (1)
             }
        }
    }

    // --- Return the prepared vectors ---
    std::cout << "\tData reading and preparation complete." << std::endl;
    return {std::move(matrix_padded_vec), std::move(mask_pad_valid_vec)};
}

// --- Main Function ---
int main(int argc, char* argv[]) {
    std::cout << "Starting ESTARFM CUDA C++ Implementation..." << std::endl;

    // --- Configuration ---
    std::string t1_path = "test_data/npy/20041126";
    std::string t2_path = "test_data/npy/20041228";
    std::string t3_path = "test_data/npy/20041212";
    std::string f_table_path = "F_table_estarfm_51.npy";
    std::string prediction_output_path = "preds_cu.npy";
    std::string LR = "M";
    std::string HR = "L";
    int window_size = 51;

    int C, H, W, H_pad, W_pad;
    int mid_idx = window_size / 2;
    float num_channels_x2;

    // --- Timers ---
    // ... (Timers remain the same) ...
    auto host_start_time = std::chrono::high_resolution_clock::now();
    CudaTimer data_prep_timer("Data Prep");
    CudaTimer threshold_timer("Threshold & Distance Calc");
    CudaTimer mem_copy_h2d_timer("Memcpy Host->Device");
    CudaTimer kernel_timer("ESTARFM Kernel");
    CudaTimer mem_copy_d2h_timer("Memcpy Device->Host");
    CudaTimer save_timer("Save Results");

    // --- Read Data (CPU) ---
    data_prep_timer.start();
    std::vector<T> matrix_padded_host_vec;
    std::vector<unsigned char> mask_pad_valid_host_vec; // Changed type here
    try {
        // Call modified read_data_cpu
        auto data_pair = read_data_cpu(t1_path, t2_path, t3_path, LR, HR, C, H, W, H_pad, W_pad, window_size, mid_idx);
        matrix_padded_host_vec = std::move(data_pair.first);
        mask_pad_valid_host_vec = std::move(data_pair.second); // Receive unsigned char vector
    } catch (const std::exception& e) {
        std::cerr << "Error reading data: " << e.what() << std::endl;
        return 1;
    }
    num_channels_x2 = static_cast<T>(2.0f * C);
    data_prep_timer.stop_and_print();

    // --- Calculate Thresholds and Distances (CPU) ---
    threshold_timer.start();
    // ... (Threshold and distance calculation remains the same) ...
     // Reread raw HR data for threshold calculation
    cnpy::NpyArray t1_hr_raw = cnpy::npy_load(t1_path + "/" + HR + ".npy");
    cnpy::NpyArray t2_hr_raw = cnpy::npy_load(t2_path + "/" + HR + ".npy");
    std::vector<T> sim1 = similarity_threshold_cpu(t1_hr_raw, C);
    std::vector<T> sim2 = similarity_threshold_cpu(t2_hr_raw, C);
    std::vector<T> sim_thresh_vec(2 * C);
    for(int c=0; c<C; ++c) sim_thresh_vec[0*C + c] = sim1[c];
    for(int c=0; c<C; ++c) sim_thresh_vec[1*C + c] = sim2[c];
    std::vector<T> spat_dist_vec = spatial_distance_cpu(window_size, mid_idx);
    threshold_timer.stop_and_print();


    // --- Load F-Table (CPU) ---
    cnpy::NpyArray f_table_arr;
    try {
         f_table_arr = cnpy::npy_load(f_table_path);
    } catch (const std::exception& e) {
         std::cerr << "Error loading F-table: " << e.what() << std::endl;
         return 1;
    }
    int max_f_table_idx = f_table_arr.shape.empty() ? 0 : f_table_arr.shape[0];


    // --- Allocate GPU Memory ---
    T *d_matrix, *d_sim_thresh, *d_spat_dist, *d_f_table, *d_preds;
    bool *d_mask_pad_valid; // Device pointer can remain bool*
    // Calculate sizes based on host vector sizes
    size_t matrix_size_bytes = matrix_padded_host_vec.size() * sizeof(T);
    // Use sizeof(unsigned char) which is 1 byte
    size_t mask_size_bytes = mask_pad_valid_host_vec.size() * sizeof(unsigned char);
    size_t sim_thresh_size_bytes = sim_thresh_vec.size() * sizeof(T);
    size_t spat_dist_size_bytes = spat_dist_vec.size() * sizeof(T);
    size_t f_table_size_bytes = f_table_arr.num_bytes();
    size_t preds_size_bytes = (size_t)C * H * W * sizeof(T);

    CHECK_CUDA(cudaMalloc(&d_matrix, matrix_size_bytes));
    // Allocate device memory for bools (CUDA handles the size correctly)
    CHECK_CUDA(cudaMalloc(&d_mask_pad_valid, mask_size_bytes)); // Size matches host byte size
    CHECK_CUDA(cudaMalloc(&d_sim_thresh, sim_thresh_size_bytes));
    CHECK_CUDA(cudaMalloc(&d_spat_dist, spat_dist_size_bytes));
    CHECK_CUDA(cudaMalloc(&d_f_table, f_table_size_bytes));
    CHECK_CUDA(cudaMalloc(&d_preds, preds_size_bytes));

    // --- Copy Data Host -> Device ---
    mem_copy_h2d_timer.start();
    CHECK_CUDA(cudaMemcpy(d_matrix, matrix_padded_host_vec.data(), matrix_size_bytes, cudaMemcpyHostToDevice));
    // Now copy from unsigned char* (host) to bool* (device) - This works correctly
    CHECK_CUDA(cudaMemcpy(d_mask_pad_valid, mask_pad_valid_host_vec.data(), mask_size_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_sim_thresh, sim_thresh_vec.data(), sim_thresh_size_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_spat_dist, spat_dist_vec.data(), spat_dist_size_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_f_table, f_table_arr.data<T>(), f_table_size_bytes, cudaMemcpyHostToDevice));
    mem_copy_h2d_timer.stop_and_print();

    // --- Kernel Launch Configuration ---
    // ... (Kernel launch config remains the same) ...
    dim3 threadsPerBlock(16, 16);
    dim3 blocksPerGrid(
        (W + threadsPerBlock.x - 1) / threadsPerBlock.x,
        (H + threadsPerBlock.y - 1) / threadsPerBlock.y
    );
    std::cout << "\tLaunching Kernel with Grid: (" << blocksPerGrid.x << "," << blocksPerGrid.y << "), Block: (" << threadsPerBlock.x << "," << threadsPerBlock.y << ")" << std::endl;

    // --- Launch Kernel ---
    kernel_timer.start();
    estarfm_kernel<<<blocksPerGrid, threadsPerBlock>>>(
        d_matrix, d_mask_pad_valid, d_sim_thresh, d_spat_dist, d_f_table, d_preds,
        H, W, C, H_pad, W_pad,
        window_size, mid_idx, num_channels_x2,
        MIN_PIXEL_THRESHOLD, max_f_table_idx
    );
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());
    kernel_timer.stop_and_print("\t");

    // --- Copy Results Device -> Host ---
    mem_copy_d2h_timer.start();
    std::vector<T> preds_vec(C * H * W);
    CHECK_CUDA(cudaMemcpy(preds_vec.data(), d_preds, preds_size_bytes, cudaMemcpyDeviceToHost));
    mem_copy_d2h_timer.stop_and_print();

    // --- Save Results ---
    save_timer.start();
    std::vector<size_t> preds_shape = {(size_t)C, (size_t)H, (size_t)W};
    try {
        // Use the correct npy_save overload which takes pointer, shape, mode
        cnpy::npy_save(prediction_output_path, preds_vec.data(), preds_shape, "w");
        std::cout << "\tPrediction saved to: " << prediction_output_path << std::endl;
    } catch (const std::exception& e) {
        std::cerr << "Error saving prediction NPY file: " << e.what() << std::endl;
    }
    save_timer.stop_and_print();


    // --- Cleanup GPU Memory ---
    // ... (Cleanup remains the same) ...
    CHECK_CUDA(cudaFree(d_matrix));
    CHECK_CUDA(cudaFree(d_mask_pad_valid));
    CHECK_CUDA(cudaFree(d_sim_thresh));
    CHECK_CUDA(cudaFree(d_spat_dist));
    CHECK_CUDA(cudaFree(d_f_table));
    CHECK_CUDA(cudaFree(d_preds));

    // --- Total Time ---
    // ... (Total time calculation remains the same) ...
    auto host_end_time = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> host_elapsed = host_end_time - host_start_time;
    std::cout << "Total host execution time: " << host_elapsed.count() << " seconds." << std::endl;


    return 0;
}