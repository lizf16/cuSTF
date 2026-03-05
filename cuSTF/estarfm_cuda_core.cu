#include "estarfm_cuda_core.h" // Corresponding header
#include "cuda_utils.h"      // Shared utilities (T, CHECK_CUDA, CudaTimer)

#include <iostream>
#include <vector>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <limits>
#include <cstring>
#include <map>
#include <string>
#include <algorithm> // For std::fill, std::max, std::copy

#include <cuda_runtime.h>
#include <device_launch_parameters.h>

// Define constants used within this file (could be members if needed)
constexpr float ESTARFM_REGRESS_BETA_MAX = 5.0f;
constexpr float ESTARFM_COARSE_CHANGE_THRESHOLD_FACTOR = 0.02f;

// === Forward Declarations of Device/Kernel Functions ===

// Matches regress_cu2_device logic from original .cu
// Takes pointers to the *center* pixel's fine values for similarity checks
__device__ T regress_device(
    const T* __restrict__ matrix, // Full padded matrix (5, C, H_pad, W_pad)
    int C, int H_pad, int W_pad,
    int row, int col,             // Top-left corner of the window in padded matrix
    int window_size, int mid_idx,
    const bool* __restrict__ mask_pad_valid, // Padded validity mask (1=valid)
    const T* __restrict__ sim_thresh,      // Similarity thresholds [sim0_c0..cC, sim1_c0..cC]
    const T* __restrict__ f0_pixel_center, // Fine pixel @ t0 (center) [C elements]
    const T* __restrict__ f1_pixel_center, // Fine pixel @ t1 (center) [C elements]
    int num_similar_pixels,
    int chan,                      // Current channel being processed
    const T* __restrict__ f_table, // F-table on GPU
    int max_f_table_idx
);

// Main ESTARFM kernel
__global__ void estarfm_kernel(
    const T* __restrict__ matrix,           // Input: 5, C, H_pad, W_pad
    const bool* __restrict__ mask_pad_valid,   // Input: H_pad, W_pad (1=valid)
    const T* __restrict__ sim_thresh,       // Input: 2 * C
    const T* __restrict__ spat_dist,        // Input: window_size * window_size
    const T* __restrict__ dF_Table,         // Input: F-table
    T* __restrict__ d_preds,              // Output: C, H, W
    int H, int W, int C,
    int H_pad, int W_pad,
    int window_size, int mid_idx,
    T num_channels_x2,                     // 2.0 * C
    int min_pixel_threshold,
    float dn_min, float dn_max,
    float coarse_change_threshold_factor,
    int max_f_table_idx
);


// === ESTARFMModel Method Implementations ===

ESTARFMModel::ESTARFMModel(int window_size, T im_nodata, int number_class, T dn_min, T dn_max,
                           int min_pixel_threshold, const std::vector<int>& block_dims,
                           const std::vector<T>& f_table_data) :
    window_size_(window_size), im_nodata_(im_nodata), number_class_(number_class),
    dn_min_(dn_min), dn_max_(dn_max), min_pixel_threshold_(min_pixel_threshold),
    cuda_block_dims_(block_dims), mid_idx_(window_size / 2),
    max_f_table_idx_(f_table_data.size())
{
    // --- Validation ---
    if (window_size_ <= 0 || window_size_ % 2 == 0) {
        throw std::invalid_argument("[ESTARFMModel] Window size must be a positive odd integer.");
    }
    if (cuda_block_dims_.size() != 2) {
        throw std::invalid_argument("[ESTARFMModel] block_dims must be a vector/list/tuple of size 2 (x, y) for ESTARFM.");
    }
    long long threads_per_block_product = 1;
    for (int dim : cuda_block_dims_) {
        if (dim <= 0) { throw std::invalid_argument("[ESTARFMModel] block_dims dimensions must be positive."); }
        if (threads_per_block_product > std::numeric_limits<long long>::max() / dim) { threads_per_block_product = std::numeric_limits<long long>::max(); break; }
        threads_per_block_product *= dim;
    }
    int max_threads_per_block = 1024;
    cudaDeviceProp prop;
    cudaError_t prop_err = cudaGetDeviceProperties(&prop, 0);
    if (prop_err == cudaSuccess) {
         max_threads_per_block = prop.maxThreadsPerBlock;
         if (cuda_block_dims_[0] > prop.maxThreadsDim[0] || cuda_block_dims_[1] > prop.maxThreadsDim[1]) {
             throw std::invalid_argument("[ESTARFMModel] One or more block_dims exceed device limits for individual dimensions (x, y).");
         }
    } else { std::cerr << "Warning: [ESTARFMModel] Failed to get device properties to check maxThreadsPerBlock. Using default limit 1024. CUDA Error: " << cudaGetErrorString(prop_err) << std::endl;}
    if (threads_per_block_product > max_threads_per_block) { throw std::invalid_argument("[ESTARFMModel] Product of block_dims exceeds device limit (" + std::to_string(max_threads_per_block) + ")."); }
    if (f_table_data.empty()) { throw std::invalid_argument("[ESTARFMModel] F-table data cannot be empty."); }

    // --- Precompute Spatial Distance & Upload F-Table ---
    spat_dist_host_ = calculate_spatial_distance_cpu(window_size_, mid_idx_);
    size_t spat_dist_size_bytes = spat_dist_host_.size() * sizeof(T);
    size_t f_table_size_bytes = f_table_data.size() * sizeof(T);
    T* temp_spat_dist = nullptr; // Use temps for allocation safety
    T* temp_f_table = nullptr;
    try {
        CHECK_CUDA(cudaMalloc(&temp_spat_dist, spat_dist_size_bytes));
        CHECK_CUDA(cudaMemcpy(temp_spat_dist, spat_dist_host_.data(), spat_dist_size_bytes, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&temp_f_table, f_table_size_bytes));
        CHECK_CUDA(cudaMemcpy(temp_f_table, f_table_data.data(), f_table_size_bytes, cudaMemcpyHostToDevice));
        // Assign member pointers only after successful allocation and copy
        d_spat_dist_ = temp_spat_dist;
        d_f_table_ = temp_f_table;
    } catch (...) { // Catch any exception (std::runtime_error from CHECK_CUDA or std::bad_alloc)
        if (temp_spat_dist) cudaFree(temp_spat_dist);
        if (temp_f_table) cudaFree(temp_f_table);
        // Ensure members are null if setup failed
        d_spat_dist_ = nullptr;
        d_f_table_ = nullptr;
        throw; // Re-throw
    }
}

ESTARFMModel::~ESTARFMModel() {
    if (d_spat_dist_) cudaFree(d_spat_dist_);
    if (d_f_table_) cudaFree(d_f_table_);
}

std::vector<T> ESTARFMModel::calculate_spatial_distance_cpu(int ws, int mid) {
    std::vector<T> sd(ws * ws);
    T max_dist = static_cast<T>(mid);
    if (max_dist <= 0.0f) max_dist = 1.0f;
    for (int i = 0; i < ws; ++i) {
        for (int j = 0; j < ws; ++j) {
            T dx = static_cast<T>(i - mid);
            T dy = static_cast<T>(j - mid);
            T dist = std::sqrt(dx * dx + dy * dy);
            sd[i * ws + j] = dist / max_dist + T(1.0f);
        }
    }
    return sd;
}

std::vector<T> ESTARFMModel::calculate_similarity_threshold_cpu(const T* f_ptr, int C, int H, int W) {
    std::vector<T> thresholds(C);
    size_t elements_per_channel = (size_t)H * W;
    for (int c = 0; c < C; ++c) {
        double sum = 0.0, sum_sq = 0.0;
        long long count = 0;
        const T* channel_data = f_ptr + (size_t)c * elements_per_channel;
        for (size_t i = 0; i < elements_per_channel; ++i) {
            T val = channel_data[i];
            // Use dn_min_ as lower bound, exclude im_nodata_
            if (val != im_nodata_ && val >= dn_min_) {
                sum += val;
                sum_sq += (double)val * val;
                count++;
            }
        }
        if (count > 1) {
            double mean = sum / count;
            double variance = std::max(0.0, (sum_sq / count) - (mean * mean));
            thresholds[c] = static_cast<T>(std::sqrt(variance) * 2.0 / number_class_);
            if (thresholds[c] < 0) thresholds[c] = 0; // Ensure non-negative
        } else {
            thresholds[c] = T(0.0f);
        }
    }
    return thresholds;
}

// --- Main Prediction Method ---
std::pair<std::vector<T>, std::map<std::string, float>> ESTARFMModel::predict(
    const T* c0_ptr, const T* f0_ptr, const T* c1_ptr, const T* f1_ptr, const T* c2_ptr,
    const unsigned char* combined_mask_ptr, int C, int H, int W)
{
    // --- Validation ---
    if (!c0_ptr || !f0_ptr || !c1_ptr || !f1_ptr || !c2_ptr || !combined_mask_ptr) { /* ... error ... */ }
    if (C <= 0 || H <= 0 || W <= 0) { /* ... error ... */ }
    if (!d_spat_dist_ || !d_f_table_) { /* ... error ... */ }

    std::map<std::string, float> timings;
    CudaTimer overall_timer("CPU: Overall Predict", false);
    overall_timer.start();

    CudaTimer prep_timer("CPU: Data Preparation", false);
    prep_timer.start();

    // 1. Calculate Similarity Thresholds (sim0 based on f0, sim1 based on f1)
    std::vector<T> sim0 = calculate_similarity_threshold_cpu(f0_ptr, C, H, W);
    std::vector<T> sim1 = calculate_similarity_threshold_cpu(f1_ptr, C, H, W);
    std::vector<T> sim_thresh_vec(2 * C);
    std::copy(sim0.begin(), sim0.end(), sim_thresh_vec.begin());
    std::copy(sim1.begin(), sim1.end(), sim_thresh_vec.begin() + C);

    // 2. Prepare Padded Input Matrix and Validity Mask based on Combined Mask
    int H_pad = H + 2 * mid_idx_;
    int W_pad = W + 2 * mid_idx_;
    size_t padded_plane_size = (size_t)H_pad * W_pad;
    size_t original_plane_size = (size_t)H * W;
    size_t matrix_total_elements = (size_t)5 * C * padded_plane_size; // 5 time slices
    size_t time_stride = (size_t)C * padded_plane_size;
    size_t channel_stride = padded_plane_size;

    std::vector<T> matrix_host_vec(matrix_total_elements, im_nodata_);
    std::vector<unsigned char> mask_pad_valid_host_vec(padded_plane_size, 0); // 0=invalid

    const T* src_ptrs[] = { c2_ptr, c0_ptr, c1_ptr, f0_ptr, f1_ptr }; // Order matches kernel access

    for (int r = 0; r < H; ++r) {
        for (int col = 0; col < W; ++col) {
            size_t flat_idx = (size_t)r * W + col;
            if (combined_mask_ptr[flat_idx] == 1) { // If valid (mask=1)
                size_t dst_idx_padded = (size_t)(r + mid_idx_) * W_pad + (col + mid_idx_);
                mask_pad_valid_host_vec[dst_idx_padded] = 1; // Mark padded mask valid

                for (int t = 0; t < 5; ++t) { // Loop time slices
                    const T* current_src_base = src_ptrs[t];
                    for (int c = 0; c < C; ++c) {
                         size_t src_idx_flat = (size_t)c * original_plane_size + flat_idx;
                         size_t dst_idx_flat = (size_t)t * time_stride + (size_t)c * channel_stride + dst_idx_padded;
                         // Only copy if source is not already nodata (optional, kernel handles it)
                         // if (current_src_base[src_idx_flat] != im_nodata_) {
                              matrix_host_vec[dst_idx_flat] = current_src_base[src_idx_flat];
                         // }
                    }
                }
            } // else leave matrix=nodata, mask_pad=0
        }
    }

    timings["CPU: Data Preparation"] = prep_timer.stop();

    // 3. Perform GPU Prediction
    std::vector<T> preds_host;
    prepare_input_and_predict_gpu(
        matrix_host_vec.data(),
        mask_pad_valid_host_vec.data(),
        sim_thresh_vec,
        preds_host,
        C, H, W, H_pad, W_pad,
        timings);

    timings["CPU: Overall Predict"] = overall_timer.stop();
    return {std::move(preds_host), timings};
}

// --- Helper: Manages GPU allocation, transfers, kernel launch ---
void ESTARFMModel::prepare_input_and_predict_gpu(
    const T* matrix_host_ptr,
    const unsigned char* mask_pad_valid_host_ptr,
    const std::vector<T>& sim_threshold_vec,
    std::vector<T>& preds_host,
    int C, int H, int W, int H_pad, int W_pad,
    std::map<std::string, float>& timings)
{
    CudaTimer gpu_timer("GPU: Full Prediction", true);
    gpu_timer.start();

    CudaTimer mem_timer("GPU: Alloc+H2D", true);
    mem_timer.start();

    // Allocate GPU Memory
    T *d_matrix = nullptr, *d_sim_thresh = nullptr, *d_preds = nullptr;
    bool *d_mask_pad_valid = nullptr; // Kernel uses bool*

    size_t matrix_size_bytes = (size_t)5 * C * H_pad * W_pad * sizeof(T);
    size_t mask_size_bytes = (size_t)H_pad * W_pad * sizeof(unsigned char); // Size based on host vec
    size_t sim_thresh_size_bytes = sim_threshold_vec.size() * sizeof(T);
    size_t preds_size_bytes = (size_t)C * H * W * sizeof(T);

    // d_spat_dist_ and d_f_table_ allocated in constructor

    try {
        CHECK_CUDA(cudaMalloc(&d_matrix, matrix_size_bytes));
        CHECK_CUDA(cudaMalloc(&d_mask_pad_valid, mask_size_bytes)); // Alloc bool size
        CHECK_CUDA(cudaMalloc(&d_sim_thresh, sim_thresh_size_bytes));
        CHECK_CUDA(cudaMalloc(&d_preds, preds_size_bytes));

        // Copy Data H2D
        CHECK_CUDA(cudaMemcpy(d_matrix, matrix_host_ptr, matrix_size_bytes, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_mask_pad_valid, mask_pad_valid_host_ptr, mask_size_bytes, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_sim_thresh, sim_threshold_vec.data(), sim_thresh_size_bytes, cudaMemcpyHostToDevice));
    } catch (...) {
        /* ... cleanup on error ... */ throw;
    }
    timings["GPU: Alloc+H2D"] = mem_timer.stop();

    // Kernel Launch Configuration (2D Grid/Block)
    dim3 threadsPerBlock(cuda_block_dims_[0], cuda_block_dims_[1]);
    dim3 blocksPerGrid( (W + threadsPerBlock.x - 1) / threadsPerBlock.x, (H + threadsPerBlock.y - 1) / threadsPerBlock.y );

    T num_channels_x2 = static_cast<T>(2.0f * C);

    // Launch Kernel
    CudaTimer kernel_timer("GPU: Kernel Exec", true);
    kernel_timer.start();
    estarfm_kernel<<<blocksPerGrid, threadsPerBlock>>>(
        d_matrix, d_mask_pad_valid, d_sim_thresh, d_spat_dist_, d_f_table_, d_preds,
        H, W, C, H_pad, W_pad,
        window_size_, mid_idx_, num_channels_x2,
        min_pixel_threshold_, dn_min_, dn_max_,
        ESTARFM_COARSE_CHANGE_THRESHOLD_FACTOR, // Pass constant
        max_f_table_idx_
    );
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());
    timings["GPU: Kernel Exec"] = kernel_timer.stop();

    // Copy Results D2H
    CudaTimer d2h_timer("GPU: D2H Copy", true);
    d2h_timer.start();
    preds_host.resize((size_t)C * H * W);
    CHECK_CUDA(cudaMemcpy(preds_host.data(), d_preds, preds_size_bytes, cudaMemcpyDeviceToHost));
    timings["GPU: D2H Copy"] = d2h_timer.stop();

    // Cleanup GPU Memory
    CHECK_CUDA(cudaFree(d_matrix));
    CHECK_CUDA(cudaFree(d_mask_pad_valid));
    CHECK_CUDA(cudaFree(d_sim_thresh));
    CHECK_CUDA(cudaFree(d_preds));

    timings["GPU: Full Prediction"] = gpu_timer.stop();
}


// === Device & Kernel Implementations ===

// --- Device Function: Regression ---
// (This is a direct adaptation of the regress_cu2_device from the original .cu file)
// (Ensure the logic here correctly matches the original intent)
__device__ T regress_device(
    const T* __restrict__ matrix, int C, int H_pad, int W_pad,
    int row, int col, int window_size, int mid_idx,
    const bool* __restrict__ mask_pad_valid, const T* __restrict__ sim_thresh,
    const T* __restrict__ f0_pixel_center, const T* __restrict__ f1_pixel_center, // Center fine pixels
    int num_similar_pixels, int chan, const T* __restrict__ f_table, int max_f_table_idx)
{
    if (num_similar_pixels <= 1) { return T(1.0f); }
    int n2 = 2 * num_similar_pixels; // Total points for regression

    T sum_X = T(0.0f), sum_Y = T(0.0f), sum_XY = T(0.0f), sum_X2 = T(0.0f), sum_Y2 = T(0.0f);
    size_t channel_plane_size = (size_t)H_pad * W_pad;
    size_t time_plane_size = (size_t)C * channel_plane_size;

    // Base pointers for C_t0, C_t1, F_t0, F_t1 for the current channel
    const T* matrix_base_c0 = matrix + 1 * time_plane_size + chan * channel_plane_size;
    const T* matrix_base_c1 = matrix + 2 * time_plane_size + chan * channel_plane_size;
    const T* matrix_base_f0 = matrix + 3 * time_plane_size + chan * channel_plane_size;
    const T* matrix_base_f1 = matrix + 4 * time_plane_size + chan * channel_plane_size;

    // Loop through window to find *similar* pixels and accumulate sums
    for (int i = 0; i < window_size; ++i) {
        int current_row_padded = row + i;
        for (int j = 0; j < window_size; ++j) {
            int current_col_padded = col + j;
            size_t mask_idx = (size_t)current_row_padded * W_pad + current_col_padded;
            if (!mask_pad_valid[mask_idx]) { continue; }

            // Recompute similarity
            bool is_similar = true;
            size_t neighbor_pixel_offset = (size_t)current_row_padded * W_pad + current_col_padded;
            for (int c_sim = 0; c_sim < C; ++c_sim) {
                 size_t neighbor_chan_plane_offset = (size_t)c_sim * channel_plane_size + neighbor_pixel_offset;
                 T f0_neighbor = matrix[3 * time_plane_size + neighbor_chan_plane_offset]; // F_t0
                 T f1_neighbor = matrix[4 * time_plane_size + neighbor_chan_plane_offset]; // F_t1
                 bool sim_ok_t0 = fabsf(f0_neighbor - f0_pixel_center[c_sim]) <= sim_thresh[0 * C + c_sim];
                 bool sim_ok_t1 = fabsf(f1_neighbor - f1_pixel_center[c_sim]) <= sim_thresh[1 * C + c_sim];
                 if (!(sim_ok_t0 && sim_ok_t1)) { is_similar = false; break; }
            }

            if (is_similar) {
                 size_t neighbor_pixel_idx = neighbor_pixel_offset;
                 T x0 = matrix_base_c0[neighbor_pixel_idx]; T x1 = matrix_base_c1[neighbor_pixel_idx];
                 T y0 = matrix_base_f0[neighbor_pixel_idx]; T y1 = matrix_base_f1[neighbor_pixel_idx];
                 sum_X += (x0 + x1); sum_Y += (y0 + y1);
                 sum_XY += (x0 * y0 + x1 * y1); sum_X2 += (x0 * x0 + x1 * x1); sum_Y2 += (y0 * y0 + y1 * y1);
            }
        } // end j loop
    } // end i loop

    // Regression Calculation & F-Test
    if (fabsf(sum_X2 * n2 - sum_X * sum_X) < 1e-9f) { return T(1.0f); }
    T X_mean = sum_X / n2; T Y_mean = sum_Y / n2;
    T numerator = sum_XY - n2 * X_mean * Y_mean; T denominator = sum_X2 - n2 * X_mean * X_mean;
    if (fabsf(denominator) < 1e-9f) { return T(1.0f); }
    T Beta_1 = numerator / denominator;
    if (!(Beta_1 > T(0.0f) && Beta_1 <= ESTARFM_REGRESS_BETA_MAX)) { return T(1.0f); }
    T Beta_0 = Y_mean - Beta_1 * X_mean;
    T SSE = sum_Y2 - T(2.0f)*Beta_0*sum_Y - T(2.0f)*Beta_1*sum_XY + n2*Beta_0*Beta_0 + T(2.0f)*Beta_0*Beta_1*sum_X + Beta_1*Beta_1*sum_X2;
    SSE = fmaxf(T(0.0f), SSE); if (SSE < 1e-9f) { return T(1.0f); }
    int df_resid = n2 - 2; if (df_resid <= 0) { return T(1.0f); }
    T SSR = fmaxf(T(0.0f), Beta_1 * numerator);
    T F_value = (SSR * df_resid) / SSE; // df_model = 1

    // F-Table Check (assuming table is indexed by n = 0, 1, 2, ...)
    // The original code used f_table[n2], implying index matches number of points directly.
    // If table size is max_f_table_idx, valid indices are 0 to max_f_table_idx-1.
    // Check if n2 is within the valid range of the table.
    if (n2 < 0 || n2 >= max_f_table_idx) { // Use >= max size as check
         // Maybe print a warning here only once using atomics if debugging needed
         return T(1.0f); // Return default if index is out of bounds
    }

    // Perform F-test
    if (F_value >= f_table[n2]) { // Use index n2 as per original code
        return Beta_1;
    } else {
        return T(1.0f);
    }
}

// --- Main ESTARFM Kernel ---
// (This is a direct adaptation of the kernel from the original .cu file)
// (Ensure the logic correctly matches the original intent and paper)
__global__ void estarfm_kernel(
    const T* __restrict__ matrix, const bool* __restrict__ mask_pad_valid,
    const T* __restrict__ sim_thresh, const T* __restrict__ spat_dist,
    const T* __restrict__ dF_Table, T* __restrict__ d_preds,
    int H, int W, int C, int H_pad, int W_pad,
    int window_size, int mid_idx, T num_channels_x2,
    int min_pixel_threshold, float dn_min, float dn_max,
    float coarse_change_threshold_factor, int max_f_table_idx)
{
    // --- Thread Indexing & Guards ---
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= H || col >= W) { return; }

    int center_row_padded = row + mid_idx;
    int center_col_padded = col + mid_idx;
    size_t center_mask_idx = (size_t)center_row_padded * W_pad + center_col_padded;
    if (!mask_pad_valid[center_mask_idx]) {
        // Set output to nodata/nan if center is invalid
        for(int c_=0; c_<C; ++c_) {
            d_preds[(size_t)c_*H*W + (size_t)row*W + col] = static_cast<T>(NAN); // Or use im_nodata if preferred
        }
        return;
     }

    // --- Local Arrays & Initialization ---
    constexpr int MAX_C_LOCAL = 8; // Adjust if needed, check C against this
    if (C > MAX_C_LOCAL) { /* Need dynamic shared mem or error */ return; }
    T d1[MAX_C_LOCAL]={0}, d2[MAX_C_LOCAL]={0}, T1[MAX_C_LOCAL]={0}, T2[MAX_C_LOCAL]={0};
    T f_planA[MAX_C_LOCAL]={0}, f_planB[MAX_C_LOCAL]={0}, coarse_change[MAX_C_LOCAL]={0};
    T f0_pixel_center[MAX_C_LOCAL], f1_pixel_center[MAX_C_LOCAL];
    int num_similar_pixels = 0;
    int n_valid_neighbors = 0;

    // --- Precompute & Load Central Data ---
    size_t channel_plane_size = (size_t)H_pad * W_pad;
    size_t time_plane_size = (size_t)C * channel_plane_size;
    size_t center_pixel_offset = (size_t)center_row_padded * W_pad + center_col_padded;
    for (int c_ = 0; c_ < C; ++c_) {
        size_t center_chan_offset = (size_t)c_ * channel_plane_size + center_pixel_offset;
        f0_pixel_center[c_] = matrix[3 * time_plane_size + center_chan_offset]; // F_t0
        f1_pixel_center[c_] = matrix[4 * time_plane_size + center_chan_offset]; // F_t1
    }

    // === Pass 1: Accumulate d1, d2, Count Similar ===
    for (int i = 0; i < window_size; ++i) {
        int current_row_padded = row + i; // Relative to original top-left
        for (int j = 0; j < window_size; ++j) {
            int current_col_padded = col + j;
            size_t neighbor_mask_idx = (size_t)current_row_padded * W_pad + current_col_padded;
            if (!mask_pad_valid[neighbor_mask_idx]) { continue; }
            n_valid_neighbors++;

            size_t neighbor_pixel_offset = neighbor_mask_idx; // Offset within any plane
            bool is_similar = true;
            for (int c_ = 0; c_ < C; ++c_) {
                size_t neighbor_chan_plane_offset = (size_t)c_ * channel_plane_size + neighbor_pixel_offset;
                T c2_neighbor = matrix[0 * time_plane_size + neighbor_chan_plane_offset]; // C_t2
                T c0_neighbor = matrix[1 * time_plane_size + neighbor_chan_plane_offset]; // C_t0
                T c1_neighbor = matrix[2 * time_plane_size + neighbor_chan_plane_offset]; // C_t1
                // ESTARFM Diff: d1=C(t2)-C(t0), d2=C(t2)-C(t1)
                d1[c_] += c2_neighbor - c0_neighbor;
                d2[c_] += c2_neighbor - c1_neighbor;

                if (is_similar) { // Check similarity only if still possible
                    T f0_neighbor = matrix[3 * time_plane_size + neighbor_chan_plane_offset]; // F_t0
                    T f1_neighbor = matrix[4 * time_plane_size + neighbor_chan_plane_offset]; // F_t1
                    bool sim_ok_t0 = fabsf(f0_neighbor - f0_pixel_center[c_]) <= sim_thresh[0 * C + c_];
                    bool sim_ok_t1 = fabsf(f1_neighbor - f1_pixel_center[c_]) <= sim_thresh[1 * C + c_];
                    if (!(sim_ok_t0 && sim_ok_t1)) { is_similar = false; } // Don't break channel loop
                }
            } // End channel loop
            if (is_similar) { num_similar_pixels++; }
        } // End j loop
    } // End i loop (Pass 1)


    // === Calculate Temporal Weights T1, T2 ===
    for (int c_ = 0; c_ < C; ++c_) {
        T d1_abs = fabsf(d1[c_]); T d2_abs = fabsf(d2[c_]); T d_abs_sum = d1_abs + d2_abs;
        if (d_abs_sum > 1e-9f) { T1[c_] = d2_abs / d_abs_sum; T2[c_] = d1_abs / d_abs_sum; }
        else { T1[c_] = T(0.5f); T2[c_] = T(0.5f); } // Equal weight if no change or same change
    }

    // === Main Prediction Path (if enough similar pixels) ===
    if (num_similar_pixels >= min_pixel_threshold) {
        T sum_weight = T(0.0f);
        // Pass 2: Accumulate Weighted Plans & Coarse Change for SIMILAR pixels
        for (int i = 0; i < window_size; ++i) {
            int current_row_padded = row + i;
            for (int j = 0; j < window_size; ++j) {
                 int current_col_padded = col + j;
                 size_t neighbor_mask_idx = (size_t)current_row_padded * W_pad + current_col_padded;
                 if (!mask_pad_valid[neighbor_mask_idx]) { continue; }

                 // Recompute similarity (necessary as we didn't store a local mask)
                 size_t neighbor_pixel_offset = neighbor_mask_idx;
                 bool is_similar = true;
                 for (int c_sim = 0; c_sim < C; ++c_sim) {
                    size_t neighbor_chan_plane_offset = (size_t)c_sim * channel_plane_size + neighbor_pixel_offset;
                    T f0_neighbor = matrix[3*time_plane_size+neighbor_chan_plane_offset]; T f1_neighbor = matrix[4*time_plane_size+neighbor_chan_plane_offset];
                    bool sim_ok_t0 = fabsf(f0_neighbor - f0_pixel_center[c_sim]) <= sim_thresh[0*C+c_sim]; bool sim_ok_t1 = fabsf(f1_neighbor - f1_pixel_center[c_sim]) <= sim_thresh[1*C+c_sim];
                    if (!(sim_ok_t0 && sim_ok_t1)) { is_similar = false; break; }
                 }

                 if (is_similar) {
                     // Calculate Correlation Weight (tmp_w)
                    T x_sum=0, y_sum=0, xy_sum=0, x_sq=0, y_sq=0;
                    for(int c_=0; c_<C; ++c_){
                        size_t offset = (size_t)c_ * channel_plane_size + neighbor_pixel_offset;
                        T c0_ij = matrix[1*time_plane_size+offset]; T c1_ij = matrix[2*time_plane_size+offset]; // C_t0, C_t1
                        T f0_ij = matrix[3*time_plane_size+offset]; T f1_ij = matrix[4*time_plane_size+offset]; // F_t0, F_t1
                        x_sum += c0_ij+c1_ij; y_sum += f0_ij+f1_ij;
                        xy_sum += c0_ij*f0_ij + c1_ij*f1_ij;
                        x_sq += c0_ij*c0_ij + c1_ij*c1_ij; y_sq += f0_ij*f0_ij + f1_ij*f1_ij;
                        coarse_change[c_] += (c0_ij - c1_ij); // Accumulate Coarse Change C(t0)-C(t1)
                    }
                    T x_m = x_sum/num_channels_x2; T y_m = y_sum/num_channels_x2;
                    T cov_xy = xy_sum - num_channels_x2*x_m*y_m;
                    T var_x = fmaxf(0.0f, x_sq - num_channels_x2*x_m*x_m); T var_y = fmaxf(0.0f, y_sq - num_channels_x2*y_m*y_m);
                    T corr_term = T(1.0f); if(var_x * var_y > 1e-12f){ T denom_s = sqrtf(var_x*var_y); if(denom_s > 1e-12f){ T R = cov_xy/denom_s; corr_term = fmaxf(0.0f, 1.0f - fmaxf(-1.0f, fminf(1.0f, R))); } }
                    size_t spat_idx = (size_t)i*window_size+j; T weight_d = corr_term * spat_dist[spat_idx];
                    T tmp_w = (weight_d > 1e-12f) ? 1.0f/weight_d : 0.0f;
                    sum_weight += tmp_w;

                    // Accumulate Plans
                    for(int c_=0; c_<C; ++c_){
                        size_t offset = (size_t)c_ * channel_plane_size + neighbor_pixel_offset;
                        T c2_ij = matrix[0*time_plane_size+offset]; T c0_ij = matrix[1*time_plane_size+offset]; T c1_ij = matrix[2*time_plane_size+offset];
                        T f0_ij = matrix[3*time_plane_size+offset]; T f1_ij = matrix[4*time_plane_size+offset];
                        // Plan A: delta_f = T1*(C(t2)-C(t0)) + T2*(C(t2)-C(t1))
                        T delta_f = T1[c_] * (c2_ij - c0_ij) + T2[c_] * (c2_ij - c1_ij);
                        f_planA[c_] += delta_f * tmp_w;
                        // Plan B: Weighted fine average = T1*F(t0) + T2*F(t1)
                        f_planB[c_] += (T1[c_] * f0_ij + T2[c_] * f1_ij) * tmp_w;
                    }
                 } // end if similar
            } // end j loop
        } // end i loop (Pass 2)

        // Final Prediction Calculation (Main Path)
        T inv_sum_weight = (sum_weight > 1e-9f) ? 1.0f / sum_weight : 0.0f;
        for (int c_ = 0; c_ < C; ++c_) {
            T V_cand;
            // Check coarse change threshold relative to number of similar pixels
            if (fabsf(coarse_change[c_]) < (coarse_change_threshold_factor * num_similar_pixels)) {
                 V_cand = T(1.0f);
            } else {
                 // Call regression function. Pass top-left corner (row, col) of window in *original* image space.
                 V_cand = regress_device(matrix, C, H_pad, W_pad, row, col, window_size, mid_idx, mask_pad_valid, sim_thresh, f0_pixel_center, f1_pixel_center, num_similar_pixels, c_, dF_Table, max_f_table_idx);
            }
            // Combine: Pred = T1*F(t0)_center + T2*F(t1)_center + WeightedChange*V
            T predicted_value = (f0_pixel_center[c_] * T1[c_] + f1_pixel_center[c_] * T2[c_]) + (f_planA[c_] * V_cand * inv_sum_weight);
            // Revise abnormal
            T final_pred = predicted_value;
            if (predicted_value < dn_min || predicted_value > dn_max) {
                final_pred = f_planB[c_] * inv_sum_weight; // Fallback Plan B
                final_pred = fmaxf(dn_min, fminf(dn_max, final_pred));
            }
            // Write output
            d_preds[(size_t)c_ * H * W + (size_t)row * W + col] = final_pred;
        } // End channel loop

    } else {
        // === Fallback Path (Insufficient Similar Pixels) ===
        T inv_n_valid_neighbors = (n_valid_neighbors > 0) ? 1.0f / static_cast<T>(n_valid_neighbors) : 0.0f;
        for (int c_ = 0; c_ < C; ++c_) {
            // Pred = T1 * [F(t0)_center + mean(C(t2)-C(t0))] + T2 * [F(t1)_center + mean(C(t2)-C(t1))]
            T term1 = f0_pixel_center[c_] + d1[c_] * inv_n_valid_neighbors; // d1 = sum(C(t2)-C(t0))
            T term2 = f1_pixel_center[c_] + d2[c_] * inv_n_valid_neighbors; // d2 = sum(C(t2)-C(t1))
            T predicted_value = T1[c_] * term1 + T2[c_] * term2;
            // Revise abnormal
            T final_pred = predicted_value;
            if (predicted_value < dn_min || predicted_value > dn_max) {
                 final_pred = T1[c_] * f0_pixel_center[c_] + T2[c_] * f1_pixel_center[c_]; // Fallback weighted fine center
                 final_pred = fmaxf(dn_min, fminf(dn_max, final_pred));
            }
            // Write output
            d_preds[(size_t)c_ * H * W + (size_t)row * W + col] = final_pred;
        } // End channel loop
    } // End if/else num_similar_pixels
}