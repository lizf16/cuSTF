// fitfc_cuda_optimized_v3.cu // New version name
#include <iostream>
#include <vector>
#include <string>
#include <cmath>
#include <chrono>
#include <numeric>
#include <stdexcept>
#include <limits>
#include <utility> // For std::pair
#include <cstdlib> // For std::getenv, exit
#include <cstring> // For memcpy
#include <algorithm> // For std::min, std::max

// CUDA includes
#include <cuda_runtime.h>
#include <device_launch_parameters.h>

// cnpy include
#include "cnpy.h"

// --- Configuration Constants ---
// Match fitfc_core_cuda.py's assumed config or your actual config
constexpr int FITFC_RM_WIN_SIZE_CONST = 3;
constexpr int FITFC_SIMILAR_WIN_SIZE_CONST = 31; // Example, adjust if needed
constexpr int FITFC_SIMILAR_NUM_CONST = 20;   // Example, adjust if needed
// ** CRITICAL: Set based on expected input/output range **
constexpr float INTERNAL_MIN_VAL = -1.0f; // Assuming input is [-1, 1]
constexpr float INTERNAL_MAX_VAL = 1.0f;  // Assuming input is [-1, 1]
constexpr float IM_NODATA = -99.0f;      // Indicator for no-data/padding

// Derived constants
constexpr int FITFC_RM_WIN_MID_CONST = FITFC_RM_WIN_SIZE_CONST / 2;
constexpr int FITFC_SIM_WIN_MID_CONST = FITFC_SIMILAR_WIN_SIZE_CONST / 2;

// Data type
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
    bool use_cuda_events;
    std::chrono::high_resolution_clock::time_point cpu_start_time;
public:
    CudaTimer(std::string timer_name = "Timer", bool cuda_timing = true) : name(timer_name), use_cuda_events(cuda_timing) {
         if (use_cuda_events) { start_event = nullptr; stop_event = nullptr; }
    }
    ~CudaTimer() {
        if (start_event) cudaEventDestroy(start_event);
        if (stop_event) cudaEventDestroy(stop_event);
    }
    void start() {
        if (use_cuda_events) {
             if (!start_event) CHECK_CUDA(cudaEventCreate(&start_event));
             if (!stop_event) CHECK_CUDA(cudaEventCreate(&stop_event));
            CHECK_CUDA(cudaEventRecord(start_event));
        } else { cpu_start_time = std::chrono::high_resolution_clock::now(); }
        running = true;
    }
    float stop() {
        if (!running) { return 0.0f; }
        float elapsed_ms = 0;
        if (use_cuda_events) {
             if (!start_event || !stop_event) { return 0.0f; }
            CHECK_CUDA(cudaEventRecord(stop_event));
            CHECK_CUDA(cudaDeviceSynchronize()); // Corrected synchronize call
            CHECK_CUDA(cudaEventElapsedTime(&elapsed_ms, start_event, stop_event));
        } else {
            auto cpu_end_time = std::chrono::high_resolution_clock::now();
            std::chrono::duration<double, std::milli> cpu_elapsed = cpu_end_time - cpu_start_time;
            elapsed_ms = static_cast<float>(cpu_elapsed.count());
        }
        running = false; return elapsed_ms;
    }
    void stop_and_print(const std::string& prefix = "\t") {
         float ms = stop(); std::cout << prefix << name << " use time: " << ms / 1000.0f << " seconds." << std::endl;
    }
};

// --- Host Helper Functions ---
std::vector<T> transpose_chw_to_hwc_cpu(const std::vector<T>& chw_vec, int C, int H, int W) {
    std::vector<T> hwc_vec((size_t)C * H * W); size_t hw = (size_t)H * W;
    for (int c = 0; c < C; ++c) for (int h = 0; h < H; ++h) for (int w = 0; w < W; ++w)
        hwc_vec[(size_t)h * W * C + w * C + c] = chw_vec[(size_t)c * hw + h * W + w];
    return hwc_vec;
}
std::vector<T> transpose_hwc_to_chw_cpu(const std::vector<T>& hwc_vec, int C, int H, int W) {
    std::vector<T> chw_vec((size_t)C * H * W); size_t hw = (size_t)H * W;
    for (int h = 0; h < H; ++h) for (int w = 0; w < W; ++w) for (int c = 0; c < C; ++c)
        chw_vec[(size_t)c * hw + h * W + w] = hwc_vec[(size_t)h * W * C + w * C + c];
    return chw_vec;
}
std::vector<T> pad_data_cpu(const std::vector<T>& hwc_vec, int H, int W, int C, int pad_size) {
    if (pad_size == 0) return hwc_vec;
    int H_pad = H + 2 * pad_size; int W_pad = W + 2 * pad_size;
    std::vector<T> padded_vec((size_t)H_pad * W_pad * C, IM_NODATA);
    for (int h = 0; h < H; ++h) for (int w = 0; w < W; ++w) for (int c = 0; c < C; ++c) {
        size_t src_idx = (size_t)h * W * C + w * C + c;
        // Only copy if source data is not already NODATA (preserve original NODATA)
        if (hwc_vec[src_idx] != IM_NODATA) {
            size_t dst_idx = (size_t)(h + pad_size) * W_pad * C + (w + pad_size) * C + c;
            padded_vec[dst_idx] = hwc_vec[src_idx];
        }
    }
    return padded_vec;
}
std::vector<T> downscale_local_mean_cpu(const std::vector<T>& hwc_fine, int Hf, int Wf, int C, int scale_factor) {
    if (scale_factor <= 0) throw std::runtime_error("Scale factor must be positive.");
    if (Hf % scale_factor != 0 || Wf % scale_factor != 0) std::cerr << "Warning: Fine dims not perfectly divisible by scale factor." << std::endl;
    int Hc = Hf / scale_factor; int Wc = Wf / scale_factor;
    if (Hc == 0 || Wc == 0) throw std::runtime_error("Resulting coarse dimensions are zero.");
    std::vector<T> hwc_coarse((size_t)Hc * Wc * C, IM_NODATA);

    for (int hc = 0; hc < Hc; ++hc) for (int wc = 0; wc < Wc; ++wc) {
        int h_start = hc * scale_factor; int w_start = wc * scale_factor;
        for (int c = 0; c < C; ++c) {
            T sum = 0.0; int count = 0;
            for (int i = 0; i < scale_factor; ++i) {
                int current_h = h_start + i; if (current_h >= Hf) continue;
                for (int j = 0; j < scale_factor; ++j) {
                    int current_w = w_start + j; if (current_w >= Wf) continue;
                    size_t fine_idx = (size_t)current_h * Wf * C + current_w * C + c;
                    T val = hwc_fine[fine_idx];
                    if (val != IM_NODATA) { sum += val; count++; }
                }
            }
            size_t coarse_idx = (size_t)hc * Wc * C + wc * C + c;
            if (count > 0) hwc_coarse[coarse_idx] = sum / static_cast<T>(count);
        }
    }
    return hwc_coarse;
}
std::vector<T> spatial_distance_weights_cpu(int window_size) {
    std::cout << "\tPrecomputing similarity spatial distances (CPU)..." << std::endl;
    if (window_size <= 0 || window_size % 2 == 0) throw std::runtime_error("Window size must be positive and odd.");
    int mid_idx = window_size / 2;
    T mid_idx_f = static_cast<T>(mid_idx); if (mid_idx_f < 1.0f) mid_idx_f = 1.0f;
    std::vector<T> weights((size_t)window_size * window_size);
    T epsilon = 1e-9f; // Epsilon from Numba version

    for (int i = 0; i < window_size; ++i) for (int j = 0; j < window_size; ++j) {
        T dx = static_cast<T>(i - mid_idx); T dy = static_cast<T>(j - mid_idx);
        T dist = std::sqrt(dx * dx + dy * dy);
        // Weight calculation matching Numba version: 1 + dist / (mid_idx + eps)
        T d_weight = 1.0f + dist / (mid_idx_f + epsilon);
        weights[(size_t)i * window_size + j] = d_weight;
    }
    std::cout << "\t  Done." << std::endl;
    return weights;
}

// --- CUDA Device Function: Linear Regression (3x3 Window, handles NODATA) ---
__device__ inline void linear_regression_3x3_device(
    const T* __restrict__ X_pad, const T* __restrict__ Y_pad,
    int Hc, int Wc, int C, int row_c, int col_c, int chan,
    T& a, T& b, T& residual)
{
    T N = T(0.0f); T sum_x = 0.0f, sum_y = 0.0f, sum_xy = 0.0f, sum_xx = 0.0f;
    int Hc_pad = Hc + 2; int Wc_pad = Wc + 2;

    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) {
        size_t idx_pad = (size_t)(row_c + i) * Wc_pad * C + (col_c + j) * C + chan;
        T x_val = X_pad[idx_pad]; T y_val = Y_pad[idx_pad];
        if (x_val != IM_NODATA && y_val != IM_NODATA) {
            sum_x += x_val; sum_y += y_val; sum_xy += x_val * y_val; sum_xx += x_val * x_val;
            N += T(1.0f);
        }
    }

    a = IM_NODATA; b = IM_NODATA; residual = IM_NODATA; // Default to NODATA

    if (N >= 3.0f) { // Require min points
        T denominator = N * sum_xx - sum_x * sum_x;
        if (fabsf(denominator) < 1e-9f) { a = 0.0f; b = sum_y / N; } // Check variance
        else { a = (N * sum_xy - sum_x * sum_y) / denominator; b = (sum_y - a * sum_x) / N; }

        size_t center_idx_pad = (size_t)(row_c + 1) * Wc_pad * C + (col_c + 1) * C + chan;
        T center_x = X_pad[center_idx_pad]; T center_y = Y_pad[center_idx_pad];
        // Calculate residual only if center is valid and a,b are valid
        if (center_x != IM_NODATA && center_y != IM_NODATA && a != IM_NODATA && b != IM_NODATA) {
             residual = center_y - (a * center_x + b);
        }
    }
}

// --- CUDA Kernel 1: Coarse Regression ---
__global__ void regression_fitfc_kernel(
    const T* __restrict__ C_tb_coarse_pad, const T* __restrict__ C_tp_coarse_pad,
    T* __restrict__ a_coarse, T* __restrict__ b_coarse, T* __restrict__ r_coarse,
    int Hc, int Wc, int C)
{
    int col_c = blockIdx.x * blockDim.x + threadIdx.x; int row_c = blockIdx.y * blockDim.y + threadIdx.y; int chan  = blockIdx.z * blockDim.z + threadIdx.z;
    if (row_c < Hc && col_c < Wc && chan < C) {
        T a = IM_NODATA, b = IM_NODATA, r = IM_NODATA;
        linear_regression_3x3_device(C_tb_coarse_pad, C_tp_coarse_pad, Hc, Wc, C, row_c, col_c, chan, a, b, r);
        size_t out_idx = (size_t)row_c * Wc * C + col_c * C + chan;
        a_coarse[out_idx] = a; b_coarse[out_idx] = b; r_coarse[out_idx] = r;
    }
}

// --- CUDA Kernel 2: Select Similar Pixels (handles NODATA) ---
__global__ void select_similar_pixels_fitfc_kernel(
    const T* __restrict__ F_tb_pad, const T* __restrict__ d_distances_weights_flat,
    unsigned short* __restrict__ similar_indices, T* __restrict__ similar_weights,
    int H, int W, int C, int Hf_pad, int Wf_pad,
    int window_size, int mid_idx, int k_similar)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x; int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < H && col < W) {
        int center_row_pad = row + mid_idx; int center_col_pad = col + mid_idx;
        bool center_is_nodata = false; T center_vals[16];
        if (C > 16) return;
        for (int c_ = 0; c_ < C; ++c_) {
             size_t center_idx_pad = (size_t)center_row_pad * Wf_pad * C + center_col_pad * C + c_;
             center_vals[c_] = F_tb_pad[center_idx_pad];
             if (center_vals[c_] == IM_NODATA) { center_is_nodata = true; break; }
        }

        size_t base_out_idx = ((size_t)row * W + col) * k_similar;
        if (center_is_nodata) {
             T zero_weight = T(0.0f);
             for (int k = 0; k < k_similar; ++k) { similar_indices[base_out_idx + k] = 0; similar_weights[base_out_idx + k] = zero_weight; }
             return;
        }

        T local_top_k_dist[FITFC_SIMILAR_NUM_CONST]; unsigned short local_top_k_indices[FITFC_SIMILAR_NUM_CONST];
        // Initialize with a value larger than max possible MAD (C * range_width)
        T init_val = T(C * (INTERNAL_MAX_VAL - INTERNAL_MIN_VAL) + 1.0f);
        for (int k = 0; k < k_similar; ++k) { local_top_k_dist[k] = init_val; local_top_k_indices[k] = 0; }

        int valid_neighbor_count = 0;
        for (int i = 0; i < window_size; ++i) {
            int neighbor_row_pad = row + i;
            for (int j = 0; j < window_size; ++j) {
                 int neighbor_col_pad = col + j;
                T mad = T(0.0f); bool neighbor_valid = true;
                for (int chan = 0; chan < C; ++chan) {
                     size_t neighbor_idx_pad = (size_t)neighbor_row_pad * Wf_pad * C + neighbor_col_pad * C + chan;
                     T neighbor_val = F_tb_pad[neighbor_idx_pad];
                     if (neighbor_val == IM_NODATA) { neighbor_valid = false; break; }
                     mad += fabsf(center_vals[chan] - neighbor_val);
                }
                if (!neighbor_valid) continue;
                mad /= T(C); valid_neighbor_count++;
                unsigned short flat_idx = (unsigned short)(i * window_size + j);
                if (mad < local_top_k_dist[k_similar - 1]) {
                    int pos = k_similar - 1;
                    while (pos > 0 && mad < local_top_k_dist[pos - 1]) {
                        local_top_k_dist[pos] = local_top_k_dist[pos - 1]; local_top_k_indices[pos] = local_top_k_indices[pos - 1];
                        pos--;
                    }
                    local_top_k_dist[pos] = mad; local_top_k_indices[pos] = flat_idx;
                }
            }
        }

        if (valid_neighbor_count == 0) {
             T zero_weight = T(0.0f);
             for (int k = 0; k < k_similar; ++k) { similar_indices[base_out_idx + k] = 0; similar_weights[base_out_idx + k] = zero_weight; }
             return;
        }

        T sum_reciprocal_dist = T(0.0f); T temp_weights[FITFC_SIMILAR_NUM_CONST];
        for (int k = 0; k < k_similar; ++k) {
            unsigned short idx_k = local_top_k_indices[k]; similar_indices[base_out_idx + k] = idx_k;
            if (local_top_k_dist[k] >= init_val) { temp_weights[k] = T(0.0f); } // Is placeholder
            else {
                T spatial_dist_metric = d_distances_weights_flat[idx_k]; // Get 1 + d/(mid+eps)
                temp_weights[k] = (spatial_dist_metric < 1e-9f) ? T(1e9f) : T(1.0f) / spatial_dist_metric;
                sum_reciprocal_dist += temp_weights[k];
            }
        }

        if (sum_reciprocal_dist > 1e-9f) {
            T inv_sum = T(1.0f) / sum_reciprocal_dist;
            for (int k = 0; k < k_similar; ++k) { similar_weights[base_out_idx + k] = temp_weights[k] * inv_sum; }
        } else {
             T zero_weight = T(0.0f);
             for (int k = 0; k < k_similar; ++k) { similar_weights[base_out_idx + k] = zero_weight; }
        }
    }
}

// --- CUDA Device Function: Clip Value (Handles NODATA) ---
__device__ inline T clip_gpu_device(T val, T min_val, T max_val) {
    if (val == IM_NODATA) return IM_NODATA;
    return fmaxf(min_val, fminf(val, max_val));
}

// --- CUDA Kernel 3: Final Prediction (Uses Coarse a,b,r; Handles NODATA) ---
// Matches Numba CUDA workflow
__global__ void prediction_fitfc_kernel(
    const T* __restrict__ F_tb_hwc,            // Fine T_base (H, W, C) - UNPADDED
    const T* __restrict__ d_a_coarse,          // Coarse regression 'a' (Hc_down, Wc_down, C)
    const T* __restrict__ d_b_coarse,          // Coarse regression 'b' (Hc_down, Wc_down, C)
    const T* __restrict__ d_r_coarse,          // Coarse residual (Hc_down, Wc_down, C)
    const unsigned short* __restrict__ similar_indices, // Similar pixel window indices (H, W, K)
    const T* __restrict__ similar_weights,           // Similar pixel weights (H, W, K)
    T* __restrict__ F_tp_pred_out,           // Output prediction (H, W, C)
    int H, int W, int C,                       // Fine dimensions
    int Hc_down, int Wc_down,                  // Downscaled Coarse dimensions
    int scale_factor,
    int window_size, int mid_idx, int k_similar // Similarity parameters
)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x; int row = blockIdx.y * blockDim.y + threadIdx.y; int chan = blockIdx.z * blockDim.z + threadIdx.z;
    if (row < H && col < W && chan < C) {
        size_t center_idx_fine = (size_t)row * W * C + col * C + chan;
        T f_tb_center = F_tb_hwc[center_idx_fine];
        if (f_tb_center == IM_NODATA) { F_tp_pred_out[center_idx_fine] = IM_NODATA; return; }

        int center_row_c = min(row / scale_factor, Hc_down - 1); int center_col_c = min(col / scale_factor, Wc_down - 1);
        size_t center_idx_coarse = (size_t)center_row_c * Wc_down * C + center_col_c * C + chan;
        T a = d_a_coarse[center_idx_coarse]; T b = d_b_coarse[center_idx_coarse]; T r_center = d_r_coarse[center_idx_coarse];
        if (a == IM_NODATA || b == IM_NODATA || r_center == IM_NODATA) { F_tp_pred_out[center_idx_fine] = IM_NODATA; return; }

        T sf_sum = T(0.0f); T rc_sum = T(0.0f); T total_weight_used = T(0.0f);
        size_t base_sim_idx = ((size_t)row * W + col) * k_similar;

        for (int k = 0; k < k_similar; ++k) {
            size_t sim_idx_k = base_sim_idx + k;
            unsigned short neighbor_flat_idx = similar_indices[sim_idx_k];
            T weight_k = similar_weights[sim_idx_k];
            if (weight_k <= 1e-9f) continue;

            int offset_i = neighbor_flat_idx / window_size; int offset_j = neighbor_flat_idx % window_size;
            int neighbor_row_abs = max(0, min(row + offset_i - mid_idx, H - 1));
            int neighbor_col_abs = max(0, min(col + offset_j - mid_idx, W - 1));
            size_t neighbor_idx_fine = (size_t)neighbor_row_abs * W * C + neighbor_col_abs * C + chan;

            T f_tb_neighbor = F_tb_hwc[neighbor_idx_fine];
            if (f_tb_neighbor == IM_NODATA) continue;

            int neighbor_row_c = min(neighbor_row_abs / scale_factor, Hc_down - 1);
            int neighbor_col_c = min(neighbor_col_abs / scale_factor, Wc_down - 1);
            size_t neighbor_idx_coarse = (size_t)neighbor_row_c * Wc_down * C + neighbor_col_c * C + chan;

            T a_n = d_a_coarse[neighbor_idx_coarse]; T b_n = d_b_coarse[neighbor_idx_coarse]; T r_neighbor = d_r_coarse[neighbor_idx_coarse];
            if (a_n == IM_NODATA || b_n == IM_NODATA || r_neighbor == IM_NODATA) continue;

            total_weight_used += weight_k; // Accumulate weight only for fully valid neighbors
            sf_sum += weight_k * (f_tb_neighbor * a_n + b_n);
            rc_sum += weight_k * r_neighbor;
        }

        T final_val;
        if (total_weight_used < 1e-9f) { // Fallback if no valid similar pixels found/contributed
            final_val = f_tb_center * a + b + r_center; // Use center pixel prediction + residual
        } else { final_val = sf_sum + rc_sum; } // Use weighted sums

        F_tp_pred_out[center_idx_fine] = clip_gpu_device(final_val, INTERNAL_MIN_VAL, INTERNAL_MAX_VAL);
    }
}

// --- Main Function ---
int main(int argc, char* argv[]) {
    std::cout << "Starting Fit-FC CUDA C++ Implementation (V3 - Numba Workflow)..." << std::endl;
    auto host_start_time = std::chrono::high_resolution_clock::now();

    // --- Configuration & Paths ---
    std::string T0_path_str = "test_data/npy/20041126";
    std::string T1_path_str = "test_data/npy/20041212";
    std::string output_path = "fitfc_cuda_cpp.npy";
    std::string LR = "M"; std::string HR = "L";

    const int rm_win_size = FITFC_RM_WIN_SIZE_CONST;
    const int similar_win_size = FITFC_SIMILAR_WIN_SIZE_CONST;
    const int similar_num = FITFC_SIMILAR_NUM_CONST;
    const int rm_mid_idx = FITFC_RM_WIN_MID_CONST;
    const int sim_mid_idx = FITFC_SIM_WIN_MID_CONST;
    if (rm_win_size % 2 == 0 || similar_win_size % 2 == 0) { std::cerr << "Error: Window sizes must be odd." << std::endl; return 1; }

    // --- Timers ---
    CudaTimer load_timer("Load Data & Preprocess (CPU)", false);
    CudaTimer gpu_alloc_timer("GPU Allocation & H2D Copy");
    CudaTimer kernel1_timer("Kernel 1: Coarse Regression");
    CudaTimer kernel2_timer("Kernel 2: Similarity Search");
    // Removed resize/pad timer
    CudaTimer kernel3_timer("Kernel 3: Prediction");
    CudaTimer gpu_d2h_timer("GPU D2H Copy");
    CudaTimer save_timer("Save Result", false);

    // --- Load Data & Preprocess (CPU) ---
    load_timer.start();
    int C, H, W, Hc, Wc, Hc_down, Wc_down, /*Hc_pad, Wc_pad,*/ Hf_pad, Wf_pad, scale_factor;
    std::vector<T> F_tb_hwc, C_tb_coarse_hwc, C_tp_coarse_hwc;
    std::vector<T> F_tb_pad, C_tb_coarse_pad, C_tp_coarse_pad;
    std::vector<T> sim_dist_weights_flat;

    try {
        // Load NPY
        std::cout << "\tLoading NPY data..." << std::endl;
        cnpy::NpyArray F_tb_npy = cnpy::npy_load(T0_path_str + "/" + HR + ".npy");
        cnpy::NpyArray C_tb_npy = cnpy::npy_load(T0_path_str + "/" + LR + ".npy");
        cnpy::NpyArray C_tp_npy = cnpy::npy_load(T1_path_str + "/" + LR + ".npy");
        cnpy::NpyArray mask0_npy = cnpy::npy_load(T0_path_str + "/mask.npy");
        cnpy::NpyArray mask1_npy = cnpy::npy_load(T1_path_str + "/mask.npy");

        // Shape checks...
        if (F_tb_npy.shape.size()!=3 || C_tb_npy.shape.size()!=3 || C_tp_npy.shape.size()!=3 || mask0_npy.shape.size()!=2 || mask1_npy.shape.size()!=2) throw std::runtime_error("Input NPY dimension mismatch.");
        C = F_tb_npy.shape[0]; H = F_tb_npy.shape[1]; W = F_tb_npy.shape[2];
        Hc = C_tb_npy.shape[1]; Wc = C_tb_npy.shape[2];
        if (C_tb_npy.shape[0]!=C || C_tp_npy.shape[0]!=C || C_tp_npy.shape[1]!=Hc || C_tp_npy.shape[2]!=Wc || mask0_npy.shape[0]!=H || mask0_npy.shape[1]!=W || mask1_npy.shape[0]!=H || mask1_npy.shape[1]!=W) throw std::runtime_error("Input NPY shape inconsistency.");
        if (H % Hc != 0 || W % Wc != 0 || (H / Hc) != (W / Wc)) throw std::runtime_error("Inconsistent scale factor.");
        scale_factor = H / Hc;
        std::cout << "\tDims: H=" << H << ", W=" << W << ", C=" << C << ", Hc=" << Hc << ", Wc=" << Wc << ", Scale=" << scale_factor << std::endl;

        // Get vectors (ASSUME SCALED [-1, 1] or [0, 1] INPUT - NO SCALING APPLIED HERE)
        std::vector<T> F_tb_chw = F_tb_npy.as_vec<T>();
        std::vector<T> C_tb_chw = C_tb_npy.as_vec<T>();
        std::vector<T> C_tp_chw = C_tp_npy.as_vec<T>();
        const bool* mask0_data = mask0_npy.data<bool>(); const bool* mask1_data = mask1_npy.data<bool>();

        // Combine Masks
        std::cout << "\tCombining masks..." << std::endl;
        size_t num_pixels_fine = (size_t)H * W; std::vector<unsigned char> mask_valid_hw(num_pixels_fine);
        for (size_t i = 0; i < num_pixels_fine; ++i) mask_valid_hw[i] = (mask0_data[i] && mask1_data[i]) ? 1 : 0;

        // Apply Mask
         std::cout << "\tApplying mask..." << std::endl;
        auto apply_mask = [&](std::vector<T>& data_vec, int height, int width) {
             size_t num_pixels = (size_t)height * width;
             for (int h = 0; h < height; ++h) for (int w = 0; w < width; ++w) {
                 size_t fine_pixel_idx = 0;
                 if (height == H && width == W) { fine_pixel_idx = (size_t)h * W + w; }
                 else if (height == Hc && width == Wc) {
                     int hf = std::min(h * scale_factor + scale_factor / 2, H - 1);
                     int wf = std::min(w * scale_factor + scale_factor / 2, W - 1);
                     fine_pixel_idx = (size_t)hf * W + wf;
                 } else continue;
                 if (!mask_valid_hw[fine_pixel_idx]) { // If mask says invalid
                     for (int c = 0; c < C; ++c) data_vec[(size_t)c * num_pixels + h * width + w] = IM_NODATA;
                 }
             }
        };
        apply_mask(F_tb_chw, H, W); apply_mask(C_tb_chw, Hc, Wc); apply_mask(C_tp_chw, Hc, Wc);

        // Transpose
        std::cout << "\tTransposing to HWC..." << std::endl;
        F_tb_hwc = transpose_chw_to_hwc_cpu(F_tb_chw, C, H, W);
        std::vector<T> C_tb_hwc = transpose_chw_to_hwc_cpu(C_tb_chw, C, Hc, Wc);
        std::vector<T> C_tp_hwc = transpose_chw_to_hwc_cpu(C_tp_chw, C, Hc, Wc);

        // Downscale
        std::cout << "\tDownscaling coarse images (CPU)..." << std::endl;
        C_tb_coarse_hwc = downscale_local_mean_cpu(C_tb_hwc, Hc, Wc, C, scale_factor);
        C_tp_coarse_hwc = downscale_local_mean_cpu(C_tp_hwc, Hc, Wc, C, scale_factor);
        Hc_down = Hc / scale_factor; Wc_down = Wc / scale_factor;
        if (Hc_down == 0 || Wc_down == 0) throw std::runtime_error("Downscaled coarse dims zero.");
        std::cout << "\tDownscaled Coarse Dims: Hc=" << Hc_down << ", Wc=" << Wc_down << std::endl;

        // Pad
        std::cout << "\tPadding data (CPU)..." << std::endl;
        // Hc_pad = Hc_down + 2 * rm_mid_idx; Wc_pad = Wc_down + 2 * rm_mid_idx; // Define for clarity if needed elsewhere
        Hf_pad = H + 2 * sim_mid_idx; Wf_pad = W + 2 * sim_mid_idx;
        F_tb_pad = pad_data_cpu(F_tb_hwc, H, W, C, sim_mid_idx);
        C_tb_coarse_pad = pad_data_cpu(C_tb_coarse_hwc, Hc_down, Wc_down, C, rm_mid_idx);
        C_tp_coarse_pad = pad_data_cpu(C_tp_coarse_hwc, Hc_down, Wc_down, C, rm_mid_idx);

        // Spatial Weights
        sim_dist_weights_flat = spatial_distance_weights_cpu(similar_win_size);

    } catch (const std::exception& e) { std::cerr << "Error loading/preprocessing: " << e.what() << std::endl; return 1; }
    load_timer.stop_and_print("\t");

    // --- GPU Allocation & H2D Copy ---
    gpu_alloc_timer.start();
    T *d_F_tb_pad, *d_C_tb_coarse_pad, *d_C_tp_coarse_pad;
    T *d_a_coarse, *d_b_coarse, *d_r_coarse; // Coarse results only
    // Removed fine buffers: *d_a_fine, *d_b_fine, *d_r_fine, *d_r_fine_pad;
    unsigned short *d_similar_indices; T *d_similar_weights; T *d_sim_dist_weights_flat;
    T *d_F_tb_hwc; T *d_F_tp_pred_out;

    size_t F_tb_pad_bytes = F_tb_pad.size() * sizeof(T); size_t C_tb_pad_bytes = C_tb_coarse_pad.size() * sizeof(T); size_t C_tp_pad_bytes = C_tp_coarse_pad.size() * sizeof(T);
    size_t coarse_reg_bytes = (size_t)Hc_down * Wc_down * C * sizeof(T);
    size_t sim_indices_bytes = (size_t)H * W * similar_num * sizeof(unsigned short);
    size_t sim_weights_bytes = (size_t)H * W * similar_num * sizeof(T);
    size_t sim_dist_weights_bytes = sim_dist_weights_flat.size() * sizeof(T);
    size_t F_tb_hwc_bytes = F_tb_hwc.size() * sizeof(T);
    size_t pred_out_bytes = (size_t)H * W * C * sizeof(T);

    CHECK_CUDA(cudaMalloc(&d_F_tb_pad, F_tb_pad_bytes)); CHECK_CUDA(cudaMalloc(&d_C_tb_coarse_pad, C_tb_pad_bytes)); CHECK_CUDA(cudaMalloc(&d_C_tp_coarse_pad, C_tp_pad_bytes));
    CHECK_CUDA(cudaMalloc(&d_a_coarse, coarse_reg_bytes)); CHECK_CUDA(cudaMalloc(&d_b_coarse, coarse_reg_bytes)); CHECK_CUDA(cudaMalloc(&d_r_coarse, coarse_reg_bytes));
    CHECK_CUDA(cudaMalloc(&d_similar_indices, sim_indices_bytes)); CHECK_CUDA(cudaMalloc(&d_similar_weights, sim_weights_bytes)); CHECK_CUDA(cudaMalloc(&d_sim_dist_weights_flat, sim_dist_weights_bytes));
    CHECK_CUDA(cudaMalloc(&d_F_tb_hwc, F_tb_hwc_bytes)); CHECK_CUDA(cudaMalloc(&d_F_tp_pred_out, pred_out_bytes));

    CHECK_CUDA(cudaMemcpy(d_F_tb_pad, F_tb_pad.data(), F_tb_pad_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_C_tb_coarse_pad, C_tb_coarse_pad.data(), C_tb_pad_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_C_tp_coarse_pad, C_tp_coarse_pad.data(), C_tp_pad_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_sim_dist_weights_flat, sim_dist_weights_flat.data(), sim_dist_weights_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_F_tb_hwc, F_tb_hwc.data(), F_tb_hwc_bytes, cudaMemcpyHostToDevice));
    gpu_alloc_timer.stop_and_print("\t");

    // --- Kernel 1: Coarse Regression ---
    kernel1_timer.start();
    dim3 threads_reg(8, 8, 8); dim3 blocks_reg( (Wc_down + threads_reg.x - 1) / threads_reg.x, (Hc_down + threads_reg.y - 1) / threads_reg.y, (C + threads_reg.z - 1) / threads_reg.z );
    std::cout << "\tLaunching Kernel 1 (Regression) Grid: (" << blocks_reg.x << "," << blocks_reg.y << "," << blocks_reg.z << "), Block: (" << threads_reg.x << "," << threads_reg.y << "," << threads_reg.z << ")" << std::endl;
    regression_fitfc_kernel<<<blocks_reg, threads_reg>>>(d_C_tb_coarse_pad, d_C_tp_coarse_pad, d_a_coarse, d_b_coarse, d_r_coarse, Hc_down, Wc_down, C);
    CHECK_CUDA(cudaGetLastError()); CHECK_CUDA(cudaDeviceSynchronize()); kernel1_timer.stop_and_print("\t");

    // --- Kernel 2: Select Similar Pixels ---
    kernel2_timer.start();
    dim3 threads_sim(16, 16, 1); dim3 blocks_sim( (W + threads_sim.x - 1) / threads_sim.x, (H + threads_sim.y - 1) / threads_sim.y, 1 );
    std::cout << "\tLaunching Kernel 2 (Similarity) Grid: (" << blocks_sim.x << "," << blocks_sim.y << "), Block: (" << threads_sim.x << "," << threads_sim.y << ")" << std::endl;
    select_similar_pixels_fitfc_kernel<<<blocks_sim, threads_sim>>>(d_F_tb_pad, d_sim_dist_weights_flat, d_similar_indices, d_similar_weights, H, W, C, Hf_pad, Wf_pad, similar_win_size, sim_mid_idx, similar_num);
    CHECK_CUDA(cudaGetLastError()); CHECK_CUDA(cudaDeviceSynchronize()); kernel2_timer.stop_and_print("\t");

    // --- GPU Resize & Pad Kernels Removed ---

    // --- Kernel 3: Final Prediction (Using Coarse a,b,r) ---
    kernel3_timer.start();
    dim3 threads_pred(8, 8, 8); dim3 blocks_pred( (W + threads_pred.x - 1) / threads_pred.x, (H + threads_pred.y - 1) / threads_pred.y, (C + threads_pred.z - 1) / threads_pred.z );
    std::cout << "\tLaunching Kernel 3 (Prediction) Grid: (" << blocks_pred.x << "," << blocks_pred.y << "," << blocks_pred.z << "), Block: (" << threads_pred.x << "," << threads_pred.y << "," << threads_pred.z << ")" << std::endl;
    prediction_fitfc_kernel<<<blocks_pred, threads_pred>>>(
        d_F_tb_hwc,         // Fine base image (unpadded)
        d_a_coarse,         // Coarse slope
        d_b_coarse,         // Coarse intercept
        d_r_coarse,         // Coarse residual
        d_similar_indices,
        d_similar_weights,
        d_F_tp_pred_out,    // Output buffer
        H, W, C,            // Fine dimensions
        Hc_down, Wc_down,   // Downscaled coarse dimensions
        scale_factor,
        similar_win_size, sim_mid_idx, similar_num); // Similarity parameters
    CHECK_CUDA(cudaGetLastError()); CHECK_CUDA(cudaDeviceSynchronize()); kernel3_timer.stop_and_print("\t");

    // --- Copy Final Result Device -> Host ---
    gpu_d2h_timer.start();
    std::vector<T> F_tp_pred_hwc((size_t)H * W * C);
    CHECK_CUDA(cudaMemcpy(F_tp_pred_hwc.data(), d_F_tp_pred_out, pred_out_bytes, cudaMemcpyDeviceToHost));
    gpu_d2h_timer.stop_and_print("\t");

    // --- Post-process: Handle NODATA (No scaling back needed if input was [0,1] or [-1,1]) ---
    std::cout << "\tPost-processing: Handling NODATA..." << std::endl;
    size_t final_nodata_count = 0;
    for (T& val : F_tp_pred_hwc) {
        if (val == IM_NODATA) {
            final_nodata_count++;
            // Replace NODATA with 0 for saving/metrics if desired
            // val = 0.0f;
        }
    }
    if (final_nodata_count > 0) {
        std::cout << "\tNote: Found " << final_nodata_count << " NODATA values in final HWC result." << std::endl;
    }

    // --- Transpose Result HWC -> CHW ---
    std::cout << "\tTransposing result to CHW..." << std::endl;
    std::vector<T> F_tp_pred_chw = transpose_hwc_to_chw_cpu(F_tp_pred_hwc, C, H, W);

    // --- Save Result ---
    save_timer.start();
    std::vector<size_t> preds_shape = {(size_t)C, (size_t)H, (size_t)W};
    try { cnpy::npy_save(output_path, F_tp_pred_chw.data(), preds_shape, "w"); std::cout << "\tPrediction saved to: " << output_path << std::endl; }
    catch (const std::exception& e) { std::cerr << "Error saving prediction: " << e.what() << std::endl; }
    save_timer.stop_and_print("\t");

    // --- Cleanup GPU Memory ---
    std::cout << "\tCleaning up GPU memory..." << std::endl;
    CHECK_CUDA(cudaFree(d_F_tb_pad)); CHECK_CUDA(cudaFree(d_C_tb_coarse_pad)); CHECK_CUDA(cudaFree(d_C_tp_coarse_pad));
    CHECK_CUDA(cudaFree(d_a_coarse)); CHECK_CUDA(cudaFree(d_b_coarse)); CHECK_CUDA(cudaFree(d_r_coarse));
    CHECK_CUDA(cudaFree(d_similar_indices)); CHECK_CUDA(cudaFree(d_similar_weights)); CHECK_CUDA(cudaFree(d_sim_dist_weights_flat));
    CHECK_CUDA(cudaFree(d_F_tb_hwc));
    // Removed fine buffers: d_a_fine, d_b_fine, d_r_fine, d_r_fine_pad
    CHECK_CUDA(cudaFree(d_F_tp_pred_out));
    std::cout << "\tCleanup complete." << std::endl;

    auto host_end_time = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> host_elapsed = host_end_time - host_start_time;
    std::cout << "Total host execution time: " << host_elapsed.count() << " seconds." << std::endl;

    return 0;
}