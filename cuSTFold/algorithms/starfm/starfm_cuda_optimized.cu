// starfm_cuda_optimized.cu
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

// CUDA includes
#include <cuda_runtime.h>
#include <device_launch_parameters.h>

// cnpy include (make sure cnpy.hpp and cnpy.cpp are accessible)
#include "cnpy.h" // Assuming cnpy.hpp is in the include path

// --- Configuration Constants (Match Python Script) ---
constexpr int WINDOW_SIZE = 51;
constexpr int MID_IDX = WINDOW_SIZE / 2;
constexpr float IM_NODATA = -99.0f;
constexpr int NUMBER_CLASS = 5;
constexpr float UNCERTAINTY_FINE_RES = 0.03f;
constexpr float UNCERTAINTY_COARSE_RES = 0.03f;

// Derived constants
const float SPEC_UNCERTAINTY = sqrtf(UNCERTAINTY_FINE_RES * UNCERTAINTY_FINE_RES + UNCERTAINTY_COARSE_RES * UNCERTAINTY_COARSE_RES);
const float TEMP_UNCERTAINTY = sqrtf(2.0f * UNCERTAINTY_COARSE_RES * UNCERTAINTY_COARSE_RES);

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

// --- Timer Class (Using CUDA Events) ---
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
        cudaEventDestroy(start_event); // Ignore error during destruction
        cudaEventDestroy(stop_event);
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
        CHECK_CUDA(cudaEventSynchronize(stop_event)); // Wait for stop event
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

// --- Host Function: Calculate Spatial Distance ---
std::vector<T> spatial_distance_cpu(int window_size, int mid_idx) {
    std::cout << "\tCalculating spatial distance..." << std::endl;
    std::vector<T> sd(window_size * window_size);
    T max_dist = static_cast<T>(mid_idx);
     if (max_dist <= 0.0f) max_dist = 1.0f;

    for (int i = 0; i < window_size; ++i) {
        for (int j = 0; j < window_size; ++j) {
            T dx = static_cast<T>(i - mid_idx);
            T dy = static_cast<T>(j - mid_idx);
            T dist = std::sqrt(dx * dx + dy * dy);
            sd[i * window_size + j] = dist / max_dist + T(1.0f);
        }
    }
    return sd;
}

// --- Host Function: Calculate Similarity Threshold ---
std::vector<T> similarity_threshold_cpu(const cnpy::NpyArray& fine_image_t0, int C, int H, int W) {
     std::cout << "\tCalculating similarity thresholds..." << std::endl;
    if (fine_image_t0.shape.size() != 3 || fine_image_t0.shape[0] != C || fine_image_t0.shape[1] != H || fine_image_t0.shape[2] != W) {
         throw std::runtime_error("Input fine_image_t0 shape mismatch in similarity_threshold_cpu");
    }
    if (fine_image_t0.word_size != sizeof(T)) {
        throw std::runtime_error("Input fine_image_t0 data type mismatch in similarity_threshold_cpu");
    }

    const T* data = fine_image_t0.data<T>();
    std::vector<T> thresholds(C);
    size_t elements_per_channel = (size_t)H * W;

    for (int c = 0; c < C; ++c) {
        double sum = 0.0;
        double sum_sq = 0.0;
        long long count = 0;
        const T* channel_data = data + (size_t)c * elements_per_channel;

        for (size_t i = 0; i < elements_per_channel; ++i) {
            T val = channel_data[i];
            // Match Python logic: where(fine_image_t0 < 0, np.nan, fine_image_t0) then nanstd
            if (val >= 0 && val != IM_NODATA) { // Consider only non-negative, valid data
                sum += val;
                sum_sq += (double)val * val;
                count++;
            }
        }

        if (count > 1) {
            double mean = sum / count;
            double variance = (sum_sq / count) - (mean * mean);
            variance = std::max(0.0, variance);
            double std_dev = std::sqrt(variance);
            thresholds[c] = static_cast<T>(std_dev * 2.0 / NUMBER_CLASS);
        } else {
            thresholds[c] = T(0.0f);
            std::cerr << "Warning: Channel " << c << " has insufficient valid data for std dev calculation." << std::endl;
        }
    }
    // std::cout << "CPU Computed Similarity Thresholds: ";
    // for(T t : thresholds) std::cout << t << " ";
    // std::cout << std::endl;
    return thresholds;
}


// --- Host Function: Load Data and Prepare STARFM Input Matrix ---
// Returns {matrix data vector (C, 4, H_pad, W_pad), similarity threshold vector (C)}
std::pair<std::vector<T>, std::vector<T>>
prepare_input_cpu(const std::string& T0_path, const std::string& T1_path,
                  const std::string& LR, const std::string& HR,
                  int& C, int& H, int& W, int& H_pad, int& W_pad,
                  int window_size, int mid_idx)
{
    std::cout << "\tReading and preparing input data..." << std::endl;
    CudaTimer prep_timer("CPU Data Preparation");
    prep_timer.start(); // Start timer here for CPU part

    // --- Load Data ---
    cnpy::NpyArray c0_arr, c1_arr, f0_arr, mask0_arr, mask1_arr;
    try {
        c0_arr = cnpy::npy_load(T0_path + "/" + LR + ".npy");
        c1_arr = cnpy::npy_load(T1_path + "/" + LR + ".npy");
        f0_arr = cnpy::npy_load(T0_path + "/" + HR + ".npy");
        mask0_arr = cnpy::npy_load(T0_path + "/mask.npy");
        mask1_arr = cnpy::npy_load(T1_path + "/mask.npy");
    } catch (const std::runtime_error& e) {
        throw std::runtime_error("Failed to load NPY file: " + std::string(e.what()));
    }

    // --- Get Dimensions and Validate ---
    if (c0_arr.shape.size() != 3 || c1_arr.shape.size() != 3 || f0_arr.shape.size() != 3 ||
        mask0_arr.shape.size() != 2 || mask1_arr.shape.size() != 2) {
        throw std::runtime_error("Input array dimensions are incorrect.");
    }
    C = c0_arr.shape[0];
    H = c0_arr.shape[1];
    W = c0_arr.shape[2];
    if (c1_arr.shape[0] != C || c1_arr.shape[1] != H || c1_arr.shape[2] != W ||
        f0_arr.shape[0] != C || f0_arr.shape[1] != H || f0_arr.shape[2] != W ||
        mask0_arr.shape[0] != H || mask0_arr.shape[1] != W ||
        mask1_arr.shape[0] != H || mask1_arr.shape[1] != W) {
        throw std::runtime_error("Input array shape mismatch.");
    }
    if (c0_arr.word_size != sizeof(T) || c1_arr.word_size != sizeof(T) || f0_arr.word_size != sizeof(T) ||
        mask0_arr.word_size != sizeof(bool) || mask1_arr.word_size != sizeof(bool)) { // Assuming mask is bool
         std::cerr << "Warning: Data type mismatch in loaded NPY files. Attempting to continue..." << std::endl;
         // Consider adding explicit type checks and conversions if necessary
    }

    std::cout << "\tInput Dimensions: C=" << C << ", H=" << H << ", W=" << W << std::endl;

    // --- Create Combined Validity Mask (1 = valid, 0 = invalid) ---
    size_t num_pixels = (size_t)H * W;
    std::vector<unsigned char> mask_valid(num_pixels); // Use unsigned char
    const bool* m0 = mask0_arr.data<bool>(); // Assuming mask is stored as bool
    const bool* m1 = mask1_arr.data<bool>();
    for (size_t i = 0; i < num_pixels; ++i) {
        mask_valid[i] = (m0[i] && m1[i]) ? 1 : 0; // 1 where both are valid (true)
    }

    // --- Apply Mask to Original Data (Set invalid pixels to IM_NODATA) ---
    // Create copies to modify
    std::vector<T> c0_vec = c0_arr.as_vec<T>();
    std::vector<T> c1_vec = c1_arr.as_vec<T>();
    std::vector<T> f0_vec = f0_arr.as_vec<T>();
    for (int c = 0; c < C; ++c) {
        for (size_t i = 0; i < num_pixels; ++i) {
            if (!mask_valid[i]) { // If invalid
                c0_vec[c * num_pixels + i] = IM_NODATA;
                c1_vec[c * num_pixels + i] = IM_NODATA;
                f0_vec[c * num_pixels + i] = IM_NODATA;
            }
        }
    }

    // --- Pad Data ---
    H_pad = H + 2 * mid_idx;
    W_pad = W + 2 * mid_idx;
    size_t padded_plane_size = (size_t)H_pad * W_pad;
    size_t original_plane_size = (size_t)H * W;

    auto pad_vector = [&](const std::vector<T>& input_vec) {
        std::vector<T> padded_vec(C * padded_plane_size, IM_NODATA);
        for (int c = 0; c < C; ++c) {
            const T* src_channel = input_vec.data() + c * original_plane_size;
            T* dst_channel = padded_vec.data() + c * padded_plane_size;
            for (int r = 0; r < H; ++r) {
                T* dst_row = dst_channel + (r + mid_idx) * W_pad + mid_idx;
                const T* src_row = src_channel + r * W;
                memcpy(dst_row, src_row, W * sizeof(T));
            }
        }
        return padded_vec;
    };

    std::vector<T> c0_pad_vec = pad_vector(c0_vec);
    std::vector<T> c1_pad_vec = pad_vector(c1_vec);
    std::vector<T> f0_pad_vec = pad_vector(f0_vec);

    // --- Calculate Distances on Padded Data ---
    std::vector<T> spec_dist_pad_vec(C * padded_plane_size);
    std::vector<T> temp_dist_pad_vec(C * padded_plane_size);
    std::vector<T> temp_diff_pad_vec(C * padded_plane_size);

    for (size_t i = 0; i < C * padded_plane_size; ++i) {
        // Only calculate if data is valid (not padding OR original nodata)
        T f0_val = f0_pad_vec[i];
        T c0_val = c0_pad_vec[i];
        T c1_val = c1_pad_vec[i];

        if (f0_val != IM_NODATA && c0_val != IM_NODATA) {
            spec_dist_pad_vec[i] = fabsf(f0_val - c0_val) + 1.0f;
        } else {
            spec_dist_pad_vec[i] = IM_NODATA; // Or another indicator? Python added 1.
        }

        if (c1_val != IM_NODATA && c0_val != IM_NODATA) {
            T diff = c1_val - c0_val;
            temp_diff_pad_vec[i] = diff;
            temp_dist_pad_vec[i] = fabsf(diff) + 1.0f;
        } else {
            temp_diff_pad_vec[i] = IM_NODATA;
            temp_dist_pad_vec[i] = IM_NODATA;
        }
    }

    // --- Combine Matrix (Layout: C, 4, H_pad, W_pad) ---
    size_t matrix_total_elements = (size_t)C * 4 * padded_plane_size;
    std::vector<T> matrix_host_vec(matrix_total_elements);
    size_t layer_size = padded_plane_size; // Size of one layer (H_pad * W_pad)
    size_t channel_block_size = 4 * layer_size; // Size of one channel block (4, H_pad, W_pad)

    for (int c = 0; c < C; ++c) {
        T* matrix_channel_ptr = matrix_host_vec.data() + c * channel_block_size;
        const T* f0_channel_ptr = f0_pad_vec.data() + c * layer_size;
        const T* spec_dist_channel_ptr = spec_dist_pad_vec.data() + c * layer_size;
        const T* temp_dist_channel_ptr = temp_dist_pad_vec.data() + c * layer_size;
        const T* temp_diff_channel_ptr = temp_diff_pad_vec.data() + c * layer_size;

        // Copy layer by layer for this channel
        memcpy(matrix_channel_ptr + 0 * layer_size, f0_channel_ptr, layer_size * sizeof(T));          // Layer 0: Fine T0
        memcpy(matrix_channel_ptr + 1 * layer_size, spec_dist_channel_ptr, layer_size * sizeof(T));   // Layer 1: Spec Dist
        memcpy(matrix_channel_ptr + 2 * layer_size, temp_dist_channel_ptr, layer_size * sizeof(T));   // Layer 2: Temp Dist
        memcpy(matrix_channel_ptr + 3 * layer_size, temp_diff_channel_ptr, layer_size * sizeof(T));   // Layer 3: Temp Diff
    }

    // --- Calculate Similarity Threshold (using original unpadded, unmasked fine data) ---
    std::vector<T> sim_threshold_vec = similarity_threshold_cpu(f0_arr, C, H, W);


    prep_timer.stop_and_print("\t"); // Stop timer for CPU part
    std::cout << "\tInput data preparation complete." << std::endl;
    return {std::move(matrix_host_vec), std::move(sim_threshold_vec)};
}


// --- STARFM CUDA Kernel ---
__global__ void starfm_kernel(
    const T* __restrict__ matrix,         // Input matrix (C, 4, H_pad, W_pad) flattened
    const T* __restrict__ spat_dist,      // Spatial distance (window_size, window_size) flattened
    const T* __restrict__ sim_thresh,     // Similarity threshold (C)
    T* __restrict__ d_preds,            // Output predictions (C, H, W) flattened
    int H, int W, int C,                 // Output dimensions
    int H_pad, int W_pad,                // Padded dimensions
    int window_size, int mid_idx,
    T spec_uncertainty, T temp_uncertainty // Constants passed to kernel
    )
{
    // --- Thread Indexing (3D Grid: Col, Row, Channel) ---
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int c   = blockIdx.z * blockDim.z + threadIdx.z; // Channel mapped to Z dim

    // --- Boundary Check ---
    if (row >= H || col >= W || c >= C) {
        return;
    }

    // --- Calculate Padded Indices & Sizes ---
    int center_row_padded = row + mid_idx;
    int center_col_padded = col + mid_idx;
    size_t padded_plane_size = (size_t)H_pad * W_pad;          // H_pad * W_pad
    size_t layer_size        = padded_plane_size;            // Size of one layer (H_pad * W_pad)
    size_t channel_block_size = 4 * layer_size;              // Size of C, 4, H_pad, W_pad block for one C
    size_t channel_base_offset = (size_t)c * channel_block_size; // Start of data for channel 'c'

    // --- Get Center Pixel Values for Channel 'c' ---
    // Index into (C, 4, H_pad, W_pad)
    size_t center_pixel_linear_idx = (size_t)center_row_padded * W_pad + center_col_padded;
    const T* matrix_channel_base = matrix + channel_base_offset;

    T center_fine_t0   = matrix_channel_base[0 * layer_size + center_pixel_linear_idx];
    T center_spec_dist = matrix_channel_base[1 * layer_size + center_pixel_linear_idx];
    T center_temp_dist = matrix_channel_base[2 * layer_size + center_pixel_linear_idx];

    // Check for NODATA at center (using Fine T0 as indicator)
    if (center_fine_t0 == IM_NODATA) {
        size_t out_idx = (size_t)c * H * W + (size_t)row * W + col;
        d_preds[out_idx] = T(0.0f); // Or IM_NODATA? Python used 0 implicitly
        return;
    }

    // Original Python condition: Ma_window[1, mid_idx, mid_idx] == 1 or Ma_window[2, mid_idx, mid_idx] == 1
    // Ma_window[1] is spec_dist, Ma_window[2] is temp_dist. dist = abs(diff)+1.
    // So, dist==1 means diff==0. Check if spectral OR temporal diff at center is 0.
    if (center_spec_dist == 1.0f || center_temp_dist == 1.0f) {
        T tmp = center_fine_t0 + matrix_channel_base[3 * layer_size + center_pixel_linear_idx];
        size_t out_idx = (size_t)c * H * W + (size_t)row * W + col;
        d_preds[out_idx] = fmaxf(T(0.0f), tmp); // Equivalent to: tmp if tmp > 0 else 0
        return;
    }

    // --- Main Window Processing ---
    T sim_c = sim_thresh[c]; // Similarity threshold for this channel
    T max_spec_dist = center_spec_dist + spec_uncertainty;
    T max_temp_dist = center_temp_dist + temp_uncertainty;

    T sum_reverse_weights = T(0.0f);
    T weighted_pred_window = T(0.0f);

    // Iterate through window (relative to top-left corner 'row', 'col' in padded space)
    for (int i = 0; i < window_size; ++i) {
        int current_row_padded = row + i;
        for (int j = 0; j < window_size; ++j) {
            int current_col_padded = col + j;
            size_t neighbor_pixel_linear_idx = (size_t)current_row_padded * W_pad + current_col_padded;

            // Get neighbor pixel values for channel 'c'
            T neighbor_fine_t0   = matrix_channel_base[0 * layer_size + neighbor_pixel_linear_idx];
            T neighbor_spec_dist = matrix_channel_base[1 * layer_size + neighbor_pixel_linear_idx];
            T neighbor_temp_dist = matrix_channel_base[2 * layer_size + neighbor_pixel_linear_idx];
            T neighbor_temp_diff = matrix_channel_base[3 * layer_size + neighbor_pixel_linear_idx];

            // Check for NODATA neighbor
            if (neighbor_fine_t0 == IM_NODATA || neighbor_spec_dist == IM_NODATA || neighbor_temp_dist == IM_NODATA) {
                continue;
            }

            // Calculate preliminary prediction for neighbor
            T tmp0 = neighbor_fine_t0 + neighbor_temp_diff;

            // Check similarity conditions
            bool is_similar =
                (fabsf(neighbor_fine_t0 - center_fine_t0) <= sim_c) &&
                (neighbor_spec_dist < max_spec_dist) &&
                (neighbor_temp_dist < max_temp_dist) &&
                (tmp0 > 0.0f); // Check preliminary prediction is positive

            if (!is_similar) {
                continue;
            }

            // Calculate weight
            size_t spat_dist_idx = (size_t)i * window_size + j;
            T weight = neighbor_spec_dist * neighbor_temp_dist * spat_dist[spat_dist_idx];

            // Avoid division by zero or near-zero weight
            if (weight < 1e-9f) {
                continue; // Skip if weight is effectively zero
            }

            T inv_weight = T(1.0f) / weight;
            sum_reverse_weights += inv_weight;

            // Add weighted preliminary prediction
            // tmp = tmp0 * tmp1 -> tmp = tmp0 * inv_weight
            T weighted_pred = tmp0 * inv_weight;
             // Ensure only positive contributions add to weighted sum? Python code had check on tmp.
             // weighted_pred_window += tmp if tmp > 0 else 0 -> handled by tmp0>0 check already?
             // Let's be explicit:
             weighted_pred_window += fmaxf(0.0f, weighted_pred);


        } // End loop j (window columns)
    } // End loop i (window rows)

    // --- Final Prediction for Pixel (row, col, c) ---
    T final_pred;
    if (sum_reverse_weights == 0.0f) {
        // Handle case where no similar pixels were found or all weights were zero
        // Python returned 0. Maybe return center pixel value or average change?
        // Let's match Python's behavior:
        final_pred = T(0.0f);
    } else {
        final_pred = weighted_pred_window / sum_reverse_weights;
        // Clamp final prediction to >= 0 ? Python implicitly did via tmp > 0 checks.
        final_pred = fmaxf(0.0f, final_pred);
    }

    // Write to output
    size_t out_idx = (size_t)c * H * W + (size_t)row * W + col;
    d_preds[out_idx] = final_pred;
}


// --- Host Function to Manage GPU Prediction ---
std::vector<T> starfm_predict_gpu(
    const std::vector<T>& matrix_host_vec,
    const std::vector<T>& sim_thresh_vec,
    const std::vector<T>& spat_dist_vec,
    int C, int H, int W, int H_pad, int W_pad)
{
    std::cout << "\tStarting GPU Prediction..." << std::endl;
    CudaTimer gpu_timer("GPU Full Prediction");
    gpu_timer.start();

    CudaTimer mem_timer("GPU Memory Allocation & H2D Copy");
    mem_timer.start();

    // --- Allocate GPU Memory ---
    T *d_matrix, *d_spat_dist, *d_sim_thresh, *d_preds;
    size_t matrix_size_bytes = matrix_host_vec.size() * sizeof(T);
    size_t spat_dist_size_bytes = spat_dist_vec.size() * sizeof(T);
    size_t sim_thresh_size_bytes = sim_thresh_vec.size() * sizeof(T);
    size_t preds_size_bytes = (size_t)C * H * W * sizeof(T);

    CHECK_CUDA(cudaMalloc(&d_matrix, matrix_size_bytes));
    CHECK_CUDA(cudaMalloc(&d_spat_dist, spat_dist_size_bytes));
    CHECK_CUDA(cudaMalloc(&d_sim_thresh, sim_thresh_size_bytes));
    CHECK_CUDA(cudaMalloc(&d_preds, preds_size_bytes));

    // --- Copy Data Host -> Device ---
    CHECK_CUDA(cudaMemcpy(d_matrix, matrix_host_vec.data(), matrix_size_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_spat_dist, spat_dist_vec.data(), spat_dist_size_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_sim_thresh, sim_thresh_vec.data(), sim_thresh_size_bytes, cudaMemcpyHostToDevice));

    mem_timer.stop_and_print("\t");

    // --- Kernel Launch Configuration ---
    // Match Python: 3D grid, map channel to Z dimension
    dim3 threadsPerBlock(16, 16, 1); // Keep block 2D for better XY locality within block
    dim3 blocksPerGrid(
        (W + threadsPerBlock.x - 1) / threadsPerBlock.x,
        (H + threadsPerBlock.y - 1) / threadsPerBlock.y,
        C // Launch C blocks in Z dimension, one for each channel
    );
    std::cout << "\tLaunching Kernel with Grid: (" << blocksPerGrid.x << "," << blocksPerGrid.y << "," << blocksPerGrid.z << "), Block: (" << threadsPerBlock.x << "," << threadsPerBlock.y << "," << threadsPerBlock.z << ")" << std::endl;

    // --- Launch Kernel ---
    CudaTimer kernel_timer("STARFM Kernel Execution");
    kernel_timer.start();
    starfm_kernel<<<blocksPerGrid, threadsPerBlock>>>(
        d_matrix, d_spat_dist, d_sim_thresh, d_preds,
        H, W, C, H_pad, W_pad,
        WINDOW_SIZE, MID_IDX,
        SPEC_UNCERTAINTY, TEMP_UNCERTAINTY
    );
    CHECK_CUDA(cudaGetLastError()); // Check for launch errors
    CHECK_CUDA(cudaDeviceSynchronize()); // Wait for kernel to complete
    kernel_timer.stop_and_print("\t");


    // --- Copy Results Device -> Host ---
    CudaTimer d2h_timer("GPU D2H Copy");
    d2h_timer.start();
    std::vector<T> preds_vec(C * H * W);
    CHECK_CUDA(cudaMemcpy(preds_vec.data(), d_preds, preds_size_bytes, cudaMemcpyDeviceToHost));
    d2h_timer.stop_and_print("\t");

    // --- Cleanup GPU Memory ---
    CHECK_CUDA(cudaFree(d_matrix));
    CHECK_CUDA(cudaFree(d_spat_dist));
    CHECK_CUDA(cudaFree(d_sim_thresh));
    CHECK_CUDA(cudaFree(d_preds));

    gpu_timer.stop_and_print("\t");
     std::cout << "\tGPU Prediction finished." << std::endl;
    return preds_vec;
}


// --- Main Function ---
int main(int argc, char* argv[]) {
    std::cout << "Starting STARFM CUDA C++ Implementation..." << std::endl;
    auto host_start_time = std::chrono::high_resolution_clock::now();

    // --- Configuration ---
    // Use environment variables or command-line args for paths ideally
    std::string t0_path_str = "test_data/npy/20041126";
    std::string t1_path_str = "test_data/npy/20041212";
    std::string output_path_str = "starfm_preds_cpp.npy";
    std::string LR = "M";
    std::string HR = "L";

    // --- Initialize ---
    int C, H, W, H_pad, W_pad;
    std::vector<T> matrix_host, sim_thresh_host, spat_dist_host, preds_host;

    try {
        // Calculate spatial distance (once)
        spat_dist_host = spatial_distance_cpu(WINDOW_SIZE, MID_IDX);

        // Prepare input data (load, pad, calculate distances, thresholds)
        auto prep_result = prepare_input_cpu(t0_path_str, t1_path_str, LR, HR, C, H, W, H_pad, W_pad, WINDOW_SIZE, MID_IDX);
        matrix_host = std::move(prep_result.first);
        sim_thresh_host = std::move(prep_result.second);

        // Perform GPU prediction
        preds_host = starfm_predict_gpu(matrix_host, sim_thresh_host, spat_dist_host, C, H, W, H_pad, W_pad);

        // Save results
        std::cout << "\tSaving prediction..." << std::endl;
        CudaTimer save_timer("Save Results");
        save_timer.start();
        std::vector<size_t> preds_shape = {(size_t)C, (size_t)H, (size_t)W};
        cnpy::npy_save(output_path_str, preds_host.data(), preds_shape, "w"); // 'w' to overwrite
        save_timer.stop_and_print("\t");
        std::cout << "\tPrediction saved to: " << output_path_str << std::endl;

    } catch (const std::exception& e) {
        std::cerr << "Error during STARFM execution: " << e.what() << std::endl;
        return 1;
    }

    // --- Total Time ---
    auto host_end_time = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> host_elapsed = host_end_time - host_start_time;
    std::cout << "Total host execution time: " << host_elapsed.count() << " seconds." << std::endl;

    return 0;
}